"""Opt-in GraphRAG 3.x runner; outputs are unreviewed, isolated candidates."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


class BackendError(RuntimeError):
    """Only generic messages from this exception may be exposed by HTTP."""


class GraphRAGBackend:
    def __init__(self, root):
        self.root = Path(root)

    def _config(self):
        config = json.loads((self.root / "backend.json").read_text(encoding="utf-8"))
        if config.get("enabled") is not True:
            raise ValueError("disabled")
        for key in ("python_executable", "settings_path"):
            path = Path(config.get(key, ""))
            if not path.is_absolute() or not path.is_file():
                raise ValueError(key)
        if config.get("env_path"):
            path = Path(config["env_path"])
            if not path.is_absolute() or not path.is_file():
                raise ValueError("env_path")
        timeout = config.get("timeout_seconds", 3600)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 86400:
            raise ValueError("timeout_seconds")
        import yaml
        settings_text = Path(config["settings_path"]).read_text(encoding="utf-8")
        settings = yaml.safe_load(settings_text)
        if not isinstance(settings, dict) or not settings.get("completion_models") or not settings.get("embedding_models"):
            raise ValueError("model configuration missing")
        for text in (settings_text, Path(config["env_path"]).read_text(encoding="utf-8") if config.get("env_path") else ""):
            if any(marker in text.upper() for marker in ("CONFIGURE_", "<API_KEY>", "YOUR_API_KEY", "YOUR_API_KEY_HERE")):
                raise ValueError("placeholder configuration")
        environment = dict(os.environ)
        if config.get("env_path"):
            from dotenv import dotenv_values
            environment.update({key: value for key, value in dotenv_values(config["env_path"]).items() if value is not None})
        for variable in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", settings_text):
            if not environment.get(variable):
                raise ValueError("missing environment variable")
        for model_group in (settings["completion_models"], settings["embedding_models"]):
            if not isinstance(model_group, dict) or any(not isinstance(model, dict) or not model.get("model") for model in model_group.values()):
                raise ValueError("explicit model names required")
        return config

    def readiness(self):
        enabled = False
        try:
            raw = json.loads((self.root / "backend.json").read_text(encoding="utf-8"))
            enabled = raw.get("enabled") is True
            self._config()
        except Exception:
            return dict(enabled=enabled, model_configured=False, graph_generation_enabled=False,
                        message="GraphRAG 未启用或配置不完整；需 enabled=true、绝对路径 python_executable/settings_path，以及有效的可选 env_path。")
        return dict(enabled=True, model_configured=True, graph_generation_enabled=True,
                    message="GraphRAG 后台已配置；新上传将自动调用所配置模型（可能计费），连接与凭证尚未验证。")

    def _prepare(self, folder, config):
        import yaml
        source = Path(config["settings_path"])
        settings = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or not settings.get("completion_models") or not settings.get("embedding_models"):
            raise ValueError("Explicit completion_models and embedding_models are required")
        if (source.parent / "prompts").is_dir():
            shutil.copytree(source.parent / "prompts", folder / "prompts", dirs_exist_ok=True)
        # Override every output/input storage so the original project is never mutated.
        for key, directory in (("input_storage", "input"), ("output_storage", "output"),
                               ("update_output_storage", "update_output")):
            settings[key] = {"type": "file", "base_dir": str(folder / directory)}
        # GraphRAG applies string.Template to YAML before parsing; escape regex '$'.
        settings["input"] = {"type": "text", "encoding": "utf-8", "file_pattern": r".*\.txt$$"}
        settings["table_provider"] = {"type": "parquet"}
        settings["cache"] = {"type": "json", "storage": {"type": "file", "base_dir": str(folder / "cache")}}
        settings["reporting"] = {"type": "file", "base_dir": str(folder / "logs")}
        vector = dict(settings.get("vector_store") or {})
        vector.update(type="lancedb", db_uri=str(folder / "output" / "lancedb"))
        settings["vector_store"] = vector
        # Preserve configured prompt files when relocating the project.
        for section in settings.values():
            if isinstance(section, dict):
                for key, value in list(section.items()):
                    if (key == "prompt" or key.endswith("_prompt")) and isinstance(value, str) and value:
                        prompt = Path(value)
                        section[key] = str(prompt if prompt.is_absolute() else ((folder if prompt.parts[0] == "prompts" else source.parent) / prompt).resolve())
        (folder / "settings.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
        env = folder / ".env"
        if config.get("env_path"):
            shutil.copyfile(config["env_path"], env)
        elif env.exists():
            env.unlink()

    @staticmethod
    def _rows(path):
        import pandas as pd
        return pd.read_parquet(path).to_dict(orient="records")

    def export_graph(self, folder):
        folder = Path(folder)
        entities = self._rows(folder / "output" / "entities.parquet")
        relationships = self._rows(folder / "output" / "relationships.parquet")
        nodes, edges, titles = [], [], {}
        for row in entities:
            title = row.get("title")
            if not isinstance(title, str) or not title or title in titles:
                raise ValueError("Missing or duplicate entity title")
            node_id = hashlib.sha256(f"{folder.name}:entity:{title}".encode()).hexdigest()
            titles[title] = node_id
            nodes.append(dict(id=node_id, raw_id=str(row.get("id", title)), label=title, type="entity",
                              details=dict(candidate_status="unreviewed_graph", entity_type=str(row.get("type", "")),
                                           description=str(row.get("description", "")), evidence_verified=False)))
        for index, row in enumerate(relationships):
            source, target = row.get("source"), row.get("target")
            if source not in titles or target not in titles:
                raise ValueError("Dangling relationship endpoint")
            relation = str(row.get("description", "related_to"))
            edge_id = hashlib.sha256(json.dumps([folder.name, source, target, relation, index]).encode()).hexdigest()
            edges.append(dict(id=edge_id, source=titles[source], target=titles[target], relation=relation,
                              details=dict(candidate_status="unreviewed_graph", evidence_verified=False)))
        graph = dict(nodes=nodes, edges=edges, counts={"entity": len(nodes)},
                     corpus=dict(paper_count=1, entity_count=len(nodes), named_entity_count=len(nodes), accepted_entity_count=0),
                     database="GraphRAG upload candidate", candidate_status="unreviewed_graph",
                     index_process_completed=(folder / "index-process-success.json").is_file(),
                     index_scope="entity_relationship_candidate_only",
                     status="GraphRAG 候选图：未科学验收，未完成逐 claim 证据验证。",
                     projection_audit=dict(semantic_acceptance=False, evidence_verified=False, unresolved_references=[]))
        temporary = folder / "graph.json.tmp"
        temporary.write_text(json.dumps(graph, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(folder / "graph.json")
        return graph

    def run(self, folder):
        folder = Path(folder).resolve()
        # Completed tables survive a crash after indexing; never pay to regenerate them.
        if all((folder / "output" / name).is_file() for name in ("entities.parquet", "relationships.parquet")):
            try:
                return self.export_graph(folder)
            except Exception as exc:
                raise BackendError("现有 GraphRAG 结果校验失败；请检查本地结果，不会自动重复调用模型。") from exc
        try:
            config = self._config()
            self._prepare(folder, config)
            with (folder / "graphrag.log").open("ab") as log:
                subprocess.run([config["python_executable"], "-m", "graphrag", "index", "--root", str(folder)],
                               cwd=folder, stdout=log, stderr=subprocess.STDOUT, shell=False,
                               timeout=config.get("timeout_seconds", 3600), check=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            (folder / "index-process-success.json").write_text('{"exit_code": 0}', encoding="utf-8")
            return self.export_graph(folder)
        except subprocess.TimeoutExpired as exc:
            raise BackendError("GraphRAG 索引超时；请检查本地 graphrag.log 后重试。") from exc
        except Exception as exc:
            raise BackendError("GraphRAG 索引或结果校验失败；请检查本地 graphrag.log 和模型配置。") from exc
