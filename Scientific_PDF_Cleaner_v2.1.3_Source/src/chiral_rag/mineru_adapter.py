from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class MinerUResult:
    input_path: str
    output_root: str
    markdown_path: str
    content_list_path: str | None
    middle_json_path: str | None
    backend: str
    method: str
    command: list[str]
    reused: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def find_mineru(project_root: str | Path | None = None) -> Path | None:
    configured = os.getenv("MINERU_EXE", "").strip()
    if configured and Path(configured).exists():
        return Path(configured)
    candidates: list[Path] = []
    if project_root:
        root = Path(project_root)
        candidates.extend(
            [
                root / ".mineru-venv" / "Scripts" / "mineru.exe",
                root / ".venv" / "Scripts" / "mineru.exe",
                root / ".mineru-venv" / "bin" / "mineru",
                root / ".venv" / "bin" / "mineru",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    located = shutil.which("mineru")
    return Path(located) if located else None


def _choose_output(folder: Path, patterns: tuple[str, ...]) -> Path | None:
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(folder.rglob(pattern))
    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda path: (
            path.name == "full.md",
            path.stat().st_mtime_ns,
            path.stat().st_size,
        ),
    )


def locate_mineru_outputs(folder: str | Path) -> tuple[Path | None, Path | None, Path | None]:
    root = Path(folder)
    markdown = _choose_output(root, ("full.md", "*.md"))
    content = _choose_output(
        root,
        (
            "*_content_list_v2.json",
            "*_content_list.json",
            "content_list_v2.json",
            "content_list.json",
        ),
    )
    middle = _choose_output(root, ("*_middle.json", "middle.json"))
    return markdown, content, middle


def _free_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_api(server: subprocess.Popen, port: int, timeout_seconds: int) -> None:
    deadline = time.monotonic() + min(300, timeout_seconds)
    health_url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("MinerU API 在启动过程中退出。")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise RuntimeError("MinerU API 未能在 300 秒内就绪。")


def run_mineru(
    input_path: str | Path,
    output_root: str | Path,
    project_root: str | Path | None = None,
    backend: str = "pipeline",
    method: str = "auto",
    model_source: str = "modelscope",
    timeout_seconds: int = 7200,
    reuse: bool = True,
) -> MinerUResult:
    source = Path(input_path).resolve()
    destination = Path(output_root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if reuse:
        markdown, content, middle = locate_mineru_outputs(destination)
        if markdown:
            return MinerUResult(
                input_path=str(source),
                output_root=str(destination),
                markdown_path=str(markdown),
                content_list_path=str(content) if content else None,
                middle_json_path=str(middle) if middle else None,
                backend=backend,
                method=method,
                command=[],
                reused=True,
            )

    executable = find_mineru(project_root)
    if executable is None:
        raise RuntimeError(
            "尚未安装 MinerU。请先运行项目中的 3_安装MinerU.cmd，安装后再执行本阶段。"
        )

    environment = os.environ.copy()
    environment.setdefault("MINERU_MODEL_SOURCE", model_source)
    environment.setdefault("MINERU_PDF_RENDER_THREADS", "2")
    if project_root:
        model_cache = Path(project_root).resolve() / ".mineru-models"
        model_cache.mkdir(parents=True, exist_ok=True)
        environment.setdefault("MODELSCOPE_CACHE", str(model_cache / "modelscope"))
        environment.setdefault("MODELSCOPE_CREDENTIALS_PATH", str(model_cache / "credentials"))
        environment.setdefault("HF_HOME", str(model_cache / "huggingface"))

    working_directory = str(Path(project_root).resolve()) if project_root else None
    command: list[str]
    completed: subprocess.CompletedProcess[str] | None = None

    if os.name == "nt":
        # MinerU creates deeply nested image paths. A short staging path avoids the
        # Windows MAX_PATH failure, and the explicit API avoids the CLI's hidden
        # child service lingering after conversion.
        # Some migrated Windows installations expose a user TEMP directory that
        # the MinerU child process cannot read. Keep staging beside the requested
        # output instead; it is already known to be writable and visible to both
        # the launcher and MinerU API process.
        # OCR workers can keep a Windows log handle alive for a few milliseconds
        # after the API process exits.  The conversion output is already copied;
        # a transient cleanup lock must not turn a successful parse into failure.
        with tempfile.TemporaryDirectory(
            prefix="mu-", dir=str(destination.parent), ignore_cleanup_errors=True,
        ) as temporary:
            temp_root = Path(temporary)
            short_source = temp_root / "input.pdf"
            short_output = temp_root / "result"
            shutil.copy2(source, short_source)
            port = _free_local_port()
            python_executable = executable.parent / "python.exe"
            if not python_executable.exists():
                raise RuntimeError("MinerU 虚拟环境中没有找到 python.exe。")

            environment["MINERU_API_OUTPUT_ROOT"] = str(temp_root / "api")
            server_log = temp_root / "mineru-api.log"
            with server_log.open("w", encoding="utf-8") as log_stream:
                server = subprocess.Popen(
                    [
                        str(python_executable),
                        "-m",
                        "mineru.cli.fast_api",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                    ],
                    cwd=working_directory,
                    env=environment,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                )
                try:
                    _wait_for_api(server, port, timeout_seconds)
                    # Invoke the module through Python instead of the generated
                    # ``mineru.exe`` console shim.  Some Windows application
                    # control policies allow the signed Python runtime but block
                    # virtualenv launcher executables (WinError 4551).
                    command = [
                        str(python_executable),
                        "-m",
                        "mineru.cli.client",
                        "-p",
                        str(short_source),
                        "-o",
                        str(short_output),
                        "-b",
                        backend,
                        "-m",
                        method,
                        "--api-url",
                        f"http://127.0.0.1:{port}",
                    ]
                    completed = subprocess.run(
                        command,
                        cwd=working_directory,
                        env=environment,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_seconds,
                        check=False,
                    )
                    if completed.returncode == 0:
                        shutil.copytree(short_output, destination, dirs_exist_ok=True)
                finally:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=10)

            if completed is None:
                raise RuntimeError("MinerU 转换进程未能启动。")
            if completed.returncode != 0:
                diagnostic = (completed.stderr or completed.stdout)[-5000:]
                api_diagnostic = server_log.read_text(encoding="utf-8", errors="replace")[-5000:]
                raise RuntimeError(
                    f"MinerU 转换失败（exit={completed.returncode}）：\n"
                    f"{diagnostic}\nAPI 日志：\n{api_diagnostic}"
                )
    else:
        command = [
            str(executable),
            "-p",
            str(source),
            "-o",
            str(destination),
            "-b",
            backend,
            "-m",
            method,
        ]
        completed = subprocess.run(
            command,
            cwd=working_directory,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )

    if completed is None:
        raise RuntimeError("MinerU 转换进程未能启动。")
    if completed.returncode != 0:
        diagnostic = (completed.stderr or completed.stdout)[-5000:]
        raise RuntimeError(f"MinerU 转换失败（exit={completed.returncode}）：\n{diagnostic}")

    markdown, content, middle = locate_mineru_outputs(destination)
    if markdown is None:
        raise RuntimeError("MinerU 已结束，但输出目录中没有找到 Markdown。")
    return MinerUResult(
        input_path=str(source),
        output_root=str(destination),
        markdown_path=str(markdown),
        content_list_path=str(content) if content else None,
        middle_json_path=str(middle) if middle else None,
        backend=backend,
        method=method,
        command=command,
    )
