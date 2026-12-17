"""Conservative, auditable normalization for the candidate nanoscience KG.

Source ``record`` and ``support`` rows stay immutable. This module rebuilds
derived registries only; a mapping is not scientific acceptance of a claim.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

RULE_VERSION = "nano-kg-normalization-v3.0"
METHOD_NAMES = {
    "circular dichroism spectroscopy", "scanning electron microscopy",
    "finite difference time domain simulation", "transmission electron microscopy",
    "differential pulse voltammetry", "electron tomography",
    "high angle annular dark field scanning transmission electron microscopy",
    "x ray photoelectron spectroscopy", "energy dispersive x ray spectroscopy",
    "high resolution transmission electron microscopy", "density functional theory",
    "principal component analysis", "circularly polarized luminescence spectroscopy",
    "circular differential scattering spectroscopy",
}
METHOD_TYPES = {"method_concept", "measurement_method", "computational_method", "analysis_method", "synthesis_method", "characterization_concept", "software_method"}

# Only aliases with an explicit, checked identity are eligible for automatic merge.
VERIFIED_ALIASES = {
    "ctab": "cetyltrimethylammonium bromide",
    "cetyltrimethylammonium bromide": "cetyltrimethylammonium bromide",
    "hexadecyltrimethylammonium bromide": "cetyltrimethylammonium bromide",
    "cetyl trimethyl ammonium bromide": "cetyltrimethylammonium bromide",
}
STEREOSPECIFIC_SPECIES = {
    "l cysteine": "L-cysteine", "d cysteine": "D-cysteine",
    "l glutathione": "L-glutathione", "d glutathione": "D-glutathione",
}

TYPE_DOMAIN = {
    "material": "material/unclassified_pending", "chemical": "chemical/unclassified_pending",
    "structure": "structure/unclassified_pending", "structural": "structure/unclassified_pending",
    "surface": "structure/surface_or_interface", "chirality": "structure/geometric_chirality",
    "crystallographic": "structure/crystal_phase_or_facet", "process": "process/unclassified_pending",
    "synthesis": "process/unclassified_pending", "method": "characterization/unclassified_pending",
    "measurement": "characterization/unclassified_pending", "characterization": "characterization/unclassified_pending",
    "property": "quantity_property/unclassified_pending", "performance": "quantity_property/performance_metric",
    "calculated_property": "quantity_property/unclassified_pending", "mechanism": "mechanism/unclassified_pending",
    "phenomenon": "mechanism/unclassified_pending", "computation": "computation/unclassified_pending",
    "computational": "computation/unclassified_pending", "model": "computation/model_or_simulation",
    "software": "resource/software", "dataset": "resource/dataset", "instrument": "resource/instrument",
    "device": "resource/instrument_or_device", "platform": "resource/automation_platform",
    "automation": "resource/automation_platform", "sample_platform": "resource/instrument_or_device",
    "biology": "biology/unclassified_pending", "biological": "biology/unclassified_pending",
    "cell": "biology/cell", "organism": "biology/animal_or_disease_model",
    "biomolecule": "chemical/biomolecule", "stimulus": "process/stimulus_or_environment",
    "state": "structure/state_or_phase",
}

LEGACY_PATH_MAP = {
    "material/metal_nanocrystal": "material/metal_or_alloy", "material/semiconductor_nanocrystal": "material/semiconductor",
    "material/perovskite_nanocrystal": "material/perovskite", "material/oxide_or_chalcogenide": "material/oxide_or_chalcogenide",
    "material/polymer_or_soft_matter": "material/polymer_or_soft_matter", "material/mof_or_cof": "material/mof_or_cof",
    "material/composite_or_heterostructure": "material/composite", "material/core_shell_or_coated": "material/composite",
    "material/assembly_or_superstructure": "material/assembly", "material/substrate_or_support": "material/substrate_or_support",
    "material/device_or_sensor": "resource/instrument_or_device", "chemical/biomolecule": "chemical/biomolecule",
    "chemical/polymer_or_template": "chemical/polymer_species", "structure/morphology": "structure/morphology",
    "structure/size_or_aspect_ratio": "quantity_property/geometric_dimension",
    "structure/crystal_phase_or_space_group": "structure/crystal_phase_or_facet",
    "structure/crystal_facet_or_twin": "structure/crystal_phase_or_facet", "structure/defect_or_strain": "structure/defect_or_twin",
    "structure/surface_or_interface": "structure/surface_or_interface", "structure/chirality_or_handedness": "structure/geometric_chirality",
    "structure/composition_or_doping": "structure/composition_descriptor", "structure/assembly_order": "structure/assembly",
    "process/nucleation_or_seed_mediated_growth": "process/nucleation_or_growth", "process/growth_or_deposition": "process/nucleation_or_growth",
    "process/etching_or_ripening": "process/etching_or_ripening", "process/ligand_exchange_or_surface_modification": "process/ligand_exchange_or_surface_modification",
    "process/self_assembly": "process/assembly", "process/purification_or_separation": "process/purification_or_separation",
    "process/printing_or_patterning": "process/deposition_or_patterning", "process/automation_or_closed_loop": "computation/automation_control",
    "process/stimulus_or_reaction_environment": "process/stimulus_or_environment", "characterization/microscopy": "characterization/microscopy",
    "characterization/diffraction_or_scattering": "characterization/diffraction_or_scattering", "characterization/spectroscopy": "characterization/spectroscopy",
    "characterization/chiroptical_spectroscopy": "characterization/chiroptical_spectroscopy", "characterization/electrochemical": "characterization/electrochemical",
    "characterization/chemical_analysis": "characterization/composition_analysis", "characterization/in_situ_or_operando": "characterization/in_situ_or_operando",
    "characterization/instrument_or_platform": "resource/instrument", "property/optical_or_plasmonic": "quantity_property/optical",
    "property/chiroptical": "quantity_property/chiroptical", "property/structural": "quantity_property/structural",
    "property/catalytic": "quantity_property/catalytic", "property/electronic_or_charge_transfer": "quantity_property/electronic_or_magnetic",
    "property/magnetic_or_spin": "quantity_property/electronic_or_magnetic", "property/biological_or_cellular": "quantity_property/biological_response",
    "property/stability_or_reproducibility": "quantity_property/stability", "property/transport_or_kinetic": "quantity_property/kinetic",
    "property/performance_metric": "quantity_property/performance_metric", "mechanism/nucleation_and_growth": "mechanism/nucleation_or_growth",
    "mechanism/adsorption_or_ligand_binding": "mechanism/adsorption_or_coordination",
    "mechanism/symmetry_breaking_or_chirality_transfer": "mechanism/chirality_transfer",
    "mechanism/plasmonic_or_optical_coupling": "mechanism/optical_coupling",
    "mechanism/charge_or_energy_transfer": "mechanism/charge_or_energy_transfer", "mechanism/surface_reaction": "mechanism/reaction",
    "mechanism/structure_property_relation": "mechanism/structure_property_relation", "mechanism/biological_interaction": "mechanism/biological_interaction",
    "computation/physics_simulation": "computation/physical_simulation", "computation/statistical_model": "computation/statistics",
    "computation/machine_learning_model": "computation/machine_learning", "computation/optimization_or_active_learning": "computation/optimization_or_active_learning",
    "computation/automation_control": "computation/automation_control", "computation/software_or_dataset": "resource/software_or_dataset",
    "biology/protein_or_enzyme": "chemical/biomolecule", "biology/cell_type_or_line": "biology/cell",
    "biology/organism_or_model": "biology/animal_or_disease_model", "biology/assay_or_endpoint": "characterization/biological_assay",
}

ROLE_FROM_LEGACY = {
    "chemical/metal_precursor": "precursor", "chemical/nonmetal_precursor": "precursor",
    "chemical/reducing_agent": "reductant", "chemical/oxidant_or_etchant": "oxidant_or_etchant",
    "chemical/surfactant": "surfactant", "chemical/capping_ligand": "capping_ligand",
    "chemical/chiral_inducer": "chiral_director", "chemical/additive_or_modulator": "additive",
    "chemical/solvent": "solvent", "chemical/acid_base_or_buffer": "acid_base_or_buffer",
    "chemical/analyte": "analyte", "chemical/dye_or_emitter": "dye_or_emitter",
}

CONTROLLED_RELATIONS = {
    "is_a", "instance_of", "mention_of", "same_as_candidate", "has_component", "has_structure",
    "has_surface_feature", "has_chirality", "uses_reagent", "has_role_in", "has_condition",
    "produces", "derived_from", "precedes", "measured_by", "has_observation", "compared_with",
    "associated_with", "increases", "decreases", "no_detected_change", "depends_on",
    "supports_explanation", "contradicts_explanation", "modeled_by", "predicts", "supported_by",
    "reported_in", "cites_original_study", "unmapped_claim",
}


def text_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip()
    return re.sub(r"[\s\-_]+", " ", value).casefold()


def stable_id(prefix: str, *parts: str) -> str:
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return f"{prefix}:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def infer_path(entity_type: str, payload: dict) -> str | None:
    """Infer only broad scientific classes; never infer chemical identity."""
    name = text_key(str(payload.get("canonical_name") or payload.get("raw_name") or ""))
    formula = str(payload.get("normalized_formula") or payload.get("raw_formula") or "")
    if entity_type.startswith(("material", "supramolecular_material", "chemical_system")):
        if re.search(r"perovskite|cspb|mapb|fapb", name): return "material/perovskite"
        if re.search(r"graphene|carbon nanotube|\bcnt\b|fullerene|carbon dot", name): return "material/carbon_material"
        if re.search(r"\bmof\b|\bcof\b|metal organic framework|covalent organic framework", name): return "material/mof_or_cof"
        if re.search(r"oxide|cu2o|sio2|silica|tio2|zno|chalcogenide|sulfide|selenide|telluride", name): return "material/oxide_or_chalcogenide"
        if re.search(r"quantum dot|semiconductor|perovskite|nanoplatelet|\bqd\b", name): return "material/semiconductor"
        if re.search(r"polymer|hydrogel|gel|micelle|pani|tbdc|soft matter", name): return "material/polymer_or_soft_matter"
        if re.search(r"core.?shell|coated|hybrid|heterostruct|composite|satellite", name): return "material/composite"
        if re.search(r"assembly|array|superstructure|monolayer|film|dimer|chain", name): return "material/assembly"
        if re.search(r"gold|silver|palladium|platinum|copper|rhodium|\bau\b|\bag\b|\bpd\b|\bpt\b|alloy|metal", name): return "material/metal_or_alloy"
    if entity_type.startswith("chemical"):
        if re.search(r"protein|peptide|enzyme|antibody|nanobody|dna|rna|microrna|amino acid|cysteine|glutathione|tryptophan|tyrosine|phenylalanine", name): return "chemical/biomolecule"
        if re.search(r"polyethylene|polyvinyl|polymer|pvp|peg|polyaniline", name): return "chemical/polymer_species"
        if re.search(r"mixture|solution|buffer|serum|medium|formulation", name): return "chemical/mixture_or_formulation"
        if re.search(r"complex|coordination|chelate", name): return "chemical/coordination_complex"
        if re.search(r"chloride|bromide|iodide|nitrate|sulfate|phosphate|hydroxide|borohydride|chloroaur|acid|\bion\b", name) and not re.search(r"amino|ascorbic|oleic|organic", name): return "chemical/inorganic_compound"
        if "C" in formula or re.search(r"amine|thiol|alcohol|aldehyde|ketone|dye|surfactant|ctab|ctac|cpc|organic|methanol|ethanol|decanol|pyrrolidine", name): return "chemical/organic_molecule"
    if entity_type in METHOD_TYPES or entity_type.startswith(("method", "measurement", "characterization")):
        if re.search(r"microscop|tomograph", name): return "characterization/microscopy"
        if re.search(r"circular dichro|circularly polarized|chiropt", name): return "characterization/chiroptical_spectroscopy"
        if re.search(r"spectroscop|spectrom|raman|xps|eds|pl\b|absorption", name): return "characterization/spectroscopy"
        if re.search(r"diffraction|scattering|xrd|saxs|waxs", name): return "characterization/diffraction_or_scattering"
        if re.search(r"voltam|electrochem", name): return "characterization/electrochemical"
        if re.search(r"assay|cell viability|biological", name): return "characterization/biological_assay"
    if entity_type.startswith(("property", "performance", "calculated_property")):
        if re.search(r"dissymmetry|circular dichro|chir(opt|al)", name): return "quantity_property/chiroptical"
        if re.search(r"optical|plasmon|absorb|extinction|luminescence|emission|wavelength", name): return "quantity_property/optical"
        if re.search(r"size|diameter|length|width|aspect ratio|geometry", name): return "quantity_property/geometric_dimension"
        if re.search(r"catal|reaction|conversion|activity", name): return "quantity_property/catalytic"
        if re.search(r"cell|bio|tox|uptake|immune|antibacterial", name): return "quantity_property/biological_response"
        if re.search(r"stability|reproduc", name): return "quantity_property/stability"
        if re.search(r"performance|accuracy|yield|efficiency|limit of detection", name): return "quantity_property/performance_metric"
        return "quantity_property/structural"
    return None


def classify(payload: dict) -> tuple[str, str, str]:
    name_key = text_key(str(payload.get("canonical_name") or payload.get("raw_name") or ""))
    if name_key in VERIFIED_ALIASES or name_key == "cetyltrimethylammonium bromide":
        return "chemical/organic_molecule", "mapped", "verified_chemical_identity_v3"
    if name_key in METHOD_NAMES:
        return infer_path("method_concept", payload) or "characterization/unclassified_pending", "mapped", "verified_method_identity_v3"
    legacy = payload.get("category_path")
    if legacy in LEGACY_PATH_MAP:
        return LEGACY_PATH_MAP[legacy], "mapped", "legacy_path_v3"
    if legacy in ROLE_FROM_LEGACY:
        guessed = infer_path(str(payload.get("entity_type") or "").casefold(), payload)
        return (guessed, "mapped", "legacy_role_plus_broad_species_v3") if guessed else ("chemical/unclassified_pending", "pending_review", "legacy_role_not_species")
    entity_type = str(payload.get("entity_type") or "").casefold()
    guessed = infer_path(entity_type, payload)
    if guessed:
        return guessed, "mapped", "type_and_name_broad_class_v3"
    for token, path in TYPE_DOMAIN.items():
        if entity_type == token or entity_type.startswith(token + "_"):
            return path, ("pending_review" if path.endswith("unclassified_pending") else "mapped"), "entity_type_v3"
    return "resource/unclassified_pending", "pending_review", "unknown_entity_type"


def concept_identity(payload: dict, category_path: str) -> tuple[str, str, str, str]:
    name = str(payload.get("canonical_name") or payload.get("raw_name") or "").strip()
    key, raw_key = text_key(name), text_key(str(payload.get("raw_name") or ""))
    entity_type = str(payload.get("entity_type") or "").casefold()
    domain, preferred, kind, rule = category_path.split("/", 1)[0], name, entity_type, "exact_typed_name_v3"
    if key in VERIFIED_ALIASES and domain == "chemical":
        preferred, kind, rule = VERIFIED_ALIASES[key], "chemical_concept", "verified_chemical_alias_v3"
        key = text_key(preferred)
    elif key in METHOD_NAMES and (entity_type in METHOD_TYPES or domain in {"characterization", "computation"}):
        preferred, kind, rule = key, "method_concept", "verified_method_name_v3"
    elif raw_key in STEREOSPECIFIC_SPECIES and domain == "chemical":
        preferred, key, kind, rule = STEREOSPECIFIC_SPECIES[raw_key], raw_key, "chemical_concept", "explicit_stereochemical_mention_v3"
    return stable_id("concept", kind or domain, key), preferred, kind or domain, rule


def map_predicate(predicate: str) -> tuple[str, str, float, str]:
    p = text_key(predicate).replace(" ", "_")
    if p in CONTROLLED_RELATIONS:
        return p, "mapped", 1.0, "already_controlled"
    rules = [
        (r"contradict|refut|inconsistent|oppos", "contradicts_explanation"),
        (r"support.*mechanism|support.*explanation|evidence_for|is_interpreted|authors?_attribute|authors?_propose|is_proposed|is_inferred|better_explains", "supports_explanation"),
        (r"predict|forecast|extrapolat", "predicts"), (r"simulat|modeled|modelled|fdtd|ddscat|calculated_by", "modeled_by"),
        (r"no_detect|unchanged|no_clear|does_not_show|did_not_yield|lacks|fails|insufficient|without_evidence", "no_detected_change"),
        (r"decreas|reduc|suppress|weaken|lower|lose|decay|degrad", "decreases"),
        (r"increas|enhanc|promot|improv|amplif|strengthen|higher|greater", "increases"),
        (r"depends|dependent|controls?|tunes?|determines?|requires?|critical|sensitive|responds?_to", "depends_on"),
        (r"correlat|associated|relation|tracks?|covary|linked", "associated_with"),
        (r"outperform|compared|counterpart|relative_to|than$|versus", "compared_with"),
        (r"measure|detect|quantif|shows?|reports?|reveals?|observ|identif|expresses|has_performance|has_result", "has_observation"),
        (r"uses?_instrument|characterized_by|spectroscop|microscop", "measured_by"),
        (r"has_surface|facet|surface_structure", "has_surface_feature"), (r"chirality|handedness|enantiomeric", "has_chirality"),
        (r"morpholog|has_structure|crystal|phase|geometry|shape|assembly_order", "has_structure"),
        (r"contain|component|composed|assembled_from|has_au_core|shell", "has_component"),
        (r"prepared_by|synthesized|produces?|forms?|grows?_on|yield", "produces"),
        (r"derived_from|transforms?|converts?|evolves?|from_", "derived_from"),
        (r"used_for|serves?_as|acts?_as|suited_to|role", "has_role_in"), (r"uses?_reagent|with_.*supports|reagent", "uses_reagent"),
        (r"condition|under_reported|at_higher|at_high|concentration|temperature|ph", "has_condition"),
        (r"precedes|then|sequence|stage", "precedes"),
        (r"affect|drives?|directs?|guides?|mediates?|contributes?|enables?|stabilizes?|binds?|adsorbs?|interacts?|selects?|biases?|induces?|causes?|modulates?", "associated_with"),
    ]
    for pattern, relation in rules:
        if re.search(pattern, p):
            return relation, "mapped", 0.80, "predicate_pattern_v3"
    return "unmapped_claim", "unmapped", 0.0, "conservative_fallback_v3"


def j(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def observation_status(payload: dict, kind: str) -> tuple[str, str, object, object, str, str]:
    raw, unit = payload.get("raw_value"), payload.get("raw_unit")
    normalized, normalized_unit = payload.get("normalized_value"), payload.get("normalized_unit")
    label = str(payload.get("property") or payload.get("raw_name") or "").casefold()
    if "hydrodynamic" in label or "dls" in label: quantity = "hydrodynamic_diameter"
    elif any(x in label for x in ("diameter", "length", "width", "size", "aspect ratio")): quantity = "geometric_dimension"
    elif "concentration" in label or "aliquot" in label: quantity = "concentration_or_amount"
    elif "temperature" in label: quantity = "temperature"
    elif "time" in label or "duration" in label: quantity = "time"
    elif label.strip() == "ph" or "ph " in label: quantity = "ph"
    elif any(x in label for x in ("g_abs", "g_lum", "g_ext", "dissymmetry")): quantity = "chiroptical_dissymmetry"
    else: quantity = "unspecified_" + ("condition" if kind == "conditions" else "measurement")
    raw_text = "" if raw is None else str(raw).strip()
    if normalized is not None: value_type, status = (("composite", "source_normalized") if isinstance(normalized, (dict, list)) else ("numeric", "source_normalized"))
    elif not raw_text or raw_text.casefold() in {"none", "null", "not reported", "n/a"}: value_type, status = "missing", "not_reported"
    elif re.search(r"\b(less than|more than|below|above|approximately|about)|[~<>]", raw_text.casefold()): value_type, status = "bounded_or_approximate", "retained_raw"
    elif len(re.findall(r"[-+]?\d+(?:\.\d+)?", raw_text)) > 1 or any(x in raw_text.casefold() for x in (" to ", " and ", "/")): value_type, status = "composite_or_interval", "retained_raw"
    elif re.search(r"[-+]?\d+(?:\.\d+)?", raw_text): value_type, status = "numeric_unparsed", "retained_raw"
    else: value_type, status = "qualitative", "retained_raw"
    joined = label + " " + raw_text.casefold()
    basis = "stock" if "stock" in joined else "final" if "final" in joined else "unspecified"
    return quantity, value_type, normalized, normalized_unit, status, basis


def _drop_derived(con: sqlite3.Connection) -> None:
    for name in ("normalization_meta", "concept_alias", "mention_identity", "classification_assignment", "canonical_claim", "claim_support", "normalized_observation", "reagent_use", "normalization_decision", "concept", "canonical_method", "entity_identity"):
        con.execute(f"DROP TABLE IF EXISTS {name}")


def build_registry(con: sqlite3.Connection) -> dict:
    con.row_factory = sqlite3.Row
    _drop_derived(con)
    con.executescript("""
    CREATE TABLE normalization_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE concept(id TEXT PRIMARY KEY,preferred_name TEXT NOT NULL,concept_kind TEXT NOT NULL,primary_category_path TEXT NOT NULL,identity_status TEXT NOT NULL,rule_version TEXT NOT NULL,member_count INTEGER NOT NULL,paper_count INTEGER NOT NULL);
    CREATE TABLE concept_alias(concept_id TEXT NOT NULL,alias TEXT NOT NULL,normalized_key TEXT NOT NULL,alias_kind TEXT NOT NULL,source TEXT NOT NULL,PRIMARY KEY(concept_id,normalized_key));
    CREATE TABLE mention_identity(record_id TEXT PRIMARY KEY,concept_id TEXT NOT NULL,decision TEXT NOT NULL,confidence REAL NOT NULL,rule_id TEXT NOT NULL,reason TEXT NOT NULL);
    CREATE TABLE classification_assignment(record_id TEXT PRIMARY KEY,category_path TEXT NOT NULL,status TEXT NOT NULL,rule_id TEXT NOT NULL,legacy_category_path TEXT,reason TEXT NOT NULL);
    CREATE TABLE canonical_claim(claim_record_id TEXT PRIMARY KEY,controlled_predicate TEXT NOT NULL,mapping_status TEXT NOT NULL,confidence REAL NOT NULL,rule_id TEXT NOT NULL,original_predicate TEXT NOT NULL,statement_text TEXT NOT NULL,qualifiers_json TEXT NOT NULL);
    CREATE TABLE claim_support(claim_record_id TEXT NOT NULL,evidence_id TEXT NOT NULL,PRIMARY KEY(claim_record_id,evidence_id));
    CREATE TABLE normalized_observation(record_id TEXT PRIMARY KEY,record_kind TEXT NOT NULL,quantity_kind TEXT NOT NULL,value_type TEXT NOT NULL,raw_value_json TEXT NOT NULL,normalized_value_json TEXT,raw_unit_json TEXT NOT NULL,normalized_unit_json TEXT,conversion_status TEXT NOT NULL,basis TEXT NOT NULL,context_scope_json TEXT NOT NULL,rule_version TEXT NOT NULL);
    CREATE TABLE reagent_use(use_id TEXT PRIMARY KEY,entity_record_id TEXT NOT NULL,step_record_id TEXT,experiment_record_id TEXT,condition_record_id TEXT,role TEXT,role_status TEXT NOT NULL,evidence_ids_json TEXT NOT NULL,rule_version TEXT NOT NULL);
    CREATE TABLE normalization_decision(decision_id TEXT PRIMARY KEY,subject_type TEXT NOT NULL,subject_id TEXT NOT NULL,action TEXT NOT NULL,status TEXT NOT NULL,rule_id TEXT NOT NULL,reason TEXT NOT NULL,created_at TEXT NOT NULL);
    CREATE TABLE canonical_method(id TEXT PRIMARY KEY,name TEXT UNIQUE,rule_version TEXT);
    CREATE TABLE entity_identity(record_id TEXT PRIMARY KEY,canonical_id TEXT,reason TEXT);
    CREATE INDEX idx_concept_category ON concept(primary_category_path);
    CREATE INDEX idx_mention_concept ON mention_identity(concept_id);
    CREATE INDEX idx_claim_predicate ON canonical_claim(controlled_predicate);
    """)
    now, groups, entities = dt.datetime.now(dt.timezone.utc).isoformat(), defaultdict(list), []
    for row in con.execute("SELECT id,doi,payload FROM record WHERE kind='entities' ORDER BY id"):
        payload = json.loads(row["payload"]); category, class_status, class_rule = classify(payload)
        cid, preferred, kind, identity_rule = concept_identity(payload, category)
        item = dict(row_id=row["id"], doi=row["doi"], payload=payload, category=category, class_status=class_status, class_rule=class_rule, cid=cid, preferred=preferred, kind=kind, identity_rule=identity_rule)
        entities.append(item); groups[cid].append(item)
    for cid, members in groups.items():
        first, paths = members[0], [m["category"] for m in members]
        primary = max(set(paths), key=lambda x: (paths.count(x), not x.endswith("unclassified_pending"), x))
        con.execute("INSERT INTO concept VALUES(?,?,?,?,?,?,?,?)", (cid, first["preferred"], first["kind"], primary, "mapped" if len(members) > 1 or first["identity_rule"].startswith("verified") else "singleton", RULE_VERSION, len(members), len({m["doi"] for m in members})))
        for member in members:
            p = member["payload"]
            pairs = [(first["preferred"], "preferred"), (str(p.get("canonical_name") or "").strip(), "canonical_source"), (str(p.get("raw_name") or "").strip(), "raw_mention")]
            pairs += [(a.strip(), "source_alias") for a in (p.get("aliases") or []) if isinstance(a, str) and a.strip()]
            for alias, alias_kind in pairs:
                if alias: con.execute("INSERT OR IGNORE INTO concept_alias VALUES(?,?,?,?,?)", (cid, alias, text_key(alias), alias_kind, member["row_id"]))
    for item in entities:
        p = item["payload"]; decision = "verified_alias" if item["identity_rule"].startswith("verified") else "exact_typed_name" if len(groups[item["cid"]]) > 1 else "retained_singleton"
        confidence = 1.0 if decision != "exact_typed_name" else 0.99
        con.execute("INSERT INTO mention_identity VALUES(?,?,?,?,?,?)", (item["row_id"], item["cid"], decision, confidence, item["identity_rule"], "Original entity retained; samples and batches are never merged."))
        con.execute("INSERT INTO classification_assignment VALUES(?,?,?,?,?,?)", (item["row_id"], item["category"], item["class_status"], item["class_rule"], p.get("category_path"), "Scientific category is separate from experimental role."))
        con.execute("INSERT INTO normalization_decision VALUES(?,?,?,?,?,?,?,?)", (stable_id("decision", "entity", item["row_id"]), "entity", item["row_id"], "map_to_concept", decision, item["identity_rule"], "No source record deleted or rewritten.", now))
        if item["kind"] == "method_concept" and text_key(item["preferred"]) in METHOD_NAMES:
            con.execute("INSERT OR IGNORE INTO canonical_method VALUES(?,?,?)", (item["cid"], item["preferred"], RULE_VERSION))
            con.execute("INSERT INTO entity_identity VALUES(?,?,?)", (item["row_id"], item["cid"], "v3 verified method identity"))
    claims_mapped = 0
    for row in con.execute("SELECT id,payload FROM record WHERE kind='claims' ORDER BY id"):
        p = json.loads(row["payload"]); original = str(p.get("predicate") or "")
        controlled, status, confidence, rule = map_predicate(original); claims_mapped += status == "mapped"
        qualifiers = {k: v for k, v in p.items() if k not in {"predicate", "evidence_ids"}}
        statement = original + ((" | " + j(p.get("object"))) if p.get("object") is not None else "")
        con.execute("INSERT INTO canonical_claim VALUES(?,?,?,?,?,?,?,?)", (row["id"], controlled, status, confidence, rule, original, statement, j(qualifiers)))
        for eid in p.get("evidence_ids") or []:
            con.execute("INSERT OR IGNORE INTO claim_support VALUES(?,?)", (row["id"], row["id"].split("::claims::", 1)[0] + "::evidence::" + str(eid)))
    observation_count = 0
    for row in con.execute("SELECT id,kind,payload FROM record WHERE kind IN ('conditions','measurements') ORDER BY id"):
        p = json.loads(row["payload"]); qkind, vtype, nvalue, nunit, status, basis = observation_status(p, row["kind"])
        context = {k: p.get(k) for k in ("experiment_ref", "sample_ref", "step_ref", "entity_ref", "method_ref", "measurement_basis") if p.get(k) is not None}
        con.execute("INSERT INTO normalized_observation VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (row["id"], row["kind"], qkind, vtype, j(p.get("raw_value")), None if nvalue is None else j(nvalue), j(p.get("raw_unit")), None if nunit is None else j(nunit), status, basis, j(context), RULE_VERSION)); observation_count += 1
    records = {r["id"]: json.loads(r["payload"]) for r in con.execute("SELECT id,payload FROM record")}
    for row in con.execute("SELECT id,doi,payload FROM record WHERE kind='steps' ORDER BY id"):
        p = json.loads(row["payload"])
        for local_entity in p.get("reagent_refs") or []:
            entity_id = f"{row['doi']}::entities::{local_entity}"
            if entity_id not in records: continue
            ep, roles = records[entity_id], list(records[entity_id].get("role_tags") or [])
            legacy = ep.get("category_path")
            if legacy in ROLE_FROM_LEGACY and ROLE_FROM_LEGACY[legacy] not in roles: roles.append(ROLE_FROM_LEGACY[legacy])
            con.execute("INSERT OR IGNORE INTO reagent_use VALUES(?,?,?,?,?,?,?,?,?)", (stable_id("use", entity_id, row["id"]), entity_id, row["id"], f"{row['doi']}::experiments::{p.get('experiment_ref')}" if p.get("experiment_ref") else None, None, ",".join(sorted(set(roles))) or None, "evidence_grounded" if roles else "role_unspecified", j(p.get("evidence_ids") or []), RULE_VERSION))
    for row in con.execute("SELECT id,doi,payload FROM record WHERE kind='conditions' AND json_extract(payload,'$.entity_ref') IS NOT NULL ORDER BY id"):
        p = json.loads(row["payload"]); entity_id = f"{row['doi']}::entities::{p['entity_ref']}"
        if entity_id in records:
            con.execute("INSERT OR IGNORE INTO reagent_use VALUES(?,?,?,?,?,?,?,?,?)", (stable_id("use", entity_id, row["id"]), entity_id, f"{row['doi']}::steps::{p.get('step_ref')}" if p.get("step_ref") else None, f"{row['doi']}::experiments::{p.get('experiment_ref')}" if p.get("experiment_ref") else None, row["id"], None, "role_unspecified", j(p.get("evidence_ids") or []), RULE_VERSION))
    stats = {"rule_version": RULE_VERSION, "built_at": now, "source_entity_records": len(entities), "concepts": len(groups), "mapped_mentions": len(entities), "classification_assignments": len(entities), "classification_pending": sum(x["class_status"] == "pending_review" for x in entities), "claims": con.execute("SELECT count(*) FROM canonical_claim").fetchone()[0], "claims_mapped": claims_mapped, "observations": observation_count, "reagent_uses": con.execute("SELECT count(*) FROM reagent_use").fetchone()[0]}
    for key, value in stats.items(): con.execute("INSERT INTO normalization_meta VALUES(?,?)", (key, j(value)))
    return stats


def validate(con: sqlite3.Connection) -> dict:
    source_entities = con.execute("SELECT count(*) FROM record WHERE kind='entities'").fetchone()[0]
    source_claims = con.execute("SELECT count(*) FROM record WHERE kind='claims'").fetchone()[0]
    source_observations = con.execute("SELECT count(*) FROM record WHERE kind IN ('conditions','measurements')").fetchone()[0]
    placeholders = ",".join("?" for _ in CONTROLLED_RELATIONS)
    checks = {
        "entity_destination_complete": con.execute("SELECT count(*) FROM mention_identity").fetchone()[0] == source_entities,
        "classification_complete": con.execute("SELECT count(*) FROM classification_assignment").fetchone()[0] == source_entities,
        "claim_mapping_complete": con.execute("SELECT count(*) FROM canonical_claim").fetchone()[0] == source_claims,
        "observation_registry_complete": con.execute("SELECT count(*) FROM normalized_observation").fetchone()[0] == source_observations,
        "controlled_predicates_only": con.execute(f"SELECT count(*) FROM canonical_claim WHERE controlled_predicate NOT IN ({placeholders})", tuple(sorted(CONTROLLED_RELATIONS))).fetchone()[0] == 0,
        "missing_concept_targets": con.execute("SELECT count(*) FROM mention_identity m LEFT JOIN concept c ON c.id=m.concept_id WHERE c.id IS NULL").fetchone()[0] == 0,
        "source_record_count": con.execute("SELECT count(*) FROM record").fetchone()[0], "source_support_count": con.execute("SELECT count(*) FROM support").fetchone()[0],
    }
    checks["ok"] = all(v for v in checks.values() if isinstance(v, bool))
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("database", type=Path); parser.add_argument("--validate-only", action="store_true"); args = parser.parse_args()
    con = sqlite3.connect(args.database)
    try:
        if args.validate_only: result = validate(con)
        else:
            with con: result = build_registry(con)
            result["validation"] = validate(con)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally: con.close()


if __name__ == "__main__": main()
