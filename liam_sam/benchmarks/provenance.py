"""Benchmark input identities without constructing or importing depth models."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".cu", ".cuh", ".cpp", ".cc", ".h", ".so", ".pyd"}
DEPTH_PREPROCESSING = "unit_rgb_to_float32_byte_rgb_v1"


def file_identity(path, *, content=True):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    result = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if content:
        with path.open("rb") as stream:
            result["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def source_identity(root):
    """Include native sources and installed extensions, excluding bytecode caches."""
    root = Path(root).resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and "__pycache__" not in path.parts:
            with path.open("rb") as stream:
                files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"path": str(root), "sha256": hashlib.sha256(encoded).hexdigest(), "files": files}


def tracker_identity(config):
    """Bind the YAML bytes and the same precedence rules used by the factory."""
    from liam_sam.build_sam import _resolve_liam_sam_config_path, resolve_liam_config
    from liam_sam.inference import _RUNTIME_KEYS, _YOLOX_KEYS

    reference = Path(config.get("conf_liam") or "human/liam.yaml").expanduser()
    path = reference if reference.is_file() else _resolve_liam_sam_config_path(reference)[0]
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Tracker configuration must resolve to a local YAML file: {reference}")
    overrides = {key: value for key, value in config.items() if key not in _RUNTIME_KEYS | _YOLOX_KEYS}
    resolved = resolve_liam_config(str(path), prefer_conf=False, **overrides)
    for key, value in (("clear_old_state", True), ("keep_lowres_pred", False),
                       ("store_lowres_pred_as_bool", False), ("device", "cuda"),
                       ("image_size", 1024),
                       ("image_size_detector", 512 if config.get("detector_name") == "rf-detr-s" else 1120)):
        resolved.setdefault(key, value)
    if resolved.get("ckpt_path"):
        resolved["ckpt_path"] = str(Path(resolved["ckpt_path"]).expanduser().resolve())
    # Fail here if a nonportable object was supplied as a tracker override.
    json.dumps(resolved, sort_keys=True, allow_nan=False)
    return {"yaml": file_identity(path), "resolved": resolved}


def depth_source_root():
    """Locate the optional top-level package without executing its imports."""
    spec = importlib.util.find_spec("unik3d")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Depth requires an installed UniK3D package; see INSTALL.md")
    locations = list(spec.submodule_search_locations)
    if len(locations) != 1:
        raise ValueError("UniK3D must resolve to one source directory")
    return Path(locations[0])


def dependency_identity(config, *, hash_weights=True):
    tracker = tracker_identity(config)
    result = {"tracker": tracker, "depth": None, "detector_files": {}}
    experiment = config.get("yolox_exp_file")
    if experiment is not None:
        experiment = Path(experiment).expanduser()
        if not experiment.is_file():
            raise FileNotFoundError(f"Missing local YOLOX experiment file: {experiment}")
        result["detector_files"]["yolox_exp_file"] = file_identity(experiment)
    path = config.get("depth_model_path")
    if not tracker["resolved"].get("use_depth", False):
        if path is not None:
            raise ValueError("depth_model_path was supplied but use_depth is disabled")
        return result
    from liam_sam.depth import local_depth_path
    path = local_depth_path(path)
    result["depth"] = {
        "snapshot": {"config": file_identity(path / "config.json"),
                     "weights": file_identity(path / "model.safetensors", content=hash_weights)},
        "source": source_identity(depth_source_root()),
        "input_preprocessing": DEPTH_PREPROCESSING,
        "attention_backend": "torch_sdpa",
        "load": {"local_files_only": True, "strict": True, "map_location": "cpu"},
    }
    return result


def validate_dependencies(saved, config):
    """Check YAML/source bytes each sequence; large weight bytes at launcher time."""
    current = dependency_identity(config, hash_weights=False)
    comparable = json.loads(json.dumps(saved))
    if comparable["depth"] is not None:
        comparable["depth"]["snapshot"]["weights"].pop("sha256", None)
    if current != comparable:
        raise ValueError("Tracker YAML, resolved settings or depth dependency changed after launcher started")
