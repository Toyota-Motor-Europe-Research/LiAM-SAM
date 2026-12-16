"""Resume identities bind external configuration and optional depth inputs."""
import json
import os
from pathlib import Path

import pytest

from liam_sam.benchmarks import common, provenance


def arguments(tmp_path, *, depth=False):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    images = tmp_path / "images"
    (images / "seq" / "img1").mkdir(parents=True)
    (images / "seq" / "img1" / "000001.jpg").touch()
    (images / "seq" / "seqinfo.ini").write_text("[Sequence]\nseqLength=1\n")
    config = tmp_path / "tracker.yaml"
    config.write_text(f"use_depth: {str(depth).lower()}\nconf_thd_new_tracker: 0.5\n")
    return common.parser_for("dancetrack").parse_args([
        "--input", str(images), "--output", str(tmp_path / "output"),
        "--sam2-checkpoint", str(checkpoint), "--detector-checkpoint", str(checkpoint),
        "--config", str(config), "--device", "cpu"])


def complete_receipt(args, identity):
    output = args.output / "data" / "seq.txt"
    output.parent.mkdir(parents=True)
    output.write_text("1,1,0,0,10,10,1,-1,-1,-1")
    status = args.output / "status" / "seq.json"
    status.parent.mkdir()
    status.write_text(json.dumps({"run_sha256": common.identity_sha256(identity),
        "images": common.image_identity(args, "dancetrack", "seq"),
        "output_sha256": common.file_sha256(output), "max_frames": None, "processed_frames": 1}))


def depth_fixture(args, tmp_path, monkeypatch):
    depth = tmp_path / "depth"
    depth.mkdir()
    (depth / "config.json").write_text('{"model": "fixture"}')
    (depth / "model.safetensors").write_bytes(b"weightA")
    source = tmp_path / "unik3d"
    source.mkdir()
    (source / "model.py").write_text("value = 1\n")
    monkeypatch.setattr(provenance, "depth_source_root", lambda: source)
    args.depth_model_path = str(depth)
    return depth, source


def test_external_yaml_change_rejects_receipt_even_same_size_and_timestamp(tmp_path):
    args = arguments(tmp_path)
    original = common.run_identity(args, "dancetrack")
    complete_receipt(args, original)
    common.validate_receipt(args, "dancetrack", "seq", original)
    config = Path(args.config)
    stat = config.stat()
    config.write_text(config.read_text().replace("0.5", "0.7"))
    os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    changed = common.run_identity(args, "dancetrack")
    assert changed["dependencies"]["tracker"]["resolved"]["conf_thd_new_tracker"] == 0.7
    with pytest.raises(ValueError, match="identity changed"):
        common.validate_receipt(args, "dancetrack", "seq", changed)
    with pytest.raises(ValueError, match="dependency changed"):
        provenance.validate_dependencies(original["dependencies"], common.model_config(args))


def test_no_depth_never_discovers_optional_dependency(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    def forbidden():
        raise AssertionError("No-depth run looked up UniK3D")
    monkeypatch.setattr(provenance, "depth_source_root", forbidden)
    assert common.run_identity(args, "dancetrack")["dependencies"]["depth"] is None
    assert "depth_model_path" not in common.model_config(args)
    args.depth_model_path = str(tmp_path / "unused")
    with pytest.raises(ValueError, match="use_depth is disabled"):
        common.run_identity(args, "dancetrack")


def test_depth_requires_explicit_complete_local_snapshot(tmp_path, monkeypatch):
    args = arguments(tmp_path, depth=True)
    with pytest.raises(ValueError, match="Depth requires"):
        common.run_identity(args, "dancetrack")
    args.depth_model_path = str(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="config.json"):
        common.run_identity(args, "dancetrack")


def test_depth_weights_source_and_preprocessing_bound(tmp_path, monkeypatch):
    args = arguments(tmp_path, depth=True)
    depth, source = depth_fixture(args, tmp_path, monkeypatch)
    identity = common.run_identity(args, "dancetrack")
    dep = identity["dependencies"]["depth"]
    assert dep["input_preprocessing"] == "unit_rgb_to_float32_byte_rgb_v1"
    assert dep["attention_backend"] == "torch_sdpa"
    assert dep["snapshot"]["config"]["sha256"]
    assert dep["source"]["files"] == {"model.py": common.file_sha256(source / "model.py")}
    provenance.validate_dependencies(identity["dependencies"], common.model_config(args))
    weight = depth / "model.safetensors"
    stat = weight.stat()
    weight.write_bytes(b"weightB")
    os.utime(weight, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert common.identity_sha256(common.run_identity(args, "dancetrack")) != common.identity_sha256(identity)
    (source / "model.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="dependency changed"):
        provenance.validate_dependencies(identity["dependencies"], common.model_config(args))


def test_depth_config_same_path_change_rejected_during_worker(tmp_path, monkeypatch):
    args = arguments(tmp_path, depth=True)
    depth, source = depth_fixture(args, tmp_path, monkeypatch)
    identity = common.run_identity(args, "dancetrack")
    (depth / "config.json").write_text('{"model": "changed"}')
    with pytest.raises(ValueError, match="dependency changed"):
        provenance.validate_dependencies(identity["dependencies"], common.model_config(args))


def test_native_sources_and_installed_extensions_bound(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    for name in ("module.py", "kernel.cu", "header.cuh", "extension.so", "config.yaml"):
        (root / name).write_bytes(b"A")
    first = provenance.source_identity(root)
    assert set(first["files"]) == {"module.py", "kernel.cu", "header.cuh", "extension.so", "config.yaml"}
    (root / "kernel.cu").write_bytes(b"B")
    assert provenance.source_identity(root)["sha256"] != first["sha256"]
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "module.pyc").write_bytes(b"cache")
    assert not any("__pycache__" in name for name in provenance.source_identity(root)["files"])


def test_cli_depth_path_reaches_factory_config(tmp_path):
    args = arguments(tmp_path, depth=True)
    args.depth_model_path = str(tmp_path / "depth")
    assert common.model_config(args)["depth_model_path"] == args.depth_model_path


def test_external_yolox_experiment_same_path_change_rejects_resume(tmp_path):
    args = arguments(tmp_path)
    args.detector_name = "yolox-x"
    experiment = tmp_path / "experiment.py"
    experiment.write_text("value = 1\n")
    args.override = ["yolox_exp_file=" + str(experiment)]
    identity = common.run_identity(args, "dancetrack")
    complete_receipt(args, identity)
    assert identity["dependencies"]["detector_files"]["yolox_exp_file"]["sha256"] == common.file_sha256(experiment)
    stat = experiment.stat()
    experiment.write_text("value = 2\n")
    os.utime(experiment, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    changed = common.run_identity(args, "dancetrack")
    with pytest.raises(ValueError, match="identity changed"):
        common.validate_receipt(args, "dancetrack", "seq", changed)
    with pytest.raises(ValueError, match="dependency changed"):
        provenance.validate_dependencies(identity["dependencies"], common.model_config(args))
    experiment.unlink()
    with pytest.raises(FileNotFoundError, match="YOLOX experiment"):
        common.run_identity(args, "dancetrack")
