"""Validated live-demo arguments, without importing a model or opening a camera."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SAM_BACKBONES = {
    "t": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "s": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "b": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "l": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
}


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def positive_float(value):
    value = float(value)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be positive and finite")
    return value


def parse_override(spec):
    """Parse a YAML scalar under one exact tracker leaf name."""
    key, separator, raw = spec.partition("=")
    if not separator or not key.isidentifier() or not raw.strip():
        raise argparse.ArgumentTypeError("expected KEY=VALUE with an exact config leaf name")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(f"invalid YAML value: {exc}") from exc
    if isinstance(value, (dict, list)):
        raise argparse.ArgumentTypeError("tracker overrides must be scalar values")
    return key, value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Track objects from a webcam or video with LiAMSAM.")
    parser.add_argument("--input", help="Video file or stream URL; omit to open a webcam.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-width", type=positive_int, default=1280)
    parser.add_argument("--camera-height", type=positive_int, default=720)
    parser.add_argument("--camera-fourcc", default="MJPG")
    parser.add_argument("--camera-read-timeout", type=positive_float, default=5.0)
    parser.add_argument("--target-fps", type=positive_float, default=5.0,
                        help="Camera sampling rate or file processing rate; never a throughput guarantee.")
    parser.add_argument("--max-frames", type=positive_int)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--boxes-only", action="store_true")
    parser.add_argument("--no-ids", action="store_true")
    parser.add_argument("--mask-alpha", type=float, default=0.38)
    parser.add_argument("--save-output", help="Write MP4 at the source file FPS, or --target-fps for cameras.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--offload-cache-to-cpu", action="store_true")
    parser.add_argument("--conf-liam", default=str(PACKAGE_ROOT / "configs/liam/human/liam.yaml"))
    parser.add_argument("--sam-backbone", choices=tuple(SAM_BACKBONES), default=None,
                        help="SAM2.1 architecture, default large. Explicit custom checkpoint names need this or --model-cfg.")
    parser.add_argument("--sam2-checkpoint", help="Local SAM2.1 checkpoint, never bundled with this package.")
    parser.add_argument("--depth-model-path", help="Local UniK3D snapshot; required only by depth configurations.")
    parser.add_argument("--sam-checkpoint-dir", default=os.environ.get("LIAMSAM_SAM2_CKPT_DIR", "checkpoints"))
    parser.add_argument("--model-cfg", help="Package-relative SAM configuration, paired with the checkpoint.")
    parser.add_argument("--sam-resolution", type=positive_int, default=1024,
                        help="Square SAM encoder size, a multiple of 64; separate from detector and camera sizes.")
    parser.add_argument("--detector-name", choices=("rf-detr-s", "rf-detr-b", "rf-detr-l"), default="rf-detr-l")
    parser.add_argument("--detector-ckpt", default="hosted",
                        help="hosted uses official COCO weights; otherwise pass a local fine-tuned checkpoint.")
    parser.add_argument("--detector-num-classes", type=positive_int,
                        help="Number of custom detector output classes, independent of classes selected for tracking.")
    parser.add_argument("--detector-resolution", "--resolution", dest="detector_resolution", type=positive_int, default=1120,
                        help="RF-DETR square processing size, architecture-dependent multiples. --resolution is a compatibility alias.")
    parser.add_argument("--tracked-classes", nargs="+", type=int,
                        help="Hosted COCO person is 1. Custom models use their training label IDs, often person=0.")
    parser.add_argument("--liam-override", dest="liam_overrides", action="append", type=parse_override, default=[], metavar="KEY=VALUE")
    parser.add_argument("--print-config", action="store_true", help="Validate and print resolved options without loading weights or video.")
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args(argv)
    if len(args.camera_fourcc) != 4:
        parser.error("--camera-fourcc must contain exactly four characters")
    if not 0 <= args.mask_alpha <= 1:
        parser.error("--mask-alpha must be between 0 and 1")
    detector_multiple = 32 if args.detector_name == "rf-detr-s" else 56
    if args.detector_resolution % detector_multiple:
        parser.error(f"--detector-resolution must be a multiple of {detector_multiple} for {args.detector_name}")
    if args.sam_resolution % 64:
        parser.error("--sam-resolution must be a multiple of 64")
    if args.camera_index < 0:
        parser.error("--camera-index cannot be negative")
    try:
        build_tracker_conf(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    return args


def resolve_sam(args):
    inferred = None
    if args.sam2_checkpoint:
        name = Path(args.sam2_checkpoint).name
        inferred = next((key for key, (filename, _) in SAM_BACKBONES.items() if filename == name), None)
    if args.sam_backbone and inferred and args.sam_backbone != inferred:
        raise ValueError("--sam-backbone does not match the recognized SAM checkpoint filename")
    if args.sam2_checkpoint and not (inferred or args.sam_backbone or args.model_cfg):
        raise ValueError("a custom SAM checkpoint name requires --sam-backbone or --model-cfg")
    backbone = args.sam_backbone or inferred or "l"
    filename, config = SAM_BACKBONES[backbone]
    if args.model_cfg:
        selected = next((key for key, (_, name) in SAM_BACKBONES.items() if name == args.model_cfg), None)
        if selected and (args.sam_backbone or inferred) and selected != backbone:
            raise ValueError("--model-cfg does not match the selected SAM backbone")
    return args.sam2_checkpoint or str(Path(args.sam_checkpoint_dir) / filename), args.model_cfg or config


def _resolve_tracker_config(value):
    """Resolve an explicit file or a packaged tracker alias without model imports."""
    reference = Path(value).expanduser()
    if reference.is_file():
        return reference.resolve()
    if not reference.is_absolute():
        relative = Path(*reference.parts[1:]) if reference.parts[:1] == ("liam_sam",) else reference
        candidates = [PACKAGE_ROOT / relative, PACKAGE_ROOT / "configs/liam" / relative,
                      PACKAGE_ROOT / "configs" / relative]
        if not reference.suffix:
            candidates += [path.with_suffix(suffix) for path in candidates for suffix in (".yaml", ".yml")]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"Tracker configuration not found: {value}")


def _config_leaves(path):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    leaves = {}
    def visit(node):
        for key, value in node.items():
            if isinstance(value, dict):
                visit(value)
            else:
                leaves[key] = value
    visit(config)
    return leaves


def build_tracker_conf(args):
    checkpoint, model_cfg = resolve_sam(args)
    config_path = _resolve_tracker_config(args.conf_liam)
    hosted = args.detector_ckpt.lower() in {"hosted", "none", "pretrained"}
    if hosted and args.detector_num_classes is not None:
        raise ValueError("--detector-num-classes applies only to a custom detector checkpoint")
    classes = args.tracked_classes
    if classes is None:
        if not hosted:
            raise ValueError("custom detectors require explicit --tracked-classes and --detector-num-classes")
        classes = [1]
    if not hosted and args.detector_num_classes is None:
        raise ValueError("custom detectors require --detector-num-classes")
    if len(set(classes)) != len(classes) or any(value < 0 for value in classes):
        raise ValueError("--tracked-classes must contain unique nonnegative IDs")
    if hosted and any(value < 1 or value > 90 for value in classes):
        raise ValueError("hosted COCO detector IDs are between 1 and 90; person is 1")
    if not hosted and any(value >= args.detector_num_classes for value in classes):
        raise ValueError("a tracked class is outside the custom detector class count")
    result = {
        "conf_liam": str(config_path), "model_cfg": model_cfg,
        "sam2_checkpoint": checkpoint, "sam_resolution": args.sam_resolution,
        "detector_name": args.detector_name, "detector_ckpt": None if hosted else args.detector_ckpt,
        "detector_resolution": args.detector_resolution, "tracked_classes": classes,
        "device": args.device, "offload_cache_to_cpu": args.offload_cache_to_cpu,
    }
    if not hosted:
        result["detector_num_classes"] = args.detector_num_classes
    if args.depth_model_path is not None:
        result["depth_model_path"] = args.depth_model_path
    leaves = _config_leaves(config_path)
    seen = set()
    for key, value in args.liam_overrides:
        if key not in leaves or key in result:
            raise ValueError(f"unknown or reserved tracker override: {key}")
        if key in seen:
            raise ValueError(f"duplicate tracker override: {key}")
        if key == "fps" and (isinstance(value, bool) or not isinstance(value, (int, float))
                             or not 0 < value < float("inf")):
            raise ValueError("fps must be positive and finite")
        original = leaves[key]
        if original is not None and value is not None:
            valid = type(value) is type(original) or (type(original) is float and type(value) is int)
            if not valid:
                raise ValueError(f"{key} expects {type(original).__name__}, got {type(value).__name__}")
        seen.add(key)
        result[key] = value
    depth_enabled = result.get("use_depth", leaves.get("use_depth", False))
    if depth_enabled and args.depth_model_path is None:
        raise ValueError("depth configurations require --depth-model-path")
    if not depth_enabled and args.depth_model_path is not None:
        raise ValueError("--depth-model-path was supplied but use_depth is disabled")
    return result


def main(argv=None):
    args = parse_args(argv)
    conf = build_tracker_conf(args)
    if args.print_config:
        print(json.dumps(conf, indent=2, sort_keys=True))
        return 0
    from .viewer import run
    return run(args, conf)
