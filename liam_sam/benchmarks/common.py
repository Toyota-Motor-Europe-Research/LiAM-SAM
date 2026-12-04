"""Portable benchmark execution and the published detection-supported exports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from liam_sam.frames import frame_number, ordered_frame_paths
from liam_sam.benchmarks.provenance import dependency_identity, source_identity, validate_dependencies
from liam_sam.benchmarks.validation import ground_truth_identity, validate_run_coverage

BDD_CATEGORIES = {0: "car", 1: "motorcycle", 2: "truck", 3: "rider", 4: "bus", 5: "pedestrian", 6: "bicycle", 7: "train"}
PRESETS = {
    "dancetrack": ("human/liam.yaml", "rf-detr-l", 1120, [0]),
    "sportsmot": ("sports/liam.yaml", "rf-detr-l", 1176, [0]),
    "bdd100k": ("traffic/liam.yaml", "rf-detr-l", 1120, list(BDD_CATEGORIES)),
}


def parser_for(benchmark):
    """Build a CPU-safe CLI; model libraries are imported only by sequence workers."""
    config, detector, resolution, classes = PRESETS[benchmark]
    parser = argparse.ArgumentParser(description=f"LiAM-SAM {benchmark} inference and official evaluation")
    parser.add_argument("--input", type=Path, required=True, help="Split image directory, containing sequence directories")
    parser.add_argument("--output", type=Path, required=True, help="Tracker output directory; writes data/ and completion receipts")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--detector-checkpoint", required=True)
    parser.add_argument("--detector-name", default=detector, choices=("rf-detr-b", "rf-detr-s", "rf-detr-l", "yolox-x"))
    parser.add_argument("--detector-num-classes", type=int, default=len(classes), help="Number of checkpoint class logits, independent of tracked-class filtering")
    parser.add_argument("--detector-resolution", type=int, default=resolution)
    parser.add_argument("--sam-resolution", type=int, default=1024)
    parser.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--config", default=config)
    parser.add_argument("--depth-model-path", help="Local UniK3D snapshot directory with config.json and model.safetensors; required only when depth is enabled")
    parser.add_argument("--tracked-classes", type=int, nargs="+", default=classes)
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE", help="Explicit tracker option; YAML scalar/list value")
    parser.add_argument("--device", default="cuda:0", help="Logical allocated device; the launcher never remaps physical GPUs")
    parser.add_argument("--sequence", action="append", help="Select named sequences; repeat as needed")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-frames", type=int, help="Qualification only; cannot be evaluated as a full benchmark")
    parser.add_argument("--resume", action="store_true", help="Skip only results with a matching completed receipt")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--gt", type=Path, help="Ground truth split; default is --input for MOT-format datasets")
    parser.add_argument("--seqmap", type=Path, help="Official sequence map, required for MOT-format evaluation")
    parser.add_argument("--eval-cores", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print selection without importing model libraries")
    parser.add_argument("--worker-sequence", help=argparse.SUPPRESS)
    return parser


def model_config(args):
    import yaml
    config = dict(conf_liam=args.config, detector_name=args.detector_name,
                  detector_ckpt=args.detector_checkpoint, detector_num_classes=args.detector_num_classes,
                  detector_resolution=args.detector_resolution, sam_resolution=args.sam_resolution,
                  sam2_checkpoint=args.sam2_checkpoint, model_cfg=args.model_cfg,
                  tracked_classes=args.tracked_classes, device=args.device,
                  offload_cache_to_cpu=False)
    if args.depth_model_path is not None:
        config["depth_model_path"] = args.depth_model_path
    if args.max_frames is not None:
        config["max_frame_num_to_track"] = args.max_frames
    for item in args.override:
        key, sep, value = item.partition("=")
        if not sep or not key or key in config:
            raise ValueError(f"Invalid or duplicate override {item!r}; use the dedicated option for model fields")
        config[key] = yaml.safe_load(value)
    return config


def select_sequences(args, benchmark):
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num-shards >= 1 and 0 <= shard-index < num-shards")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max-frames must be positive")
    if args.max_frames is not None and not args.skip_eval:
        raise ValueError("A short qualification requires --skip-eval")
    if not args.input.is_dir():
        raise FileNotFoundError(args.input)
    for path in (args.sam2_checkpoint, args.detector_checkpoint):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    sequences = sorted(p.name for p in args.input.iterdir() if p.is_dir() and (benchmark == "bdd100k" or (p / "img1").is_dir()))
    if args.sequence:
        missing = set(args.sequence) - set(sequences)
        if missing:
            raise ValueError(f"Unknown sequences: {sorted(missing)}")
        sequences = [s for s in sequences if s in args.sequence]
    if not sequences:
        raise ValueError("No sequence directories found")
    return sequences[args.shard_index::args.num_shards]


def export_mot(state, path, detection_supported=True):
    """Write the historical NTO export, preserving box and score precision."""
    matched = state["detections"]["matched"]
    rows = []
    for index, name in sorted(state["frame_names"].items()):
        boxes = matched["bboxes"].get(index, {})
        scores = matched["scores"].get(index, {})
        categories = matched["categories"].get(index, {})
        for track_id, (x1, y1, x2, y2) in sorted(boxes.items()):
            if detection_supported and categories.get(track_id, -1) == -1:
                continue
            frame = frame_number(name)
            rows.append(f"{frame},{int(track_id)},{float(x1):.3f},{float(y1):.3f},{float(x2)-float(x1):.3f},{float(y2)-float(y1):.3f},{float(scores.get(track_id, 0)):.6f},-1,-1,-1")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(rows), encoding="utf-8")


def export_bdd(state, path, sequence):
    """Write BDD box-track JSON with every frame and a fixed checkpoint class map."""
    matched, frames, ids = state["detections"]["matched"], [], {}
    for index, name in sorted(state["frame_names"].items()):
        labels = []
        for track_id, box in matched["bboxes"].get(index, {}).items():
            ids.setdefault(track_id, len(ids))
            category = matched["categories"].get(index, {}).get(track_id, -1)
            if category == -1:
                continue
            if category not in BDD_CATEGORIES:
                raise ValueError(f"Unknown BDD checkpoint class ID: {category}")
            labels.append({"id": str(ids[track_id]), "category": BDD_CATEGORIES[category],
                           "category_id": int(category), "attributes": {"crowd": False, "occluded": False, "truncated": False},
                           "box2d": dict(zip(("x1", "y1", "x2", "y2"), map(float, box)))})
        filename = Path(str(name)).name
        if frame_number(filename) != int(index) + 1:
            raise ValueError("BDD frame suffix must equal the zero-based frame index plus one")
        frames.append({"name": filename, "videoName": sequence,
                       "frameIndex": int(index), "index": int(index), "labels": labels})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(frames), encoding="utf-8")


def normalized_seqmap(source, destination, expected_sequences):
    """Accept official headerless maps without losing their first sequence."""
    names = [line.strip().split(",")[0] for line in Path(source).read_text().splitlines() if line.strip()]
    if names and names[0].lower() in {"name", "sequence", "seq"}:
        names = names[1:]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate sequence names in sequence map")
    if set(names) != set(expected_sequences):
        raise ValueError("Sequence map must cover every sequence in the input split exactly")
    Path(destination).write_text("name\n" + "\n".join(names) + "\n")
    return names


def evaluate(args, benchmark):
    """Invoke TrackEval's dataset and metric implementations without metric rewrites."""
    import trackeval
    if args.split == "test":
        raise ValueError("Test ground truth is not distributed; use --skip-eval and the official evaluation service")
    if args.num_shards != 1 or args.sequence or args.max_frames:
        raise ValueError("Evaluate the complete output separately with --eval-only and no selection/sharding")
    out = args.output.resolve()
    identity = run_identity(args, benchmark)
    sequences = select_sequences(args, benchmark)
    validate_run_coverage(out, benchmark, args.split, identity, sequences)
    sequence_frames = {}
    for sequence in sequences:
        receipt = validate_receipt(args, benchmark, sequence, identity)
        sequence_frames[sequence] = receipt["images"]["frames"]
    config = {"GT_FOLDER": str((args.gt or args.input).resolve()), "TRACKERS_FOLDER": str(out.parent),
              "TRACKERS_TO_EVAL": [out.name], "TRACKER_SUB_FOLDER": "data", "OUTPUT_FOLDER": str(out.parent),
              "SPLIT_TO_EVAL": args.split, "PRINT_CONFIG": True}
    if benchmark == "bdd100k":
        if args.gt is None:
            raise ValueError("BDD evaluation requires --gt pointing to normalized BDD JSON annotations")
        dataset_cls = trackeval.datasets.BDD100K
        config["CLASSES_TO_EVAL"] = list(BDD_CATEGORIES.values())
    else:
        if args.seqmap is None or not args.seqmap.is_file():
            raise ValueError("An official --seqmap file is required for complete evaluation")
        dataset_cls = trackeval.datasets.MotChallenge2DBox
        normalized = out / "evaluation_seqmap.txt"
        normalized_seqmap(args.seqmap, normalized, sequences)
        config.update(SEQMAP_FILE=str(normalized), CLASSES_TO_EVAL=["pedestrian"],
                      SKIP_SPLIT_FOL=True, DO_PREPROC=True, INPUT_AS_ZIP=False,
                      BENCHMARK="DanceTrack" if benchmark == "dancetrack" else "SportsMOT")
    ground_truth = ground_truth_identity(args.gt or args.input, benchmark, sequence_frames)
    eval_config = {"USE_PARALLEL": args.eval_cores > 1, "NUM_PARALLEL_CORES": args.eval_cores,
                   "PRINT_RESULTS": True, "DISPLAY_LESS_PROGRESS": True, "OUTPUT_SUMMARY": True,
                   "OUTPUT_DETAILED": True, "PLOT_CURVES": False, "BREAK_ON_ERROR": True}
    (out / "evaluation_protocol.json").write_text(json.dumps({"dataset": config, "evaluator": eval_config, "ground_truth": ground_truth}, indent=2))
    trackeval.Evaluator(eval_config).evaluate([dataset_cls(config)], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
    if ground_truth_identity(args.gt or args.input, benchmark, sequence_frames) != ground_truth:
        raise ValueError("Ground truth changed during evaluation")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sha256():
    root = Path(__file__).resolve().parents[1]
    return source_identity(root)["sha256"]


def checkpoint_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": file_sha256(path)}


def run_identity(args, benchmark):
    """Hash model inputs once per launcher, outside per-sequence workers."""
    identity = {"benchmark": benchmark, "config": model_config(args),
                "input": str(args.input.resolve()), "source_sha256": source_sha256(),
                "checkpoints": [checkpoint_identity(args.sam2_checkpoint), checkpoint_identity(args.detector_checkpoint)]}
    identity["dependencies"] = dependency_identity(identity["config"])
    return identity


def identity_sha256(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def image_identity(args, benchmark, sequence):
    images = args.input / sequence / ("" if benchmark == "bdd100k" else "img1")
    paths = ordered_frame_paths(images)
    if not paths:
        raise ValueError(f"No JPEG frames in {sequence}")
    if [frame_number(path) for path in paths] != list(range(1, len(paths) + 1)):
        raise ValueError(f"Expected consecutive one-based JPEG frame numbers in {sequence}")
    if benchmark != "bdd100k":
        import configparser
        metadata = configparser.ConfigParser()
        metadata.read(args.input / sequence / "seqinfo.ini")
        if not metadata.has_option("Sequence", "seqLength") or metadata.getint("Sequence", "seqLength") != len(paths):
            raise ValueError(f"Image count disagrees with seqinfo.ini in {sequence}")
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return {"directory": str(images.resolve()), "frames": len(paths), "listing_sha256": digest.hexdigest()}


def validate_receipt(args, benchmark, sequence, identity, require_complete=True):
    suffix = ".json" if benchmark == "bdd100k" else ".txt"
    output = args.output / "data" / (sequence + suffix)
    receipt = args.output / "status" / (sequence + ".json")
    if not output.is_file() or not receipt.is_file():
        raise ValueError(f"Missing output or completion receipt: {sequence}")
    saved = json.loads(receipt.read_text())
    images = image_identity(args, benchmark, sequence)
    if saved.get("run_sha256") != identity_sha256(identity):
        raise ValueError(f"Run configuration, checkpoint or source identity changed: {sequence}")
    if saved.get("images") != images or saved.get("output_sha256") != file_sha256(output):
        raise ValueError(f"Image identity or output content changed: {sequence}")
    if require_complete and (saved.get("max_frames") is not None or saved.get("processed_frames") != images["frames"]):
        raise ValueError(f"Incomplete sequence cannot be evaluated: {sequence}")
    return saved


def run_sequence(args, benchmark, sequence):
    import torch
    from liam_sam.inference import track_video
    config = model_config(args)
    images = args.input / sequence / ("" if benchmark == "bdd100k" else "img1")
    suffix = ".json" if benchmark == "bdd100k" else ".txt"
    output = args.output / "data" / (sequence + suffix)
    receipt = args.output / "status" / (sequence + ".json")
    manifest = json.loads((args.output / f"run_shard{args.shard_index}.json").read_text())
    identity = manifest["identity"]
    if identity["source_sha256"] != source_sha256() or identity["config"] != config:
        raise ValueError("Source/config changed after launcher started")
    validate_dependencies(identity["dependencies"], config)
    for checkpoint in identity["checkpoints"]:
        stat = Path(checkpoint["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (checkpoint["bytes"], checkpoint["mtime_ns"]):
            raise ValueError("Checkpoint changed after launcher started")
    images_receipt = image_identity(args, benchmark, sequence)
    if args.resume and (output.exists() or receipt.exists()):
        validate_receipt(args, benchmark, sequence, identity, require_complete=args.max_frames is None)
        print(f"Completed result retained: {sequence}", flush=True)
        return
    if output.exists() or receipt.exists():
        raise FileExistsError(f"Refusing to overwrite {sequence}; use a new output directory or matching --resume")
    is_cuda = args.device.startswith("cuda")
    if is_cuda:
        torch.cuda.set_device(args.device)
    with torch.inference_mode(), torch.autocast("cuda" if is_cuda else "cpu", dtype=torch.bfloat16, enabled=is_cuda):
        state = track_video(config, str(images), prefer_yml_conf=False)
    validate_dependencies(identity["dependencies"], config)
    if identity["source_sha256"] != source_sha256():
        raise ValueError("Source changed during sequence execution")
    if benchmark == "bdd100k":
        export_bdd(state, output, sequence)
    else:
        export_mot(state, output)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"sequence": sequence, "run_sha256": identity_sha256(identity),
                                  "output_sha256": file_sha256(output), "images": images_receipt,
                                  "processed_frames": state["processed_frame_count"], "max_frames": args.max_frames,
                                  "runtime": state.get("runtime_metadata", {})}, indent=2))
    print(f"Completed {sequence}: {output}", flush=True)


def main(benchmark, argv=None):
    parser = parser_for(benchmark)
    args = parser.parse_args(argv)
    try:
        sequences = select_sequences(args, benchmark)
        config = model_config(args)
        if args.dry_run:
            print(json.dumps({"benchmark": benchmark, "sequences": sequences, "config": config}, indent=2))
            return
        args.output.mkdir(parents=True, exist_ok=True)
        if args.worker_sequence:
            if args.worker_sequence not in sequences:
                raise ValueError("Worker sequence is outside the selected shard")
            run_sequence(args, benchmark, args.worker_sequence)
            return
        if not args.eval_only:
            manifest_path = args.output / f"run_shard{args.shard_index}.json"
            manifest = {"benchmark": benchmark, "identity": run_identity(args, benchmark), "sequences": sequences, "split": args.split}
            if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Output directory belongs to a different run identity or sequence selection")
            manifest_path.write_text(json.dumps(manifest, indent=2))
            module = f"liam_sam.benchmarks.{benchmark}.run_{benchmark}"
            base_args = list(sys.argv[1:] if argv is None else argv)
            for sequence in sequences:
                subprocess.run([sys.executable, "-m", module, *base_args, "--worker-sequence", sequence], check=True)
        if not args.skip_eval:
            evaluate(args, benchmark)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
