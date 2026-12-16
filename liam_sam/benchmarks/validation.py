"""Bind official ground truth to the completed image split before evaluation."""
from __future__ import annotations

import configparser
import json
from pathlib import Path

from liam_sam.frames import frame_number
from liam_sam.benchmarks.provenance import file_identity


def ground_truth_identity(root, benchmark, sequence_frames):
    """Validate coverage and metadata, reading one annotation sequence at a time."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if benchmark == "bdd100k":
        expected = {name + ".json" for name in sequence_frames}
        # BDD100K TrackEval scans every directory entry, not an external seqmap.
        if {path.name for path in root.iterdir()} != expected:
            raise ValueError("BDD ground truth must cover the complete input sequence set exactly")
    result = {}
    for sequence, count in sorted(sequence_frames.items()):
        if benchmark == "bdd100k":
            path = root / (sequence + ".json")
            frames = json.loads(path.read_text())
            if not isinstance(frames, list) or len(frames) != count:
                raise ValueError(f"BDD ground-truth frame count differs from completed images: {sequence}")
            indices = [frame.get("index") for frame in frames]
            if any(type(index) is not int for index in indices) or sorted(indices) != list(range(count)):
                raise ValueError(f"BDD ground truth needs consecutive zero-based index values: {sequence}")
            frames.sort(key=lambda frame: frame["index"])
            raw_indices = [frame.get("frameIndex") for frame in frames]
            if any(index is not None for index in raw_indices):
                if any(type(index) is not int for index in raw_indices) or raw_indices not in (list(range(count)), list(range(1, count + 1))):
                    raise ValueError(f"BDD frameIndex disagrees with normalized index values: {sequence}")
            for index, frame in enumerate(frames):
                name = frame.get("name")
                if not isinstance(name, str) or frame_number(name) != index + 1:
                    raise ValueError(f"BDD frame name disagrees with normalized index: {sequence}")
                stem = Path(name).stem
                if not stem.isdecimal() and stem.rsplit("-", 1)[0] != sequence:
                    raise ValueError(f"BDD frame name identifies another video: {sequence}")
                if frame.get("videoName", sequence) != sequence:
                    raise ValueError(f"BDD videoName disagrees with sequence: {sequence}")
            result[sequence] = {"frames": count, "annotations": file_identity(path)}
        else:
            metadata_path = root / sequence / "seqinfo.ini"
            metadata = configparser.ConfigParser()
            metadata.read(metadata_path)
            if not metadata.has_option("Sequence", "seqLength") or metadata.getint("Sequence", "seqLength") != count:
                raise ValueError(f"MOT ground-truth seqLength differs from completed images: {sequence}")
            path = root / sequence / "gt" / "gt.txt"
            result[sequence] = {"frames": count, "annotations": file_identity(path),
                                "seqinfo": file_identity(metadata_path)}
    return result


def validate_run_coverage(output, benchmark, split, identity, sequences):
    """Require disjoint declared shards and exact completed output membership."""
    output = Path(output)
    expected = set(sequences)
    manifests = sorted(output.glob("run_shard*.json"))
    if not manifests:
        raise ValueError("Complete evaluation requires the inference run_shard manifests")
    declared = set()
    for path in manifests:
        manifest = json.loads(path.read_text())
        if (manifest.get("benchmark"), manifest.get("split"), manifest.get("identity")) != (benchmark, split, identity):
            raise ValueError(f"Shard manifest has a different benchmark, split or run identity: {path.name}")
        names = manifest.get("sequences")
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            raise ValueError(f"Invalid sequence list in {path.name}")
        if len(names) != len(set(names)) or declared.intersection(names):
            raise ValueError("Shard manifests contain duplicate or overlapping sequences")
        declared.update(names)
    if declared != expected:
        raise ValueError("Declared run sequence set differs from the complete current input split")
    suffix = ".json" if benchmark == "bdd100k" else ".txt"
    for directory, extension in ((output / "data", suffix), (output / "status", ".json")):
        if not directory.is_dir() or {path.name for path in directory.iterdir()} != {name + extension for name in expected}:
            raise ValueError("Prediction and completion receipt sets must exactly match the declared run")
