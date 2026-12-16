"""Translate BDD annotation field names for unmodified TrackEval."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path


def normalize_frames(frames):
    """Preserve annotations while supplying index and Crowd fields."""
    if not isinstance(frames, list) or not frames:
        raise ValueError("Expected a nonempty list of BDD frames")
    normalized = deepcopy(frames)
    indices = []
    for frame in normalized:
        index = frame.get("frameIndex", frame.get("index"))
        if not isinstance(index, int):
            raise ValueError("Each frame needs an integer frameIndex or index")
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate frame indices")
    if sorted(indices) != list(range(min(indices), min(indices) + len(indices))):
        raise ValueError("Frame indices must be contiguous")
    normalized.sort(key=lambda frame: frame.get("frameIndex", frame.get("index")))
    for index, frame in enumerate(normalized):
        frame["index"] = index
        if "labels" not in frame or not isinstance(frame["labels"], list):
            raise ValueError("Each frame needs a labels list")
        for label in frame["labels"]:
            attributes = label.get("attributes")
            if attributes is not None:
                if "crowd" in attributes and "Crowd" in attributes and attributes["crowd"] != attributes["Crowd"]:
                    raise ValueError("Conflicting Crowd and crowd annotations")
                attributes["Crowd"] = attributes.get("Crowd", attributes.get("crowd", False))
    return normalized


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error("Use a new output directory; original annotations must remain unchanged")
    paths = sorted(args.input.glob("*.json"))
    if not paths:
        parser.error("No sequence JSON files found")
    args.output.mkdir(parents=True)
    for path in paths:
        frames = normalize_frames(json.loads(path.read_text()))
        (args.output / path.name).write_text(json.dumps(frames), encoding="utf-8")
    print(f"Normalized {len(paths)} sequences into {args.output}")


if __name__ == "__main__":
    main()
