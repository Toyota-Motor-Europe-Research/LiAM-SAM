"""Complete inference must be evaluated against matching complete annotations."""
import json
from pathlib import Path

import pytest

from liam_sam.benchmarks import common
from liam_sam.benchmarks.validation import ground_truth_identity


def annotations(sequence, count=2, offset=0):
    return [{"name": f"{sequence}-{index+1:07d}.jpg", "videoName": sequence,
             "index": index, "frameIndex": index + offset,
             "labels": [{"id": "1", "category": "car", "attributes": {"Crowd": False},
                         "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}]}
            for index in range(count)]


def complete_run(tmp_path, benchmark):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"fixture")
    images, output, gt = tmp_path / "images", tmp_path / "output", tmp_path / "gt"
    gt.mkdir()
    args = common.parser_for(benchmark).parse_args([
        "--input", str(images), "--output", str(output), "--sam2-checkpoint", str(checkpoint),
        "--detector-checkpoint", str(checkpoint), "--config", "human/liam.yaml", "--device", "cpu",
        "--gt", str(gt), "--eval-only"])
    (output / "data").mkdir(parents=True)
    (output / "status").mkdir()
    for name in ("seqA", "seqB"):
        directory = images / name / ("" if benchmark == "bdd100k" else "img1")
        directory.mkdir(parents=True)
        for index in range(2):
            (directory / f"{index+1:07d}.jpg").touch()
        if benchmark != "bdd100k":
            (images / name / "seqinfo.ini").write_text("[Sequence]\nseqLength=2\n")
            (gt / name / "gt").mkdir(parents=True)
            (gt / name / "seqinfo.ini").write_text("[Sequence]\nseqLength=2\n")
    identity = common.run_identity(args, benchmark)
    (output / "run_shard0.json").write_text(json.dumps({"identity": identity, "sequences": ["seqA", "seqB"],
        "benchmark": benchmark, "split": args.split}))
    for name in ("seqA", "seqB"):
        suffix = ".json" if benchmark == "bdd100k" else ".txt"
        target = output / "data" / (name + suffix)
        if benchmark == "bdd100k":
            target.write_text(json.dumps(annotations(name)))
            (gt / (name + suffix)).write_text(target.read_text())
        else:
            target.write_text("1,1,0,0,10,10,1,-1,-1,-1\n2,1,0,0,10,10,1,-1,-1,-1\n")
            (gt / name / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n2,1,0,0,10,10,1,1,1\n")
        (output / "status" / (name + ".json")).write_text(json.dumps({
            "sequence": name, "run_sha256": common.identity_sha256(identity),
            "output_sha256": common.file_sha256(target), "images": common.image_identity(args, benchmark, name),
            "processed_frames": 2, "max_frames": None}))
    args.seqmap = tmp_path / "sequences.txt"
    args.seqmap.write_text("seqA\nseqB\n")
    return args


def test_bdd_actual_trackeval_rejects_partial_gt_then_counts_both_videos(tmp_path):
    pytest.importorskip("trackeval")
    args = complete_run(tmp_path, "bdd100k")
    second = args.gt / "seqB.json"
    content = second.read_text()
    second.unlink()
    with pytest.raises(ValueError, match="sequence set exactly"):
        common.evaluate(args, "bdd100k")
    assert not (args.output / "cls_comb_det_av_summary.txt").exists()
    second.write_text(content)
    common.evaluate(args, "bdd100k")
    header, values = (args.output / "cls_comb_det_av_summary.txt").read_text().splitlines()
    metrics = dict(zip(header.split(), values.split()))
    assert float(metrics["HOTA"]) == 100
    assert int(metrics["GT_Dets"]) == 4
    protocol = json.loads((args.output / "evaluation_protocol.json").read_text())
    assert set(protocol["ground_truth"]) == {"seqA", "seqB"}


@pytest.mark.parametrize("change", ["extra_video", "short", "index_gap", "frame_index", "name_offset", "name_video", "video_name"])
def test_bdd_gt_metadata_matches_completed_image_scope(tmp_path, change):
    root = tmp_path / "gt"
    root.mkdir()
    frames = annotations("seq")
    if change == "extra_video":
        (root / "other.json").write_text("[]")
    elif change == "short":
        frames.pop()
    elif change == "index_gap":
        frames[1]["index"] = 2
    elif change == "frame_index":
        frames[1]["frameIndex"] = 2
    elif change == "name_offset":
        frames[0]["name"] = "seq-0000002.jpg"
    elif change == "name_video":
        frames[0]["name"] = "other-0000001.jpg"
    else:
        frames[0]["videoName"] = "other"
    (root / "seq.json").write_text(json.dumps(frames))
    with pytest.raises(ValueError):
        ground_truth_identity(root, "bdd100k", {"seq": 2})


@pytest.mark.parametrize("offset", [0, 1])
def test_bdd_normalized_gt_retains_zero_or_one_based_raw_frameindex(tmp_path, offset):
    frames = list(reversed(annotations("seq", offset=offset)))
    (tmp_path / "seq.json").write_text(json.dumps(frames))
    identity = ground_truth_identity(tmp_path, "bdd100k", {"seq": 2})
    assert identity["seq"]["frames"] == 2
    assert json.loads((tmp_path / "seq.json").read_text()) == frames


@pytest.mark.parametrize("benchmark", ["dancetrack", "sportsmot"])
def test_mot_siblings_require_complete_map_and_matching_gt_length(tmp_path, benchmark):
    pytest.importorskip("trackeval")
    args = complete_run(tmp_path, benchmark)
    args.seqmap.write_text("seqA\n")
    with pytest.raises(ValueError, match="every sequence"):
        common.evaluate(args, benchmark)
    args.seqmap.write_text("seqA\nseqB\n")
    (args.gt / "seqB" / "seqinfo.ini").write_text("[Sequence]\nseqLength=1\n")
    with pytest.raises(ValueError, match="seqLength"):
        common.evaluate(args, benchmark)
    (args.gt / "seqB" / "seqinfo.ini").write_text("[Sequence]\nseqLength=2\n")
    common.evaluate(args, benchmark)
    header, values = (args.output / "pedestrian_summary.txt").read_text().splitlines()
    assert int(dict(zip(header.split(), values.split()))["GT_Dets"]) == 4


def test_bdd_input_and_gt_shrink_cannot_relabel_declared_complete_run(tmp_path):
    pytest.importorskip("trackeval")
    args = complete_run(tmp_path, "bdd100k")
    for image in (args.input / "seqB").iterdir():
        image.unlink()
    (args.input / "seqB").rmdir()
    (args.gt / "seqB.json").unlink()
    with pytest.raises(ValueError, match="Declared run sequence set"):
        common.evaluate(args, "bdd100k")
    assert not (args.output / "cls_comb_det_av_summary.txt").exists()


@pytest.mark.parametrize("change", ["missing_manifest", "wrong_identity", "wrong_split", "wrong_benchmark",
                                   "overlap", "duplicate", "extra_prediction", "extra_receipt", "missing_receipt"])
def test_complete_evaluation_requires_matching_disjoint_manifests_and_outputs(tmp_path, change):
    pytest.importorskip("trackeval")
    args = complete_run(tmp_path, "bdd100k")
    path = args.output / "run_shard0.json"
    manifest = json.loads(path.read_text())
    if change == "missing_manifest":
        path.unlink()
    elif change == "overlap":
        (args.output / "run_shard1.json").write_text(path.read_text())
    elif change == "extra_prediction":
        (args.output / "data" / "extra.json").write_text("[]")
    elif change == "extra_receipt":
        (args.output / "status" / "extra.json").write_text("{}")
    elif change == "missing_receipt":
        (args.output / "status" / "seqB.json").unlink()
    else:
        if change == "wrong_identity":
            manifest["identity"]["config"]["device"] = "other"
        elif change == "wrong_split":
            manifest["split"] = "train"
        elif change == "wrong_benchmark":
            manifest["benchmark"] = "sportsmot"
        else:
            manifest["sequences"].append("seqA")
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        common.evaluate(args, "bdd100k")


def test_disjoint_shards_combine_to_complete_evaluation(tmp_path):
    pytest.importorskip("trackeval")
    args = complete_run(tmp_path, "bdd100k")
    manifest = json.loads((args.output / "run_shard0.json").read_text())
    for index, name in enumerate(("seqA", "seqB")):
        (args.output / f"run_shard{index}.json").write_text(json.dumps({**manifest, "sequences": [name]}))
    common.evaluate(args, "bdd100k")
    assert (args.output / "cls_comb_det_av_summary.txt").is_file()
