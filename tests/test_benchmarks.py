"""Export and selection regressions for the public benchmark entry points."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from liam_sam.benchmarks.common import (export_mot, export_bdd, model_config,
                                       normalized_seqmap, parser_for, select_sequences)


def state():
    return {"frame_names": {0: "/frames/000001.jpg", 1: "/frames/000002.jpg"},
            "detections": {"matched": {"bboxes": {0: {4: [1.23456, 2, 11.7, 22], 7: [0, 0, 2, 2]}, 1: {}},
                                        "scores": {0: {4: 0.91234567, 7: 0.1}},
                                        "categories": {0: {4: 0, 7: -1}}}}}


def test_mot_nto_precision_and_propagation_filter(tmp_path):
    path = tmp_path / "data" / "seq.txt"
    export_mot(state(), path)
    assert path.read_text() == "1,4,1.235,2.000,10.465,20.000,0.912346,-1,-1,-1"
    export_mot(state(), path, detection_supported=False)
    assert len(path.read_text().splitlines()) == 2


def test_bdd_categories_and_empty_frames(tmp_path):
    path = tmp_path / "seq.json"
    export_bdd(state(), path, "seq")
    frames = json.loads(path.read_text())
    assert len(frames) == 2
    assert frames[0]["labels"][0]["category"] == "car"
    assert frames[0]["labels"][0]["id"] == "0"
    assert frames[0]["index"] == 0
    assert frames[0]["frameIndex"] == 0
    assert frames[0]["name"] == "000001.jpg"
    assert frames[1]["labels"] == []


def test_bdd_rejects_unknown_checkpoint_class(tmp_path):
    data = state()
    data["detections"]["matched"]["categories"][0][4] = 8
    with pytest.raises(ValueError, match="class ID"):
        export_bdd(data, tmp_path / "out.json", "seq")


@pytest.mark.parametrize("header", ["", "name\n"])
def test_seqmap_preserves_first_sequence(tmp_path, header):
    source, dest = tmp_path / "input.txt", tmp_path / "output.txt"
    source.write_text(header + "seq1\nseq2\n")
    assert normalized_seqmap(source, dest, ["seq1", "seq2"]) == ["seq1", "seq2"]
    assert dest.read_text() == "name\nseq1\nseq2\n"


@pytest.mark.parametrize("contents", ["seq1\nseq1\n", "seq1\n"])
def test_seqmap_rejects_duplicate_or_partial_coverage(tmp_path, contents):
    source = tmp_path / "input.txt"
    source.write_text(contents)
    with pytest.raises(ValueError):
        normalized_seqmap(source, tmp_path / "out.txt", ["seq1", "seq2"])


def arguments(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()
    images = tmp_path / "images"
    for seq in ("seq1", "seq2", "seq3"):
        (images / seq / "img1").mkdir(parents=True)
    return parser_for("dancetrack").parse_args(["--input", str(images), "--output", str(tmp_path / "output"),
                                               "--sam2-checkpoint", str(checkpoint), "--detector-checkpoint", str(checkpoint)])


def test_shards_partition_complete_split(tmp_path):
    args = arguments(tmp_path)
    args.num_shards = 2
    first = select_sequences(args, "dancetrack")
    args.shard_index = 1
    second = select_sequences(args, "dancetrack")
    assert not set(first) & set(second)
    assert sorted(first + second) == ["seq1", "seq2", "seq3"]


def test_short_qualification_cannot_evaluate(tmp_path):
    args = arguments(tmp_path)
    args.max_frames = 5
    with pytest.raises(ValueError, match="skip-eval"):
        select_sequences(args, "dancetrack")


def test_independent_resolutions_and_overrides(tmp_path):
    args = arguments(tmp_path)
    args.detector_resolution, args.sam_resolution = 560, 512
    args.override = ["conf_thd_new_tracker=0.7", "use_depth=false"]
    conf = model_config(args)
    assert conf["detector_resolution"] == 560
    assert conf["sam_resolution"] == 512
    assert conf["conf_thd_new_tracker"] == 0.7
    assert conf["use_depth"] is False
    args.override = ["detector_resolution=640"]
    with pytest.raises(ValueError, match="dedicated"):
        model_config(args)


def test_bdd_schema_adapter_preserves_boxes_ids_ignore_regions():
    from liam_sam.benchmarks.bdd100k.normalize_annotations import normalize_frames
    frames = [{"frameIndex": 1, "labels": [{"id": "7", "category": "car", "attributes": {"crowd": True},
                                            "box2d": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}}]}]
    result = normalize_frames(frames)
    assert result[0]["index"] == 0
    assert result[0]["labels"][0]["attributes"]["Crowd"] is True
    assert result[0]["labels"][0]["box2d"] == frames[0]["labels"][0]["box2d"]
    assert result[0]["labels"][0]["id"] == "7"
    assert "index" not in frames[0]
    assert "Crowd" not in frames[0]["labels"][0]["attributes"]


def test_bdd_schema_adapter_rejects_frame_gaps():
    from liam_sam.benchmarks.bdd100k.normalize_annotations import normalize_frames
    with pytest.raises(ValueError, match="contiguous"):
        normalize_frames([{"frameIndex": 0, "labels": []}, {"frameIndex": 2, "labels": []}])


def test_official_trackeval_includes_first_sequence(tmp_path):
    trackeval = pytest.importorskip("trackeval")
    from liam_sam.benchmarks.common import evaluate
    args = arguments(tmp_path)
    # Use the same three-sequence image split and a headerless official map.
    for sequence in ("seq1", "seq2", "seq3"):
        seq = args.input / sequence
        (seq / "img1" / "000001.jpg").touch()
        (seq / "gt").mkdir()
        (seq / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
        (seq / "seqinfo.ini").write_text("[Sequence]\nseqLength=1\n")
    (args.output / "data").mkdir(parents=True)
    for sequence in ("seq1", "seq2", "seq3"):
        (args.output / "data" / (sequence + ".txt")).write_text("1,1,0,0,10,10,1,-1,-1,-1\n")
    args.seqmap = tmp_path / "sequences.txt"
    args.seqmap.write_text("seq1\nseq2\nseq3\n")
    from liam_sam.benchmarks.common import run_identity, identity_sha256, image_identity, file_sha256
    identity = run_identity(args, "dancetrack")
    (args.output / "run_shard0.json").write_text(json.dumps({"identity": identity,
        "sequences": ["seq1", "seq2", "seq3"], "benchmark": "dancetrack", "split": args.split}))
    (args.output / "status").mkdir()
    for sequence in ("seq1", "seq2", "seq3"):
        output = args.output / "data" / (sequence + ".txt")
        (args.output / "status" / (sequence + ".json")).write_text(json.dumps({
            "run_sha256": identity_sha256(identity), "images": image_identity(args, "dancetrack", sequence),
            "output_sha256": file_sha256(output), "max_frames": None, "processed_frames": 1}))
    evaluate(args, "dancetrack")
    header, values = (args.output / "pedestrian_summary.txt").read_text().splitlines()
    metrics = dict(zip(header.split(), values.split()))
    assert float(metrics["HOTA"]) == 100
    assert int(metrics["GT_Dets"]) == 3


def test_completion_receipt_rejects_smoke_and_changed_weights(tmp_path):
    from liam_sam.benchmarks.common import (run_identity, identity_sha256, image_identity,
                                           file_sha256, validate_receipt)
    args = arguments(tmp_path)
    sequence = "seq1"
    (args.input / sequence / "img1" / "000001.jpg").touch()
    (args.input / sequence / "seqinfo.ini").write_text("[Sequence]\nseqLength=1\n")
    (args.output / "data").mkdir(parents=True)
    (args.output / "status").mkdir()
    output = args.output / "data" / "seq1.txt"
    output.write_text("1,1,0,0,10,10,1,-1,-1,-1")
    identity = run_identity(args, "dancetrack")
    receipt = args.output / "status" / "seq1.json"
    saved = {"run_sha256": identity_sha256(identity), "images": image_identity(args, "dancetrack", sequence),
             "output_sha256": file_sha256(output), "max_frames": 1, "processed_frames": 1}
    receipt.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Incomplete"):
        validate_receipt(args, "dancetrack", sequence, identity)
    saved["max_frames"] = None
    receipt.write_text(json.dumps(saved))
    validate_receipt(args, "dancetrack", sequence, identity)
    Path(args.detector_checkpoint).write_bytes(b"different checkpoint at same path")
    changed = run_identity(args, "dancetrack")
    with pytest.raises(ValueError, match="identity changed"):
        validate_receipt(args, "dancetrack", sequence, changed)
    output.write_text("changed predictions")
    with pytest.raises(ValueError, match="content changed"):
        validate_receipt(args, "dancetrack", sequence, identity)


def test_image_receipt_rejects_truncated_split(tmp_path):
    from liam_sam.benchmarks.common import image_identity
    args = arguments(tmp_path)
    seq = args.input / "seq1"
    (seq / "img1" / "000001.jpg").touch()
    (seq / "seqinfo.ini").write_text("[Sequence]\nseqLength=2\n")
    with pytest.raises(ValueError, match="seqinfo"):
        image_identity(args, "dancetrack", "seq1")


@pytest.mark.parametrize("prefix", ["", "b1c66a42-6f7d68ca-"])
def test_shared_frame_order_is_numeric_for_bdd_and_dancetrack(tmp_path, prefix):
    from liam_sam.frames import frame_number, ordered_frame_paths
    for number in (10, 2, 1):
        (tmp_path / f"{prefix}{number:07d}.jpg").touch()
    paths = ordered_frame_paths(tmp_path)
    assert [frame_number(path) for path in paths] == [1, 2, 10]
    assert [path.name for path in paths] == [f"{prefix}{number:07d}.jpg" for number in (1, 2, 10)]


@pytest.mark.parametrize("names", [("1.jpg", "0001.jpg"), ("video1-0001.jpg", "video2-0002.jpg"),
                                    ("0001.jpg", "video-0002.jpg"), ("image.jpg",)])
def test_shared_frame_order_rejects_ambiguous_names(tmp_path, names):
    from liam_sam.frames import ordered_frame_paths
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(ValueError):
        ordered_frame_paths(tmp_path)


@pytest.mark.parametrize("prefix", ["", "b1c66a42-6f7d68ca-"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_jpeg_loader_orders_real_bdd_style_names(tmp_path, prefix, asynchronous):
    import numpy as np
    import torch
    from PIL import Image
    from liam_sam.utils.misc import load_video_frames_from_jpg_images
    for number, value in ((10, 200), (2, 100), (1, 20)):
        Image.fromarray(np.full((4, 6, 3), value, dtype=np.uint8)).save(tmp_path / f"{prefix}{number:07d}.jpg")
    images, height, width = load_video_frames_from_jpg_images(str(tmp_path), 4, True,
                        img_mean=(0, 0, 0), img_std=(1, 1, 1), async_loading_frames=asynchronous,
                        compute_device=torch.device("cpu"))
    assert (height, width) == (4, 6)
    if asynchronous:
        images.thread.join(timeout=5)
        assert not images.thread.is_alive()
    means = [float(images[i].mean()) for i in range(3)]
    assert means == pytest.approx([20 / 255, 100 / 255, 200 / 255], abs=0.01)


def test_bdd_export_matches_real_annotation_frame_metadata(tmp_path):
    # Bounded original annotation evidence: first frame is suffix1/index0,
    # last frame is suffix202/index201 in this 202-frame sequence.
    sequence = "b1c66a42-6f7d68ca"
    data = state()
    data["frame_names"] = {0: f"/images/{sequence}-0000001.jpg", 201: f"/images/{sequence}-0000202.jpg"}
    path = tmp_path / "bdd.json"
    export_bdd(data, path, sequence)
    frames = json.loads(path.read_text())
    assert [{key: frame[key] for key in ("name", "videoName", "frameIndex", "index")} for frame in frames] == [
        {"name": f"{sequence}-0000001.jpg", "videoName": sequence, "frameIndex": 0, "index": 0},
        {"name": f"{sequence}-0000202.jpg", "videoName": sequence, "frameIndex": 201, "index": 201}]


def test_bdd_image_receipt_accepts_prefixed_consecutive_names(tmp_path):
    from liam_sam.benchmarks.common import image_identity
    args = arguments(tmp_path)
    for number in (2, 1):
        (args.input / "seq1" / f"seq1-{number:07d}.jpg").touch()
    identity = image_identity(args, "bdd100k", "seq1")
    assert identity["frames"] == 2


@pytest.mark.parametrize("video_file", [False, True])
def test_inference_frame_names_match_loader_and_mot_export(tmp_path, monkeypatch, video_file):
    import liam_sam.inference as inference
    class Predictor:
        runtime_metadata = {}
        def init_state(self, **kwargs):
            return {"num_frames": 2}
        def propagate_mot_offline(self, result, **kwargs):
            result["processed_frame_count"] = 2
    monkeypatch.setattr(inference, "init_liam_sam", lambda *args: Predictor())
    if video_file:
        path = tmp_path / "video.mp4"
        path.touch()
    else:
        path = tmp_path / "images"
        path.mkdir()
        for number in (2, 1):
            (path / f"video-prefix-{number:07d}.jpg").touch()
    result = inference.track_video({}, path)
    assert list(result["frame_names"]) == [0, 1]
    if video_file:
        assert result["frame_names"] == {0: "000001", 1: "000002"}
        result["detections"] = state()["detections"]
        export_mot(result, tmp_path / "mot.txt")
        assert (tmp_path / "mot.txt").read_text().startswith("1,")
    else:
        assert [Path(name).name for name in result["frame_names"].values()] == ["video-prefix-0000001.jpg", "video-prefix-0000002.jpg"]
