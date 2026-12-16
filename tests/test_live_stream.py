"""CPU regressions for streaming state, frame normalization, and visualization."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from liam_sam.utils.misc import _load_img_as_tensor, load_stream_frame
from liam_sam.live.overlay import install_step2_capture_hook, restore_step2_capture_hook
from liam_sam.live.viewer import VideoSource, make_writer


def test_stream_loader_normalizes_rgb_and_keeps_detector_range():
    rgb = np.full((8, 12, 3), 255, dtype=np.uint8)
    image, height, width, full = load_stream_frame(rgb, 16, True, compute_device=torch.device("cpu"), return_full_res=True)
    assert (height, width) == (8, 12)
    assert image.shape == (3, 16, 16)
    assert full.shape == (3, 8, 12)
    assert full.dtype == torch.float32
    assert torch.allclose(full, torch.ones_like(full))
    expected = (torch.ones(3) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    torch.testing.assert_close(image[:, 0, 0], expected)


@pytest.mark.parametrize("frame", [np.zeros((2,2),np.uint8), np.zeros((0,2,3),np.uint8),
                                  np.full((2,2,3),np.nan,np.float32), np.zeros((2,2,3),np.int16)])
def test_stream_loader_rejects_bad_frames(frame):
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        load_stream_frame(frame, 16, True, compute_device=torch.device("cpu"))


def test_capture_hook_keeps_one_snapshot_and_restores():
    class Predictor:
        def _match_det2track(self, frame_idx, state, keep_det_boxes=False):
            return frame_idx
    tracker = Predictor()
    state = {"detections": {"matched": {"bboxes_from_det":{}, "bboxes":{}}, "unresolved":{"bboxes":{}}}}
    original = install_step2_capture_hook(tracker)
    for index in range(10):
        assert tracker._match_det2track(index, state) == index
        assert list(state["_step2_snapshots"]) == [index]
    restore_step2_capture_hook(tracker, original)
    assert tracker._match_det2track == original


def test_video_file_capture_preserves_frame_order():
    class Capture:
        def __init__(self): self.index = 0
        def read(self):
            self.index += 1
            return self.index <= 3, np.full((2, 2, 3), self.index, np.uint8)
        def release(self): pass
    source = VideoSource(Capture())
    frames = [source.read() for _ in range(3)]
    assert [int(frame[1][0,0,0]) for frame in frames] == [1,2,3]
    assert [frame[2] for frame in frames] == [0,1,2]
    source.release()


def test_bad_writer_reports_failure(monkeypatch, tmp_path):
    class Writer:
        def isOpened(self): return False
        def release(self): pass
    monkeypatch.setattr("liam_sam.live.viewer.cv2.VideoWriter", lambda *a: Writer())
    with pytest.raises(RuntimeError, match="Could not open output"):
        make_writer(tmp_path / "output.mp4", (4,4,3), 5)


def _fake_tracker():
    from types import MethodType
    from liam_sam.liam_sam_base import LiAMSAM_Base
    tracker = SimpleNamespace(
        device=torch.device("cpu"), image_size=16, clear_old_state=True,
        occlusion_manager=None, memory_temporal_stride_for_eval=1, num_maskmem=2,
        keep_lowres_pred=True, store_lowres_pred_as_bool=False,
        _get_image_feature=lambda *a, **kw: None,
    )
    for name in ("_init_inference_state_from_frames", "init_stream_state", "append_stream_frame", "process_stream_frame"):
        setattr(tracker, name, MethodType(getattr(LiAMSAM_Base, name), tracker))
    return tracker


def test_stream_append_rejects_resolution_change_and_preserves_rgb():
    tracker = _fake_tracker()
    state = tracker.init_stream_state(np.zeros((8,12,3),np.uint8), offload_video_to_cpu=True)
    assert state["stream_mode"] is True
    assert state["num_frames"] == 1
    assert tracker.append_stream_frame(state, np.full((8,12,3),255,np.uint8)) == 1
    assert state["num_frames"] == 2
    assert len(state["images"]) == 2
    with pytest.raises(ValueError, match="same resolution"):
        tracker.append_stream_frame(state, np.zeros((12,8,3),np.uint8))
    assert state["num_frames"] == 2
    with pytest.raises(IndexError):
        tracker.process_stream_frame(state, frame_idx=2)


def test_file_and_stream_share_state_without_finalizing_live_memory(monkeypatch):
    from liam_sam.liam_sam_base import LiAMSAM_Base
    tracker = _fake_tracker()
    rgb = np.zeros((8,12,3),np.uint8)
    image, h, w, full = load_stream_frame(rgb, 16, True, return_full_res=True)
    monkeypatch.setattr("liam_sam.liam_sam_base.load_video_frames", lambda **kw: ([image],h,w,{0:full}))
    file_state = LiAMSAM_Base.init_state(tracker,"frames",offload_video_to_cpu=True)
    stream_state = tracker.init_stream_state(rgb,offload_video_to_cpu=True)
    assert file_state.keys() == stream_state.keys()
    for key in file_state:
        if key not in {"stream_mode","images","images_detector"}:
            assert file_state[key] == stream_state[key]
    torch.testing.assert_close(file_state["images"][0],stream_state["images"][0])
    LiAMSAM_Base._clear_old_state(tracker,0,stream_state)
    assert stream_state["images"][0] is not None
    LiAMSAM_Base._clear_old_state(tracker,0,file_state)
    assert "images" not in file_state


def test_processing_stream_frame_uses_one_exact_index():
    tracker = _fake_tracker()
    state = tracker.init_stream_state(np.zeros((8,12,3),np.uint8),offload_video_to_cpu=True)
    calls = []
    tracker.propagate_mot_offline = lambda state, **kwargs: calls.append(kwargs)
    assert tracker.process_stream_frame(state,0) == 0
    assert calls == [{"start_frame_idx":0,"max_frame_num_to_track":0,"verbose":0}]


def test_headless_video_loop_preserves_frames_and_source_timing(monkeypatch, tmp_path):
    import cv2
    from liam_sam.live.cli import parse_args, build_tracker_conf
    from liam_sam.live.viewer import run
    source = tmp_path / "input.mp4"
    output = tmp_path / "output.mp4"
    writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"mp4v"),25,(64,48))
    assert writer.isOpened()
    for value in (0,100,200):
        writer.write(np.full((48,64,3),value,np.uint8))
    writer.release()
    class Predictor:
        def __init__(self): self.frames=[]; self.dt=None
        def _match_det2track(self, *args, **kwargs): pass
        def init_stream_state(self, frame, **kwargs):
            self.frames.append(frame)
            self.dt=kwargs["frame_dt"]
            return {}
        def process_stream_frame(self,state,frame_idx,verbose): return frame_idx
        def track_stream_frame(self,state,frame,verbose):
            self.frames.append(frame)
            return len(self.frames)-1
    tracker = Predictor()
    monkeypatch.setattr("liam_sam.inference.init_liam_sam",lambda *a,**kw:tracker)
    args=parse_args(["--input",str(source),"--save-output",str(output),"--no-display","--target-fps","1000"])
    assert run(args,build_tracker_conf(args)) == 0
    assert len(tracker.frames) == 3
    assert tracker.dt == pytest.approx(1/25)
    reader=cv2.VideoCapture(str(output))
    assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == 3
    assert reader.get(cv2.CAP_PROP_FPS) == 25
    reader.release()
