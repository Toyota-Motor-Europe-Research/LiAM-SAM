"""Exercise real offline decoding and the detector/stream RGB contract on CPU."""
import builtins

import cv2
import decord
import numpy as np
import pytest
import torch

from liam_sam.utils import misc


def test_video_detector_storage_and_rgb_match_stream(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU loader test attempted CUDA access")
    for name in ("is_available", "get_device_properties", "Stream", "device_count", "set_device", "init", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    original_import = builtins.__import__
    def checked_import(name, *args, **kwargs):
        if name.split(".")[0] in {"unik3d", "rfdetr"}:
            raise AssertionError("Loader test attempted model import")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", checked_import)
    video = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5., (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV build has no MP4 encoder")
    for index in range(4):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, index % 3] = 100 + index * 30
        writer.write(frame)
    writer.release()
    decoder = decord.VideoReader
    def one_thread(*args, **kwargs):
        return decoder(*args, **kwargs, num_threads=1, ctx=decord.cpu(0))
    monkeypatch.setattr(decord, "VideoReader", one_thread)
    sam, height, width, frames = misc.load_video_frames_from_video_file(
        str(video), 32, True, compute_device=torch.device("cpu"), return_full_res=True)
    assert (height, width) == (48, 64)
    assert sam.shape == (4, 3, 32, 32) and torch.isfinite(sam).all()
    assert isinstance(frames, dict) and list(frames) == list(range(4))
    native = decoder(str(video), num_threads=1, ctx=decord.cpu(0))
    for index, rgb in frames.items():
        assert rgb.shape == (3, 48, 64) and rgb.dtype == torch.float32
        assert 0 <= rgb.min() <= rgb.max() <= 1
        raw = native[index].numpy()
        _, _, _, stream = misc.load_stream_frame(raw, 32, True,
            compute_device=torch.device("cpu"), return_full_res=True)
        assert torch.equal(rgb, stream)
        assert frames.get(index) is rgb
    frames.pop(0)
    assert frames.get(0) is None
