"""Frame readiness and background failures through the real tracker consumers."""
from contextlib import nullcontext
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, UnidentifiedImageError

from liam_sam import liam_sam_base as base
from liam_sam.utils import misc


def _bounded_sleep_recorder():
    sleeps = []

    def record(delay):
        if len(sleeps) >= base.MAX_ASYNC_LOAD_TRIAL:
            raise AssertionError("Frame polling exceeded the intended retry budget")
        sleeps.append(delay)

    return sleeps, record


def _tracker():
    calls = []

    def forward(image):
        calls.append(image)
        return {"backbone_fpn": [image], "vision_pos_enc": [image]}

    tracker = SimpleNamespace(
        forward_image=forward,
        _prepare_backbone_features=lambda value: (value,),
        detector=SimpleNamespace(predict=lambda *args, **kwargs: calls.append(args)),
    )
    return tracker, calls


def _state(images, full=None):
    return {"images": images, "images_detector": {} if full is None else full,
            "device": torch.device("cpu"), "cached_features": {}}


def _consume(consumer, tracker, state, index):
    if consumer == "sam":
        return base.LiAMSAM_Base._get_image_feature(tracker, state, index, 1)
    return base.LiAMSAM_Base.run_detector(tracker, index, state)


@pytest.mark.parametrize("initial_wait", [False, True])
def test_delayed_publication_returns_exact_tensor(monkeypatch, initial_wait):
    image = torch.arange(12).reshape(3, 2, 2)
    frames = misc.AsyncFrameBuffer([None])
    sleeps, record_sleep = _bounded_sleep_recorder()

    def publish(delay):
        record_sleep(delay)
        if len(sleeps) == 3:
            frames[0] = image

    monkeypatch.setattr(misc.time, "sleep", publish)
    assert misc.wait_for_frame(frames, 0, initial_wait=initial_wait) is image
    assert sleeps == [0.01] * 3


def test_ready_frame_survives_later_failure_and_preserves_initial_wait(monkeypatch):
    image = torch.zeros(3, 2, 2)
    frames = misc.AsyncFrameBuffer([image, None])
    frames.exception = FileNotFoundError("later frame")
    sleeps, record_sleep = _bounded_sleep_recorder()
    monkeypatch.setattr(misc.time, "sleep", record_sleep)
    assert misc.wait_for_frame(frames, 0) is image
    assert sleeps == []
    assert misc.wait_for_frame(frames, 0, initial_wait=True) is image
    assert sleeps == [0.01]
    full = {0: image}
    assert misc.wait_for_frame(full, 0, error_source=frames) is image
    with pytest.raises(RuntimeError) as error:
        misc.wait_for_frame(full, 1, error_source=frames)
    assert error.value.__cause__ is frames.exception


@pytest.mark.parametrize("consumer", ["sam", "detector"])
def test_actual_consumers_have_finite_original_poll_budget(monkeypatch, consumer):
    sleeps, record_sleep = _bounded_sleep_recorder()
    monkeypatch.setattr(misc.time, "sleep", record_sleep)
    tracker, calls = _tracker()
    with pytest.raises(TimeoutError, match="2000 polling attempts"):
        _consume(consumer, tracker, _state(misc.AsyncFrameBuffer([None])), 0)
    assert len(sleeps) == base.MAX_ASYNC_LOAD_TRIAL == 2000
    assert all(delay == 0.01 for delay in sleeps)
    assert not calls


@pytest.mark.parametrize("consumer", ["sam", "detector"])
@pytest.mark.parametrize("failure", ["missing", "corrupt"])
def test_background_jpeg_failure_reaches_actual_consumers(
        monkeypatch, tmp_path, consumer, failure):
    first, second = tmp_path / "000001.jpg", tmp_path / "000002.jpg"
    Image.new("RGB", (12, 8), color=(17, 31, 53)).save(first)
    Image.new("RGB", (12, 8), color=(71, 11, 3)).save(second)
    entered, release = Event(), Event()
    threads = []
    original_load = misc._load_img_as_tensor

    def delayed_load(path, *args, **kwargs):
        if str(path) == str(second):
            entered.set()
            assert release.wait(5), "Test did not release the background reader"
        return original_load(path, *args, **kwargs)

    def capture_thread(*args, **kwargs):
        thread = Thread(*args, **kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(misc, "_load_img_as_tensor", delayed_load)
    monkeypatch.setattr(misc, "Thread", capture_thread)
    images, height, width, full = misc.load_video_frames_from_jpg_images(
        str(tmp_path), 16, True, async_loading_frames=True,
        compute_device=torch.device("cpu"), return_full_res=True)
    try:
        assert entered.wait(5)
        if failure == "missing":
            second.unlink()
        else:
            second.write_bytes(b"invalid JPEG")
    finally:
        release.set()
        for thread in threads:
            thread.join(5)
    assert all(not thread.is_alive() for thread in threads)
    assert (height, width) == (8, 12)
    assert isinstance(images, list) and isinstance(images, misc.AsyncFrameBuffer)
    assert isinstance(images.exception, FileNotFoundError if failure == "missing"
                      else UnidentifiedImageError)
    _, record_sleep = _bounded_sleep_recorder()
    monkeypatch.setattr(misc.time, "sleep", record_sleep)
    tracker, calls = _tracker()
    with pytest.raises(RuntimeError, match="video frame 1") as error:
        _consume(consumer, tracker, _state(images, full), 1)
    assert error.value.__cause__ is images.exception
    assert not calls
    assert images[0] is not None and full[0] is not None


def test_actual_sam_ready_path_keeps_tensor_values_and_one_initial_sleep(monkeypatch):
    image = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    frames = misc.AsyncFrameBuffer([image])
    tracker, calls = _tracker()
    sleeps, record_sleep = _bounded_sleep_recorder()
    monkeypatch.setattr(misc.time, "sleep", record_sleep)
    state = _state(frames)
    result = _consume("sam", tracker, state, 0)
    assert sleeps == [0.01] and frames[0] is image
    assert calls[0].data_ptr() == image.data_ptr()
    assert torch.equal(result[0], image.unsqueeze(0))
    _consume("sam", tracker, state, 0)
    assert len(calls) == 1 and sleeps == [0.01]


def test_actual_detector_ready_path_keeps_identity_without_sleep(monkeypatch):
    image = torch.zeros(3, 2, 2)
    frames = misc.AsyncFrameBuffer([image])
    frames.exception = FileNotFoundError("later frame")
    calls = []
    sleeps, record_sleep = _bounded_sleep_recorder()
    detections = SimpleNamespace(confidence=np.empty(0), xyxy=np.empty((0, 4)),
                                 class_id=np.empty(0, dtype=int))

    def predict(value, threshold):
        calls.append((value, threshold))
        return detections

    tracker = SimpleNamespace(detector=SimpleNamespace(predict=predict),
        detector_conf_thd=0.3, tracked_classes=None, iou_thd_det_nms=None,
        multi_det_filter_tol=None)
    monkeypatch.setattr(misc.time, "sleep", record_sleep)
    monkeypatch.setattr(base.torch, "autocast", lambda *args, **kwargs: nullcontext())
    state = _state(frames, {0: image})
    base.LiAMSAM_Base.run_detector(tracker, 0, state, clear_im_from_cache=False)
    assert calls[0][0] is image and calls[0][1] == 0.3 and sleeps == []


def test_buffer_supports_actual_cache_cleanup_and_list_operations():
    values = [object() for _ in range(6)]
    frames = misc.AsyncFrameBuffer(values)
    cause = OSError("background failure")
    frames.exception = cause
    tracker = SimpleNamespace(clear_old_state=True, memory_temporal_stride_for_eval=1,
        num_maskmem=2, keep_lowres_pred=True, store_lowres_pred_as_bool=False)
    state = _state(frames)
    state.update(num_frames=6, output_dict_per_obj={}, obj_ids_2_clear_cmem=[])
    base.LiAMSAM_Base._clear_old_state(tracker, 3, state)
    assert frames[0] is None and frames[1] is values[1]
    extra = object()
    frames.append(extra)
    assert frames.pop() is extra and list(frames)[2] is values[2]
    assert frames.exception is cause


def test_async_success_preserves_jpeg_arithmetic_and_frame_order(tmp_path):
    paths = [tmp_path / f"{index:06d}.jpg" for index in (1, 2)]
    for index, path in enumerate(paths):
        Image.new("RGB", (12, 8), color=(17 + index * 63, 31, 53)).save(path)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    loader = misc.AsyncVideoFrameLoader([str(p) for p in paths], 16, True,
        mean, std, torch.device("cpu"), return_full_res=True,
        mem_cache_extra_safe_guard_percent=None)
    loader.thread.join(5)
    assert not loader.thread.is_alive() and loader.images.exception is None
    for index, path in enumerate(paths):
        expected, _, _, full = misc._load_img_as_tensor(str(path), 16, True)
        expected -= mean
        expected /= std
        assert torch.equal(loader.images[index], expected)
        assert torch.equal(loader.images_full_res[index], full)


def test_synchronous_jpeg_failure_propagates_directly(tmp_path):
    Image.new("RGB", (12, 8)).save(tmp_path / "000001.jpg")
    (tmp_path / "000002.jpg").write_bytes(b"invalid JPEG")
    with pytest.raises(UnidentifiedImageError):
        misc.load_video_frames_from_jpg_images(str(tmp_path), 16, True,
            compute_device=torch.device("cpu"), return_full_res=True)


def test_non_full_resolution_loader_retains_exception_access(tmp_path):
    first, second = tmp_path / "000001.jpg", tmp_path / "000002.jpg"
    Image.new("RGB", (12, 8)).save(first)
    second.write_bytes(b"invalid JPEG")
    loader, _, _ = misc.load_video_frames_from_jpg_images(str(tmp_path), 16, True,
        async_loading_frames=True, compute_device=torch.device("cpu"))
    loader.thread.join(5)
    assert not loader.thread.is_alive()
    with pytest.raises(RuntimeError) as error:
        loader[1]
    assert error.value.__cause__ is loader.exception is loader.images.exception
