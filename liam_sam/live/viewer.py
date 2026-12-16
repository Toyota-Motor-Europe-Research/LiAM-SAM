"""Live capture and visualization using the tracker's stream interface."""
from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time

import cv2

from .overlay import draw_step2_overlay, install_step2_capture_hook, restore_step2_capture_hook


class VideoSource:
    """Keep only the newest camera frame; file inputs retain every frame."""

    def __init__(self, capture, threaded=False, read_timeout=5.0):
        self.capture = capture
        self.threaded = threaded
        self.read_timeout = read_timeout
        self._condition = threading.Condition()
        self._stop = False
        self._failed = False
        self._frame = None
        self._token = -1
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._read_loop, name="liam_sam-camera", daemon=True)
            self._thread.start()

    def _read_loop(self):
        while not self._stop:
            ok, frame = self.capture.read()
            with self._condition:
                if not ok or frame is None:
                    self._failed = True
                    self._condition.notify_all()
                    return
                self._frame = frame
                self._token += 1
                self._condition.notify_all()

    def read(self, after_token=None):
        if not self.threaded:
            ok, frame = self.capture.read()
            self._token += 1
            return ok, frame, self._token
        deadline = time.monotonic() + self.read_timeout
        with self._condition:
            while not self._stop:
                if self._frame is not None and (after_token is None or self._token > after_token):
                    return True, self._frame.copy(), self._token
                if self._failed:
                    return False, None, self._token
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"No new camera frame arrived within {self.read_timeout:g} seconds")
                self._condition.wait(remaining)
        return False, None, self._token

    def release(self):
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        self.capture.release()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def open_capture(args):
    if args.input:
        capture = cv2.VideoCapture(args.input)
    else:
        capture = cv2.VideoCapture(args.camera_index)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.camera_fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source {args.input or args.camera_index!r}")
    return VideoSource(capture, threaded=not bool(args.input), read_timeout=args.camera_read_timeout)


def make_writer(path, shape, fps):
    if path is None:
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    height, width = shape[:2]
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open output video {target}")
    return writer


def run(args, tracker_conf):
    """Process all file frames or sample the latest camera frame at target_fps."""
    from liam_sam.inference import init_liam_sam

    if not args.no_display and os.name == "posix" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("No desktop display is configured; pass --no-display and optionally --save-output")
    predictor = init_liam_sam(tracker_conf, prefer_yml_conf=False, detector_name=args.detector_name)
    original_match = install_step2_capture_hook(predictor)
    capture = None
    writer = None
    state = None
    processed = 0
    token = None
    show_masks = not args.boxes_only
    window_name = "LiAMSAM Live"
    try:
        capture = open_capture(args)
        if not args.no_display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        source_fps = capture.capture.get(cv2.CAP_PROP_FPS) if args.input else args.target_fps
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = args.target_fps
        next_frame = time.monotonic()
        while args.max_frames is None or processed < args.max_frames:
            wait = next_frame - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            ok, frame, token = capture.read(after_token=token)
            if not ok or frame is None:
                if not processed:
                    raise RuntimeError("The input source did not provide any frames")
                break
            next_frame = time.monotonic() + 1.0 / args.target_fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            if state is None:
                state = predictor.init_stream_state(
                    rgb, offload_video_to_cpu=args.offload_cache_to_cpu,
                    offload_state_to_cpu=args.offload_cache_to_cpu,
                    offload_yield_to_cpu=args.offload_cache_to_cpu,
                    frame_dt=1.0 / source_fps,
                )
                frame_idx = predictor.process_stream_frame(state, frame_idx=0, verbose=args.verbose)
            else:
                frame_idx = predictor.track_stream_frame(state, rgb, verbose=args.verbose)
            elapsed = time.perf_counter() - started
            snapshot = state.get("_step2_snapshots", {}).get(frame_idx)
            rendered = frame.copy() if snapshot is None else draw_step2_overlay(
                frame, snapshot, alpha=args.mask_alpha, draw_ids=not args.no_ids, show_masks=show_masks,
            )
            cv2.putText(rendered, f"frame={frame_idx} processing={elapsed * 1000:.1f} ms | q quit | m masks",
                        (8, max(18, frame.shape[0] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None and args.save_output:
                writer = make_writer(args.save_output, rendered.shape, source_fps)
            if writer is not None:
                writer.write(rendered)
            processed += 1
            if not args.no_display:
                cv2.imshow(window_name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("m"):
                    show_masks = not show_masks
        print(f"Processed {processed} frames")
        return 0
    finally:
        restore_step2_capture_hook(predictor, original_match)
        if state is not None:
            state["stream_has_ended"] = True
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if not args.no_display:
            cv2.destroyAllWindows()
