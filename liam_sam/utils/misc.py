# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import warnings
from threading import Thread

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import time
from psutil import virtual_memory
import time
from collections import defaultdict

from liam_sam.frames import ordered_frame_paths

def get_sdpa_settings():
    if torch.cuda.is_available():
        old_gpu = torch.cuda.get_device_properties(0).major < 7
        # only use Flash Attention on Ampere (8.0) or newer GPUs
        use_flash_attn = torch.cuda.get_device_properties(0).major >= 8
        if not use_flash_attn:
            warnings.warn(
                "Flash Attention is disabled as it requires a GPU with Ampere (8.0) CUDA capability.",
                category=UserWarning,
                stacklevel=2,
            )
        # keep math kernel for PyTorch versions before 2.2 (Flash Attention v2 is only
        # available on PyTorch 2.2+, while Flash Attention v1 cannot handle all cases)
        pytorch_version = tuple(int(v) for v in torch.__version__.split(".")[:2])
        if pytorch_version < (2, 2):
            warnings.warn(
                f"You are using PyTorch {torch.__version__} without Flash Attention v2 support. "
                "Consider upgrading to PyTorch 2.2+ for Flash Attention v2 (which could be faster).",
                category=UserWarning,
                stacklevel=2,
            )
        math_kernel_on = pytorch_version < (2, 2) or not use_flash_attn
    else:
        old_gpu = True
        use_flash_attn = False
        math_kernel_on = True

    return old_gpu, use_flash_attn, math_kernel_on


def get_connected_components(mask):
    """
    Get the connected components (8-connectivity) of binary masks of shape (N, 1, H, W).

    Inputs:
    - mask: A binary mask tensor of shape (N, 1, H, W), where 1 is foreground and 0 is
            background.

    Outputs:
    - labels: A tensor of shape (N, 1, H, W) containing the connected component labels
              for foreground pixels and 0 for background pixels.
    - counts: A tensor of shape (N, 1, H, W) containing the area of the connected
              components for foreground pixels and 0 for background pixels.
    """
    from liam_sam import _C

    return _C.get_connected_componnets(mask.to(torch.uint8).contiguous())


def mask_to_box(masks: torch.Tensor, return_array = True):
    """
    compute bounding box given an input mask

    Inputs:
    - masks: [B, 1, H, W] masks, dtype=torch.Tensor

    Returns:
    - box_coords: [B, 1, 4], contains (x, y) coordinates of top left and bottom right box corners, dtype=torch.Tensor
    """
    B, _, h, w = masks.shape
    device = masks.device
    xs = torch.arange(w, device=device, dtype=torch.int32)
    ys = torch.arange(h, device=device, dtype=torch.int32)
    grid_xs, grid_ys = torch.meshgrid(xs, ys, indexing="xy")
    grid_xs = grid_xs[None, None, ...].expand(B, 1, h, w)
    grid_ys = grid_ys[None, None, ...].expand(B, 1, h, w)
    min_xs, _ = torch.min(torch.where(masks, grid_xs, w).flatten(-2), dim=-1)
    max_xs, _ = torch.max(torch.where(masks, grid_xs, -1).flatten(-2), dim=-1)
    min_ys, _ = torch.min(torch.where(masks, grid_ys, h).flatten(-2), dim=-1)
    max_ys, _ = torch.max(torch.where(masks, grid_ys, -1).flatten(-2), dim=-1)
    if return_array:
        bbox_coords = np.array((min_xs, min_ys, max_xs, max_ys))
    else:
        bbox_coords = torch.stack((min_xs, min_ys, max_xs, max_ys), dim=-1)
    return bbox_coords


def _load_img_as_tensor(img_path, image_size, return_full_res = False):
    img_pil = Image.open(img_path)
    if return_full_res:
        img_full_res = np.array(img_pil.convert("RGB"))#.permute(2, 0, 1)
        if img_full_res.dtype == np.uint8:  # np.uint8 is expected for JPEG images
            img_full_res = img_full_res / 255.0
        else:
            raise RuntimeError(f"Unknown image dtype: {img_full_res.dtype} on {img_path}")
        img_full_res = torch.from_numpy(img_full_res).permute(2, 0, 1)
    img_np = np.array(img_pil.convert("RGB").resize((image_size, image_size)))
    if img_np.dtype == np.uint8:  # np.uint8 is expected for JPEG images
        img_np = img_np / 255.0
    else:
        raise RuntimeError(f"Unknown image dtype: {img_np.dtype} on {img_path}")
    img = torch.from_numpy(img_np).permute(2, 0, 1)
    video_width, video_height = img_pil.size  # the original video size
    if return_full_res:
        return img, video_height, video_width, img_full_res
    else:
        return img, video_height, video_width


def _load_img_from_stream(frame_rgb, image_size, return_full_res=False):
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if not isinstance(frame_rgb, np.ndarray):
        raise TypeError(f"Expected frame_rgb as np.ndarray, got {type(frame_rgb)}")
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected frame_rgb with shape HxWx3, got {tuple(frame_rgb.shape)}"
        )

    if frame_rgb.dtype == np.uint8:
        frame_np = frame_rgb.astype(np.float32) / 255.0
    elif np.issubdtype(frame_rgb.dtype, np.floating):
        frame_np = np.clip(frame_rgb.astype(np.float32), 0.0, 1.0)
    else:
        raise RuntimeError(f"Unsupported stream frame dtype: {frame_rgb.dtype}")

    if not np.isfinite(frame_np).all():
        raise ValueError("Stream frame contains non-finite values")
    video_height, video_width = frame_np.shape[:2]
    if not video_height or not video_width:
        raise ValueError("Stream frame cannot be empty")
    img_full_res = torch.from_numpy(frame_np).permute(2, 0, 1)

    img = F.interpolate(
        img_full_res.unsqueeze(0),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    if return_full_res:
        return img, video_height, video_width, img_full_res
    return img, video_height, video_width


def load_stream_frame(
    frame_rgb,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    compute_device=torch.device("cuda"),
    return_full_res=False,
):
    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]

    if return_full_res:
        img, video_height, video_width, img_full_res = _load_img_from_stream(
            frame_rgb, image_size, return_full_res=True
        )
    else:
        img, video_height, video_width = _load_img_from_stream(
            frame_rgb, image_size, return_full_res=False
        )

    img -= img_mean
    img /= img_std

    if not offload_video_to_cpu:
        img = img.to(compute_device, non_blocking=True)
        if return_full_res:
            img_full_res = img_full_res.to(compute_device, non_blocking=True)

    if return_full_res:
        return img, video_height, video_width, img_full_res
    return img, video_height, video_width


class AsyncFrameBuffer(list):
    """Keep list storage while carrying a background frame-loading failure."""

    def __init__(self, frames):
        super().__init__(frames)
        self.exception = None


def wait_for_frame(frames, frame_idx, *, error_source=None, max_trials=2000,
                   initial_wait=False):
    """Wait in 10 ms polls, preserving ready frames and the loader's error cause."""
    source = frames if error_source is None else error_source

    def read_frame():
        frame = frames.get(frame_idx) if isinstance(frames, dict) else frames[frame_idx]
        if frame is None:
            error = getattr(source, "exception", None)
            if error is not None:
                raise RuntimeError(f"Failure loading video frame {frame_idx}") from error
        return frame

    if not initial_wait:
        frame = read_frame()
        if frame is not None:
            return frame
    for _ in range(max_trials):
        time.sleep(0.01)
        frame = read_frame()
        if frame is not None:
            return frame
    raise TimeoutError(
        f"Video frame {frame_idx} was not available after {max_trials} polling attempts"
    )


class AsyncVideoFrameLoader:
    """
    A list of video frames to be load asynchronously without blocking session start.
    """
    def __init__(
        self,
        img_paths,
        image_size,
        offload_video_to_cpu,
        img_mean,
        img_std,
        compute_device,
        return_full_res=False,
        max_cached_frames = 600,
        max_cached_frames_GPU = 32, #
        mem_cache_extra_safe_guard_percent = 95, # non gpu case only ; TODO extend to gpu?
    ):
        self.mem_cache_extra_safe_guard_percent = mem_cache_extra_safe_guard_percent
        if offload_video_to_cpu:
            self.max_cached_frames = max_cached_frames
        else:
            self.max_cached_frames = max_cached_frames_GPU 
        self.return_full_res = return_full_res
        self.img_paths = img_paths
        self.image_size = image_size
        self.offload_video_to_cpu = offload_video_to_cpu
        self.img_mean = img_mean
        self.img_std = img_std
        # items in `self.images` will be loaded asynchronously
        self.images = AsyncFrameBuffer([None] * len(img_paths))
        if return_full_res:
            self.images_full_res = {}
        # catch and raise any exceptions in the async loading thread
        self.exception = None
        # video_height and video_width be filled when loading the first image
        self.video_height = None
        self.video_width = None
        self.compute_device = compute_device

        # load the first frame to fill video_height and video_width and also
        # to cache it (since it's most likely where the user will click)
        self.__getitem__(0)

        # load the rest of frames asynchronously without blocking the session start
        def _load_frames():
            try:
                for n in tqdm(range(len(self.images)), desc="frame loading (JPEG)"):
                    self.__getitem__(n)
            except Exception as e:
                self.exception = e
                self.images.exception = e

        self.thread = Thread(target=_load_frames, daemon=True)
        self.thread.start()

    def __getitem__(self, index):
        if self.exception is not None:
            raise RuntimeError("Failure in frame loading thread") from self.exception
        
        if self.max_cached_frames is not None: 
            num_cached_frames = sum([im is not None for im in self.images])
            wait_for_more = num_cached_frames > self.max_cached_frames
            if self.mem_cache_extra_safe_guard_percent is not None:
                mem = virtual_memory()
                used_percent = mem.percent
                wait_for_more = wait_for_more or (used_percent > self.mem_cache_extra_safe_guard_percent)
            while wait_for_more:
                time.sleep(0.02)
                num_cached_frames = sum([im is not None for im in self.images])
                wait_for_more  = num_cached_frames > self.max_cached_frames
                if self.mem_cache_extra_safe_guard_percent is not None and self.offload_video_to_cpu:
                    mem = virtual_memory()
                    used_percent = mem.percent
                    wait_for_more = wait_for_more or (used_percent > self.mem_cache_extra_safe_guard_percent)
        img = self.images[index]
        if img is not None:
            if self.return_full_res:
                return img, self.images_full_res[index]
            else:
                return img

        if self.return_full_res:
            img, video_height, video_width, img_full_res = _load_img_as_tensor(
                self.img_paths[index], self.image_size, self.return_full_res
            )
        else:
            img, video_height, video_width = _load_img_as_tensor(
                self.img_paths[index], self.image_size, self.return_full_res
            )
        self.video_height = video_height
        self.video_width = video_width
        # normalize by mean and std
        img -= self.img_mean
        img /= self.img_std
        if not self.offload_video_to_cpu:
            img = img.to(self.compute_device, non_blocking=True)
            if self.return_full_res:
                img_full_res = img_full_res.to(self.compute_device, non_blocking=True)
        self.images[index] = img
        if self.return_full_res:
            # self.img_full_res = img_full_res
            self.images_full_res[index] = img_full_res
            return img, img_full_res
        else:
            return img

    def __len__(self):
        return len(self.images)


def load_video_frames(
    video_path,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    async_loading_frames=False,
    compute_device=torch.device("cuda"),
    return_full_res = False,
    max_cached_frames = 600, # async case only
):
    """
    Load the video frames from video_path. The frames are resized to image_size as in
    the model and are loaded to GPU if offload_video_to_cpu=False. This is used by the demo.
    """
    is_bytes = isinstance(video_path, bytes)
    is_str = isinstance(video_path, str)
    is_mp4_path = is_str and os.path.splitext(video_path)[-1] in [".mp4", ".MP4"]
    if is_bytes or is_mp4_path:
        return load_video_frames_from_video_file(
            video_path=video_path,
            image_size=image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            img_mean=img_mean,
            img_std=img_std,
            compute_device=compute_device,
            return_full_res = return_full_res

        )
    elif is_str and os.path.isdir(video_path):
        return load_video_frames_from_jpg_images(
            video_path=video_path,
            image_size=image_size,
            offload_video_to_cpu=offload_video_to_cpu,
            img_mean=img_mean,
            img_std=img_std,
            async_loading_frames=async_loading_frames,
            compute_device=compute_device,
            return_full_res = return_full_res,
            max_cached_frames = max_cached_frames
        )
    else:
        raise NotImplementedError(
            "Only MP4 video and JPEG folder are supported at this moment"
        )


def load_video_frames_from_jpg_images(
    video_path,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    async_loading_frames=False,
    compute_device=torch.device("cuda"),
    return_full_res = False,
    max_cached_frames = 600, # for async case only
):
    """
    Load JPEGs named by frame number or by a BDD video prefix and frame number.

    The frames are resized to image_size x image_size and are loaded to GPU if
    `offload_video_to_cpu` is `False` and to CPU if `offload_video_to_cpu` is `True`.

    You can load a frame asynchronously by setting `async_loading_frames` to `True`.
    """
    if isinstance(video_path, str) and os.path.isdir(video_path):
        jpg_folder = video_path
    else:
        raise NotImplementedError(
            "Only JPEG frames are supported at this moment. For video files, you may use "
            "ffmpeg (https://ffmpeg.org/) to extract frames into a folder of JPEG files, such as \n"
            "```\n"
            "ffmpeg -i <your_video>.mp4 -q:v 2 -start_number 0 <output_dir>/'%05d.jpg'\n"
            "```\n"
            "where `-q:v` generates high-quality JPEG frames and `-start_number 0` asks "
            "ffmpeg to start the JPEG file from 00000.jpg."
        )

    img_paths = [str(path) for path in ordered_frame_paths(jpg_folder)]
    num_frames = len(img_paths)
    if num_frames == 0:
        raise RuntimeError(f"no images found in {jpg_folder}")
    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]

    if async_loading_frames:
        if return_full_res:
            lazy_images = AsyncVideoFrameLoader(
                img_paths,
                image_size,
                offload_video_to_cpu,
                img_mean,
                img_std,
                compute_device,
                return_full_res,
                max_cached_frames,
            )
            return lazy_images.images, lazy_images.video_height, lazy_images.video_width, lazy_images.images_full_res
        else:
            lazy_images = AsyncVideoFrameLoader(
                img_paths,
                image_size,
                offload_video_to_cpu,
                img_mean,
                img_std,
                compute_device,
                return_full_res,
                max_cached_frames,
            )
            return lazy_images, lazy_images.video_height, lazy_images.video_width

    images = torch.zeros(num_frames, 3, image_size, image_size, dtype=torch.float32)
    images_full_res = {}
    for n, img_path in enumerate(tqdm(img_paths, desc="frame loading (JPEG)")):
        if return_full_res:
            images[n], video_height, video_width , images_full_res[n] = _load_img_as_tensor(img_path, image_size, True)
            # images_full_res.append(image_full_res)
            if not offload_video_to_cpu:
                images_full_res[n] = images_full_res[n].to(compute_device)
        else:
            images[n], video_height, video_width = _load_img_as_tensor(img_path, image_size)
    # if return_full_res:
    #     images_full_res = torch.stack(images_full_res, dim=0)
    if not offload_video_to_cpu:
        images = images.to(compute_device)
        img_mean = img_mean.to(compute_device)
        img_std = img_std.to(compute_device)
        # if return_full_res:
        #     images_full_res = images_full_res.to(compute_device)
    # normalize by mean and std
    images -= img_mean
    images /= img_std
    if return_full_res:
        return images, video_height, video_width, images_full_res
    else:
        return images, video_height, video_width


def load_video_frames_from_video_file(
    video_path,
    image_size,
    offload_video_to_cpu,
    img_mean=(0.485, 0.456, 0.406),
    img_std=(0.229, 0.224, 0.225),
    compute_device=torch.device("cuda"),
    return_full_res = False # for the detector (it has its own preprocessing typically preserving aspect ration which sam does not) # TODO : not optimal, improve that
):
    """Load the video frames from a video file."""
    import decord

    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    # Get the original video height and width
    decord.bridge.set_bridge("torch")
    video_height, video_width, _ = decord.VideoReader(video_path).next().shape
    # Iterate over all frames in the video
    images = []
    if not return_full_res:
        for frame in decord.VideoReader(video_path, width=image_size, height=image_size):
            images.append(frame.permute(2, 0, 1))
    else:
        images_full_res = {}
        for index, frame in enumerate(decord.VideoReader(video_path, width=-1, height=-1)):
            im = frame.permute(2, 0, 1).float()
            images_full_res[index] = im / 255.0

            im_small = torch.nn.functional.interpolate(im.unsqueeze(0).float(),
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True)[0]
            images.append(im_small)


    images = torch.stack(images, dim=0).float() / 255.0
    if not offload_video_to_cpu:
        images = images.to(compute_device)
        img_mean = img_mean.to(compute_device)
        img_std = img_std.to(compute_device)
    # normalize by mean and std
    images -= img_mean
    images /= img_std
    if not return_full_res:
        return images, video_height, video_width
    else:
        return images, video_height, video_width, images_full_res


def fill_holes_in_mask_scores(mask, max_area):
    """
    A post processor to fill small holes in mask scores with area under `max_area`.
    """
    # Holes are those connected components in background with area <= self.max_area
    # (background regions are those with mask scores <= 0)
    assert max_area > 0, "max_area must be positive"

    input_mask = mask
    try:
        labels, areas = get_connected_components(mask <= 0)
        is_hole = (labels > 0) & (areas <= max_area)
        # We fill holes with a small positive mask score (0.1) to change them to foreground.
        mask = torch.where(is_hole, 0.1, mask)
    except Exception as e:
        # Skip the post-processing step on removing small holes if the CUDA kernel fails
        warnings.warn(
            f"{e}\n\nSkipping the post-processing step due to the error above. You can "
            "still use SAM 2 and it's OK to ignore the error above, although some post-processing "
            "functionality may be limited (which doesn't affect the results in most cases; see "
            "https://github.com/facebookresearch/sam2/blob/main/INSTALL.md).",
            category=UserWarning,
            stacklevel=2,
        )
        mask = input_mask

    return mask


def concat_points(old_point_inputs, new_points, new_labels):
    """Add new points and labels to previous point inputs (add at the end)."""
    if old_point_inputs is None:
        points, labels = new_points, new_labels
    else:
        points = torch.cat([old_point_inputs["point_coords"], new_points], dim=1)
        labels = torch.cat([old_point_inputs["point_labels"], new_labels], dim=1)

    return {"point_coords": points, "point_labels": labels}


class IntervalProfiler:
    def __init__(self, interval_frames: int, device=None, logger=print, enabled: bool = True):
        
        self._enabled = enabled
        if self._enabled:
            self.interval = max(1, int(interval_frames))
            self.logger = logger
            self.device = device
            self._sums = defaultdict(float)      # seconds per key
            self._calls = defaultdict(int)       # call count per key
            self._counts = defaultdict(int)      # extra counters (e.g., objs)
            self._frames_in_window = 0
            self._total_frames = 0
            self._sync = None
            try:
                import torch
                if getattr(device, "type", None) == "cuda":
                    self._sync = torch.cuda.synchronize
            except Exception:
                pass

    class _Ctx:
        def __init__(self, outer, name, count_obj=False):
            self.outer, self.name, self.count_obj = outer, name, count_obj
        def __enter__(self):
            if self.outer._sync: self.outer._sync()
            self.t0 = time.perf_counter()
            return self
        def __exit__(self, exc_type, exc, tb):
            if self.outer._sync: self.outer._sync()
            dt = time.perf_counter() - self.t0
            o = self.outer
            o._sums[self.name] += dt
            o._calls[self.name] += 1
            if self.count_obj:
                o._counts["objs"] += 1

    class _Ctx_disabled:
        def __init__(self, outer, name, count_obj=False):
            self.outer, self.name, self.count_obj = outer, name, count_obj 
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            pass


    def ctx(self, name, *, per_obj=False):
        if self._enabled:
            return self._Ctx(self, name, count_obj=per_obj)
        else:
            return self._Ctx_disabled(self, name, count_obj=per_obj)

    def add_objs(self, n):
        if n: self._counts["objs"] += int(n)

    def next_frame(self, frame_idx: int):
        if self._enabled:
            self._frames_in_window += 1
            self._total_frames += 1
            if self._frames_in_window % self.interval == 0:
                self._report_and_reset(frame_idx)

    def _ms(self, s): return 1000.0 * s

    def _report_and_reset(self, frame_idx: int):
        if not self._enabled:
            return None
        w = self._frames_in_window
        f0 = self._total_frames - w
        f1 = self._total_frames - 1
        per_obj_funcs = (
            "_run_single_frame_inference", 
            "_tracker_checks_and_get_bbox",
            "_rsfi._prepmem.padding",
            )
        per_obj_called_func = [key for key in per_obj_funcs if self._calls.get(key, 0)]
        objs = self._counts.get("objs", 0)
        nobjs = int(round(objs/(len(per_obj_called_func)*w))) if len(per_obj_called_func)>0 else float('nan')
        lines = [
            "\n----------------------------------------------------------------------------------",
            f"\n[PROFILE] frames {f0} to {f1}  ({w} frames)  ,  objs(avg): {nobjs}\n"]
        # per-object
                
        per_frame_funcs = (
            "run_detector", 
            "_run_single_frame_inferenceBt",
            "_rsfi._get_image_feature",
            "_rsfi._get_maskmem_pos_enc",
            "_rsfi._encode_memory_in_output",
            "_rsfi._prepmem",
            "_rsfi._prepmem.attention",
            "_rsfi._prepmem.attentionSA",
            "_rsfi._prepmem.attentionCA",
            "_rsfi._prepmem.attentionCAmmut",
            "_rsfi._forward_sam_heads",
            "_match_det2track",
            "_resolve_overlappers_simple", 
            "_resolve_overlappers",
            "_resolve_overlappers_score",
            "_resolve_overlappers_mix",
            "_resolve_bleeders",
            "_add_untracked_obj", 
            "_encode_noc_memory",
            "_update_conditional_memory",
            "_update_conditional_memory_auto",
            "_build_tracked_area",
            "_depth_map_prediction",
            "_collect_3D_positions",
            "_update_movement_model",
            "_prune_memory",
            "_clear_old_state", 
            "cuda_clear_cache",
            "frame_total",
        )
        
        for key in per_obj_called_func: # per_obj_funcs:
            # if self._calls.get(key, 0):
            avg = self._ms(self._sums[key] / (max(1, self._calls[key])))
            lines.append(f"  {key:>30}: {avg:7.2f} ms / obj   "
                            f"(calls={self._calls[key]:>3}, total={self._ms(self._sums[key]):>8.1f} ms)")
        # per-frame (or per-call for optional)
        for key in per_frame_funcs:
            if self._calls.get(key, 0):
                if key == "_add_untracked_obj":
                    avg = self._ms(self._sums[key] / self._calls[key])
                    lines.append(f"  {key:>30}: {avg:7.2f} ms / call  "
                                 f"(calls={self._calls[key]:>3}, total={self._ms(self._sums[key]):>8.1f} ms)")
                else:
                    avg = self._ms(self._sums[key] / w)
                    lines.append(f"  {key:>30}: {avg:7.2f} ms / frame "
                                 f"(calls={self._calls[key]:>3}, total={self._ms(self._sums[key]):>8.1f} ms)")
        self.logger("\n".join(lines))

        # reset window
        self._sums.clear(); self._calls.clear(); self._counts.clear()
        self._frames_in_window = 0
