"""Shared detector construction and video inference for LiAM-SAM.

The package name remains ``liam_sam``. Tracker overrides use the names documented
in ``configs/README.md``. Detector input size and SAM input size are independent.
"""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import os
from pathlib import Path

from liam_sam.frames import ordered_frame_paths

IMPLEMENTED_DETECTORS = ("rf-detr-b", "rf-detr-s", "rf-detr-l", "yolox-s", "yolox-m", "yolox-l", "yolox-x")
_RFDETR = {"rf-detr-b": ("RFDETRBase", "rf-detr-base.pth", 56),
           "rf-detr-s": ("RFDETRSmall", "rf-detr-small.pth", 32),
           "rf-detr-l": ("RFDETRLarge", "rf-detr-large.pth", 56)}
_OFFICIAL_WEIGHTS = {entry[1] for entry in _RFDETR.values()} | {"rf-detr-base-2.pth"}
_RUNTIME_KEYS = {"detector_name", "detector_ckpt", "rfdetr_ckpt", "yolox_ckpt",
                 "detector_num_classes", "offload_cache_to_cpu", "async_loading_frames",
                 "max_frame_num_to_track", "conf_liam", "optimize_detector",
                 "id_to_category", "classes_dict", "depth_model_path"}
_YOLOX_KEYS = {"yolox_exp_name", "yolox_exp_file", "yolox_profile", "yolox_test_size",
               "yolox_nms_thre", "yolox_test_conf", "yolox_force_test_conf", "yolox_input_is_rgb",
               "yolox_rgb_means", "yolox_rgb_stds", "yolox_num_classes", "yolox_fuse"}


def _normalize_device_str(device):
    """Normalize a device for RF-DETR's device-type-only configuration."""
    value = str(device)
    if value == "cpu" or value.startswith("cuda") or value.startswith("mps"):
        return value.split(":", 1)[0]
    raise ValueError(f"Unsupported device: {device!r}")


def _normalize_ckpt_value(value):
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return str(value)


def _resolve_detector_ckpt(conf):
    values = [_normalize_ckpt_value(conf.get(k)) for k in ("detector_ckpt", "rfdetr_ckpt", "yolox_ckpt")]
    values = {v for v in values if v is not None}
    if len(values) > 1:
        raise ValueError("Conflicting detector checkpoint arguments")
    return next(iter(values), None)


def _resolve_rfdetr_cache_dir():
    configured = os.environ.get("LIAMSAM_RFDETR_CACHE_DIR")
    path = Path(configured).expanduser() if configured else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rfdetr"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


@contextmanager
def _rfdetr_pretrained_workdir(checkpoint):
    """Contain RF-DETR hosted downloads in its configured cache directory."""
    if checkpoint is not None and checkpoint not in _OFFICIAL_WEIGHTS:
        yield
        return
    previous = Path.cwd()
    try:
        os.chdir(_resolve_rfdetr_cache_dir())
        yield
    finally:
        os.chdir(previous)


def _rfdetr_head_size(checkpoint):
    """Read the output-logit count, independent of the tracked class filter."""
    import torch
    # RF-DETR training checkpoints contain an argparse Namespace in addition to
    # tensors. Load only checkpoints obtained from a trusted source.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    bias = state.get("class_embed.bias")
    if bias is None or len(bias.shape) != 1 or bias.shape[0] < 1:
        raise ValueError("RF-DETR checkpoint has no valid class_embed.bias tensor")
    return int(bias.shape[0])


def _validate_classes(classes, head_size=None):
    if classes is None:
        return
    if not isinstance(classes, (list, tuple)) or not classes:
        raise ValueError("tracked_classes must be a nonempty list of detector output IDs")
    for value in classes:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("tracked_classes must contain nonnegative integer output IDs")
        if head_size is not None and value >= head_size:
            raise ValueError(f"Class ID {value} is outside the detector head [0, {head_size - 1}]")


def init_liam_sam(conf_liam_sam, prefer_yml_conf=True, detector_name="rf-detr-l"):
    """Build a tracker without modifying the caller's configuration.

    ``detector_resolution`` (legacy alias ``resolution``) sets detector pixels;
    ``sam_resolution`` sets SAM pixels, default 1024. ``detector_num_classes`` is
    the number of output logits in a custom RF-DETR checkpoint, validated against
    its saved head. ``tracked_classes`` only filters predicted output IDs. Hosted
    COCO weights use person ID 1; the published one-class checkpoints use ID 0.
    ``sam2_checkpoint`` must name an existing local SAM checkpoint.
    Depth configurations require ``depth_model_path``, a local UniK3D snapshot
    with config.json and model.safetensors. Depth uses unit RGB and native SDPA.
    """
    import torch
    from liam_sam.build_sam import build_liam, resolve_liam_config

    conf = deepcopy(dict(conf_liam_sam))
    name = conf.get("detector_name", detector_name)
    if name not in IMPLEMENTED_DETECTORS:
        raise ValueError(f"Unsupported detector {name!r}; choose from {IMPLEMENTED_DETECTORS}")
    checkpoint = _resolve_detector_ckpt(conf)
    if checkpoint:
        local_checkpoint = Path(checkpoint).expanduser()
        if local_checkpoint.is_file() or checkpoint not in _OFFICIAL_WEIGHTS:
            checkpoint = str(local_checkpoint.resolve())
    if checkpoint and checkpoint not in _OFFICIAL_WEIGHTS and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Detector checkpoint does not exist: {checkpoint}")
    tracker_values = {k: v for k, v in conf.items() if k not in _RUNTIME_KEYS | _YOLOX_KEYS}
    tracker_conf = conf.get("conf_liam") or "human/liam.yaml"
    resolved = resolve_liam_config(tracker_conf, prefer_conf=prefer_yml_conf, **tracker_values)
    resolved.setdefault("clear_old_state", True)
    resolved.setdefault("keep_lowres_pred", False)
    resolved.setdefault("store_lowres_pred_as_bool", False)
    resolved.setdefault("device", "cuda")
    resolved.setdefault("image_size", 1024)
    resolved.setdefault("image_size_detector", 512 if name == "rf-detr-s" else 1120)
    depth_path = conf.get("depth_model_path")
    if resolved.get("use_depth", False):
        from liam_sam.depth import local_depth_path, load_depth_config
        depth_path = local_depth_path(depth_path)
        load_depth_config(depth_path)
    elif depth_path is not None:
        raise ValueError("depth_model_path was supplied but use_depth is disabled")
    sam_ckpt = resolved.get("ckpt_path")
    if not sam_ckpt or not Path(sam_ckpt).expanduser().is_file():
        raise FileNotFoundError("sam2_checkpoint must identify an existing local SAM checkpoint")
    resolved["ckpt_path"] = str(Path(sam_ckpt).expanduser().resolve())
    device = str(resolved["device"])
    device_type = _normalize_device_str(device)
    if device_type == "cuda" and ":" in device and int(device.split(":", 1)[1]) != 0:
        raise ValueError("Use CUDA_VISIBLE_DEVICES to select a GPU, then set device='cuda'")
    if device_type == "cuda":
        from liam_sam.liam_sam_base import configure_inference_device
        configure_inference_device(device)
    resolution = resolved["image_size_detector"]
    classes = resolved.get("tracked_classes")
    _validate_classes(classes)
    if name in _RFDETR:
        class_name, _, divisor = _RFDETR[name]
        if resolution % divisor:
            raise ValueError(f"{name} detector resolution must be divisible by {divisor}")
        detector_kwargs = {"resolution": resolution, "device": device_type}
        if checkpoint is not None:
            detector_kwargs["pretrain_weights"] = checkpoint
        requested_head = conf.get("detector_num_classes")
        if checkpoint is not None and checkpoint not in _OFFICIAL_WEIGHTS:
            head_size = _rfdetr_head_size(checkpoint)
            if requested_head is not None and (isinstance(requested_head, bool) or requested_head != head_size):
                raise ValueError(f"detector_num_classes={requested_head} differs from checkpoint output size {head_size}")
            _validate_classes(classes, head_size)
            # RF-DETR 1.2.1 constructs num_classes + 1 output logits.
            detector_kwargs["num_classes"] = head_size - 1
        elif requested_head is not None:
            raise ValueError("detector_num_classes applies only to a custom checkpoint")
        import rfdetr
        with _rfdetr_pretrained_workdir(checkpoint):
            detector = getattr(rfdetr, class_name)(**detector_kwargs)
    else:
        from liam_sam.detectors.yolox import build_yolox_detector
        detector = build_yolox_detector({**conf, "device": device, "resolution": resolution}, name, checkpoint)
    if conf.get("optimize_detector", True):
        # Keep the reference export in full precision, even after a prior tracker.
        context = torch.autocast("cuda", enabled=False) if device_type == "cuda" else nullcontext()
        with context:
            detector.optimize_for_inference()
    predictor = build_liam(detector=detector, **resolved)
    if getattr(predictor, "use_depth", False):
        from liam_sam.depth import load_depth_model
        predictor.set_depth_module(load_depth_model(depth_path))
    predictor.runtime_metadata = {
        "device": device,
        "detector_optimization_autocast": False,
        "detector_optimized": bool(conf.get("optimize_detector", True)),
        "detector_resolution": resolution,
        "sam_resolution": resolved["image_size"],
        "fill_hole_area": resolved.get("fill_hole_area", 8),
        "motion_history_mode": "kalman_depth" if getattr(predictor, "use_depth", False) else "bbox_history",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if device_type == "cuda" else False,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if device_type == "cuda" else False,
        "autocast_dtype": str(torch.get_autocast_dtype("cuda")) if device_type == "cuda" else None,
    }
    if getattr(predictor, "use_depth", False):
        predictor.runtime_metadata["depth"] = predictor.depth_module.runtime_metadata
    return predictor


def track_video(conf_liam_sam, video_path, wandb_run=None, prefer_yml_conf=True, detector_name="rf-detr-l"):
    """Run offline tracking over a video or numeric/suffix-ordered JPEG frames.

    The tracker configuration's ``fps`` controls the motion time step, default
    20. This API does not derive timing from an MP4. For depth-enabled video,
    pass its frame rate as ``fps`` with ``prefer_yml_conf=False``. The live
    viewer separately reads file FPS and supplies the time step explicitly.
    """
    predictor = init_liam_sam(conf_liam_sam, prefer_yml_conf, detector_name)
    if wandb_run is not None:
        wandb_run.watch(predictor, log="all")
    offload = conf_liam_sam.get("offload_cache_to_cpu", False)
    if not isinstance(offload, bool):
        raise ValueError("offload_cache_to_cpu must be a boolean")
    state = predictor.init_state(video_path=str(video_path), offload_video_to_cpu=offload,
                                 offload_state_to_cpu=offload, offload_yield_to_cpu=offload,
                                 async_loading_frames=conf_liam_sam.get("async_loading_frames", True))
    state["runtime_metadata"] = predictor.runtime_metadata
    path = Path(video_path)
    if path.is_dir():
        frames = ordered_frame_paths(path)
        state["frame_names"] = dict(enumerate(map(str, frames)))
    else:
        state["frame_names"] = {i: f"{i + 1:06d}" for i in range(state["num_frames"])}
    requested_frames = conf_liam_sam.get("max_frame_num_to_track")
    if requested_frames is not None and (isinstance(requested_frames, bool) or not isinstance(requested_frames, int) or requested_frames < 1):
        raise ValueError("max_frame_num_to_track must be a positive frame count")
    predictor.propagate_mot_offline(state, start_frame_idx=0,
                                   max_frame_num_to_track=None if requested_frames is None else requested_frames - 1)
    return state
