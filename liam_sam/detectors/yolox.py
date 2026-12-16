import os

import numpy as np


_BYTETRACK_RGB_MEANS = (0.485, 0.456, 0.406)
_BYTETRACK_RGB_STDS = (0.229, 0.224, 0.225)


def _require_supervision():
    try:
        import supervision as sv
    except ImportError as exc:
        raise ImportError(
            "supervision is required to use YOLOX with LiAMSAM. "
            "Install it with `pip install supervision`."
        ) from exc
    return sv


def _normalize_class_name(name):
    return str(name).strip().lower()


def _sorted_class_items(classes_dict):
    def _sort_key(item):
        key, _ = item
        try:
            return int(key)
        except Exception:
            return key

    return sorted(classes_dict.items(), key=_sort_key)


def build_yolox_class_map(conf_liam_sam):
    # Map common COCO names to project-specific names used in id_to_category.
    coco_alias = {
        "person": "pedestrian",
        "motorbike": "motorcycle",
    }

    classes_dict = conf_liam_sam.get("id_to_category") or conf_liam_sam.get("classes_dict")
    if not isinstance(classes_dict, dict):
        return {}

    norm_name_to_id = {}
    for cat_id, name in _sorted_class_items(classes_dict):
        try:
            out_id = int(cat_id)
        except Exception:
            out_id = cat_id
        norm_name_to_id[_normalize_class_name(name)] = out_id

    from yolox.data.datasets import COCO_CLASSES

    class_id_map = {}
    for idx, coco_name in enumerate(COCO_CLASSES):
        key = _normalize_class_name(coco_name)
        key = coco_alias.get(key, key)
        if key in norm_name_to_id:
            class_id_map[idx] = norm_name_to_id[key]
    return class_id_map


def _extract_model_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict):
        model_state = ckpt_obj.get("model")
        if isinstance(model_state, dict):
            return model_state
        return ckpt_obj
    return ckpt_obj


def _infer_num_classes_from_state_dict(model_state):
    if not isinstance(model_state, dict):
        return None

    class_counts = []
    for key, value in model_state.items():
        if ".cls_preds." not in key or not key.endswith(".weight"):
            continue
        if not hasattr(value, "shape") or len(value.shape) < 1:
            continue
        class_counts.append(int(value.shape[0]))

    if not class_counts:
        return None

    unique_counts = sorted(set(class_counts))
    if len(unique_counts) != 1:
        raise ValueError(
            f"Inconsistent YOLOX class-head sizes in checkpoint: {unique_counts}. "
            "Expected a single class count across all head.cls_preds.*.weight tensors."
        )
    return unique_counts[0]


def _parse_test_size(value):
    if value is None:
        return None

    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"Invalid yolox_test_size={value}. Expected 2 values (H, W).")
        return (int(value[0]), int(value[1]))

    if isinstance(value, str):
        txt = value.strip().lower().replace("x", ",")
        parts = [p.strip() for p in txt.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                f"Invalid yolox_test_size='{value}'. Expected format 'H,W' or 'H x W'."
            )
        return (int(parts[0]), int(parts[1]))

    if isinstance(value, (int, float)):
        side = int(value)
        return (side, side)

    raise ValueError(f"Unsupported yolox_test_size type: {type(value)}")


def _parse_bool(value, default):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def _parse_triplet(value, default):
    if value is None:
        return tuple(float(v) for v in default)

    if isinstance(value, str):
        txt = value.strip().replace(" ", "")
        if txt == "":
            return tuple(float(v) for v in default)
        parts = [p for p in txt.replace(";", ",").split(",") if p]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(f"Unsupported triplet type: {type(value)}")

    if len(parts) != 3:
        raise ValueError(f"Expected 3 values, got {len(parts)} in {value!r}")
    return tuple(float(p) for p in parts)


class YoloXDetectorWrapper:
    def __init__(
        self,
        model,
        exp,
        device,
        class_id_map=None,
        test_size=None,
        input_is_rgb=True,
        test_conf=None,
        force_test_conf=False,
        preprocess_mode="yolox",
        rgb_means=None,
        rgb_stds=None,
    ):
        import torch
        from yolox.data.data_augment import preproc
        from yolox.utils import postprocess

        self._sv = _require_supervision()
        self.model = model
        self.exp = exp
        self.device = torch.device(device)
        self.class_id_map = class_id_map or {}
        self.num_classes = int(getattr(exp, "num_classes", 80))
        if test_size is None:
            test_size = getattr(exp, "test_size", (640, 640))
        if test_size is None:
            test_size = (640, 640)
        self.test_size = tuple(int(v) for v in test_size)
        self.input_is_rgb = bool(input_is_rgb)
        self.test_conf = float(test_conf) if test_conf is not None else float(getattr(exp, "test_conf", 0.01))
        self.force_test_conf = bool(force_test_conf)
        self.nms_thre = float(getattr(exp, "nmsthre", 0.45))
        self.preprocess_mode = str(preprocess_mode).strip().lower()
        if self.preprocess_mode not in {"yolox", "bytetrack"}:
            raise ValueError(
                f"Unsupported YOLOX preprocess_mode='{preprocess_mode}'. "
                "Expected one of {'yolox', 'bytetrack'}."
            )
        means = rgb_means if rgb_means is not None else _BYTETRACK_RGB_MEANS
        stds = rgb_stds if rgb_stds is not None else _BYTETRACK_RGB_STDS
        self.rgb_means = np.array(means, dtype=np.float32).reshape(1, 1, 3)
        self.rgb_stds = np.array(stds, dtype=np.float32).reshape(1, 1, 3)
        self._preproc = preproc
        self._postprocess = postprocess

    def optimize_for_inference(self):
        return self

    def _empty_detections(self):
        return self._sv.Detections(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
            class_id=np.zeros((0,), dtype=np.int64),
        )

    def _to_hwc_uint8(self, image):
        import torch

        if isinstance(image, torch.Tensor):
            if image.dim() != 3:
                raise ValueError(f"YOLOX expected CHW image tensor, got shape={tuple(image.shape)}")
            img = image.detach().float().cpu().permute(1, 2, 0).numpy()
        else:
            img = np.asarray(image)
            if img.ndim != 3:
                raise ValueError(f"YOLOX expected HWC image array, got shape={tuple(img.shape)}")
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        # YOLOX training/eval pipeline relies on OpenCV BGR ordering.
        if self.input_is_rgb:
            img = img[:, :, ::-1].copy()
        return img

    def _preprocess_with_yolox_api(self, img, ratio):
        try:
            # Official YOLOX API: preproc(img, input_size, swap=(2, 0, 1))
            img_proc, ratio_out = self._preproc(img, self.test_size)
            if ratio_out is not None:
                ratio = float(ratio_out)
            return img_proc, ratio
        except TypeError:
            # Compatibility fallback for forks with preproc(img, targets, input_size)
            img_proc, _ = self._preproc(img, None, self.test_size)
            return img_proc, ratio

    def _preprocess_bytetrack(self, img):
        import cv2

        if len(img.shape) == 3:
            padded_img = np.ones((self.test_size[0], self.test_size[1], 3), dtype=np.float32) * 114.0
        else:
            padded_img = np.ones(self.test_size, dtype=np.float32) * 114.0
        ratio = min(self.test_size[0] / img.shape[0], self.test_size[1] / img.shape[1])
        resized_img = cv2.resize(
            img,
            (int(img.shape[1] * ratio), int(img.shape[0] * ratio)),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        rh, rw = resized_img.shape[:2]
        padded_img[:rh, :rw] = resized_img

        # ByteTrack ValTransform path: BGR -> RGB, then normalize.
        padded_img = padded_img[:, :, ::-1]
        padded_img /= 255.0
        padded_img -= self.rgb_means
        padded_img /= self.rgb_stds
        padded_img = padded_img.transpose((2, 0, 1))
        padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
        return padded_img, float(ratio)

    def _remap_classes(self, class_ids, confidence, boxes):
        if not self.class_id_map:
            return class_ids, confidence, boxes
        mapped = np.array([self.class_id_map.get(int(cid), -1) for cid in class_ids], dtype=np.int64)
        keep = mapped >= 0
        if not np.any(keep):
            return (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 4), dtype=np.float32),
            )
        return mapped[keep], confidence[keep], boxes[keep]

    def predict(self, image, threshold=0.5):
        import torch

        img = self._to_hwc_uint8(image)
        h, w = img.shape[:2]
        ratio = min(self.test_size[0] / h, self.test_size[1] / w)

        if self.preprocess_mode == "bytetrack":
            img_proc, ratio = self._preprocess_bytetrack(img)
        else:
            img_proc, ratio = self._preprocess_with_yolox_api(img, ratio)

        tensor = torch.from_numpy(img_proc).unsqueeze(0).float().to(self.device)
        conf_thre = self.test_conf if self.force_test_conf else float(threshold)
        with torch.no_grad():
            outputs = self.model(tensor)
            try:
                outputs = self._postprocess(
                    outputs,
                    num_classes=self.num_classes,
                    conf_thre=conf_thre,
                    nms_thre=self.nms_thre,
                    class_agnostic=False,
                )
            except TypeError:
                # ByteTrack postprocess has no class_agnostic kwarg.
                outputs = self._postprocess(
                    outputs,
                    self.num_classes,
                    conf_thre,
                    self.nms_thre,
                )

        if outputs is None or outputs[0] is None or len(outputs[0]) == 0:
            return self._empty_detections()

        det = outputs[0]
        boxes = (det[:, 0:4] / ratio).detach().cpu().numpy().astype(np.float32)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
        confidence = (det[:, 4] * det[:, 5]).detach().cpu().numpy().astype(np.float32)
        class_ids = det[:, 6].detach().cpu().numpy().astype(np.int64)

        class_ids, confidence, boxes = self._remap_classes(class_ids, confidence, boxes)
        if boxes.shape[0] == 0:
            return self._empty_detections()
        return self._sv.Detections(
            xyxy=boxes,
            confidence=confidence,
            class_id=class_ids,
        )


def build_yolox_detector(conf_liam_sam, detector_name, ckpt_path=None):
    import torch
    from yolox.exp import get_exp
    from yolox.utils import fuse_model

    size = detector_name.split("-", 1)[1]
    exp_name = conf_liam_sam.get("yolox_exp_name", f"yolox-{size}")
    exp_file = conf_liam_sam.get("yolox_exp_file", None)
    exp = get_exp(exp_file, exp_name)
    yolox_profile = str(conf_liam_sam.get("yolox_profile", "")).strip().lower()
    use_bytetrack_profile = yolox_profile in {"bytetrack", "dancetrack"}
    preprocess_mode = "bytetrack" if use_bytetrack_profile else "yolox"

    # test_size priority: explicit yolox_test_size > bytrack profile default > generic resolution > exp default.
    test_size = _parse_test_size(conf_liam_sam.get("yolox_test_size"))
    if test_size is None and use_bytetrack_profile and exp_file is None:
        test_size = (800, 1440)
    if test_size is None:
        resolution = conf_liam_sam.get("resolution")
        if resolution is not None:
            resolution = int(resolution)
            if resolution <= 0:
                raise ValueError(f"Invalid YOLOX resolution: {resolution}. Expected a positive integer.")
            test_size = (resolution, resolution)
    if test_size is None and getattr(exp, "test_size", None) is not None:
        test_size = tuple(int(v) for v in exp.test_size)
    if test_size is None:
        test_size = (640, 640)
    exp.test_size = test_size

    nms_thre = conf_liam_sam.get("yolox_nms_thre")
    if nms_thre is None and use_bytetrack_profile and exp_file is None:
        nms_thre = 0.7
    if nms_thre is not None:
        exp.nmsthre = float(nms_thre)

    test_conf = conf_liam_sam.get("yolox_test_conf")
    if test_conf is None and use_bytetrack_profile and exp_file is None:
        test_conf = 0.01
    if test_conf is not None:
        exp.test_conf = float(test_conf)

    force_test_conf = _parse_bool(
        conf_liam_sam.get("yolox_force_test_conf"),
        default=use_bytetrack_profile,
    )
    input_is_rgb = _parse_bool(conf_liam_sam.get("yolox_input_is_rgb"), default=True)
    rgb_means = _parse_triplet(conf_liam_sam.get("yolox_rgb_means"), _BYTETRACK_RGB_MEANS)
    rgb_stds = _parse_triplet(conf_liam_sam.get("yolox_rgb_stds"), _BYTETRACK_RGB_STDS)

    if not ckpt_path:
        ckpt_path = conf_liam_sam.get("detector_ckpt") or conf_liam_sam.get("yolox_ckpt")
    if not ckpt_path:
        ckpt_path = os.path.join(os.getcwd(), f"yolox_{size}.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"YOLOX checkpoint not found: {ckpt_path}. "
            "Set `detector_ckpt` (or legacy `yolox_ckpt`) or place yolox_<size>.pth in the working directory."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_state = _extract_model_state_dict(ckpt)
    inferred_num_classes = _infer_num_classes_from_state_dict(model_state)

    requested_num_classes = conf_liam_sam.get("yolox_num_classes")
    if requested_num_classes is not None:
        target_num_classes = int(requested_num_classes)
    elif inferred_num_classes is not None:
        target_num_classes = int(inferred_num_classes)
    else:
        target_num_classes = int(getattr(exp, "num_classes", 80))

    default_num_classes = int(getattr(exp, "num_classes", target_num_classes))
    if target_num_classes != default_num_classes:
        print(
            f"[YOLOX] Adapting exp.num_classes from {default_num_classes} to {target_num_classes} "
            f"to match checkpoint: {ckpt_path}"
        )
    exp.num_classes = target_num_classes

    model = exp.get_model()
    try:
        incompatible = model.load_state_dict(model_state, strict=False)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Failed to load YOLOX checkpoint: {ckpt_path}. "
            "If this is a custom checkpoint, set `yolox_num_classes` to match its head size."
        ) from exc

    if hasattr(incompatible, "missing_keys") and hasattr(incompatible, "unexpected_keys"):
        if incompatible.missing_keys or incompatible.unexpected_keys:
            print(
                "[YOLOX] Checkpoint loaded with "
                f"{len(incompatible.missing_keys)} missing keys and "
                f"{len(incompatible.unexpected_keys)} unexpected keys."
            )

    model.to(torch.device(conf_liam_sam.get("device", "cuda")))
    model.eval()
    if conf_liam_sam.get("yolox_fuse", True):
        model = fuse_model(model)

    print(
        "[YOLOX] Settings: "
        f"profile={yolox_profile or 'default'}, "
        f"test_size={tuple(exp.test_size)}, "
        f"test_conf={float(getattr(exp, 'test_conf', 0.01)):.4f}, "
        f"nmsthre={float(exp.nmsthre):.4f}, "
        f"preprocess_mode={preprocess_mode}, "
        f"input_is_rgb={input_is_rgb}, "
        f"force_test_conf={force_test_conf}"
    )

    class_id_map = build_yolox_class_map(conf_liam_sam)
    return YoloXDetectorWrapper(
        model=model,
        exp=exp,
        device=conf_liam_sam.get("device", "cuda"),
        class_id_map=class_id_map,
        test_size=test_size,
        input_is_rgb=input_is_rgb,
        test_conf=getattr(exp, "test_conf", 0.01),
        force_test_conf=force_test_conf,
        preprocess_mode=preprocess_mode,
        rgb_means=rgb_means,
        rgb_stds=rgb_stds,
    )
