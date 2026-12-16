from __future__ import annotations

import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps


_DEFAULT_COLORTAB = "tab10"


def _as_xyxy_np(box):
    if box is None:
        return None
    if isinstance(box, torch.Tensor):
        box = box.detach().cpu().numpy()
    arr = np.asarray(box, dtype=np.float32).reshape(-1)
    if arr.size != 4:
        return None
    return arr


def _find_pred_mask_for_obj(predictor, inference_state, obj_id, frame_idx):
    obj_idx = inference_state["obj_id_to_idx"][obj_id]
    per_obj = inference_state["output_dict_per_obj"][obj_idx]
    for storage_key in ("non_cond_frame_outputs", "cond_frame_outputs"):
        out = per_obj.get(storage_key, {}).get(frame_idx, None)
        if out is None:
            continue
        pred_masks = out.get("pred_masks", None)
        if pred_masks is None:
            continue
        try:
            return pred_masks[0:1].detach().cpu()
        except Exception:
            return pred_masks[0:1]
    return None


def snapshot_step2_state(predictor, inference_state, frame_idx):
    frame_idx = int(frame_idx)
    detections = inference_state["detections"]

    matched_boxes_from_det = detections["matched"]["bboxes_from_det"].get(frame_idx, {})
    matched_boxes_seg = detections["matched"]["bboxes"].get(frame_idx, {})
    unmatched_det_boxes = detections["unresolved"]["bboxes"].get(frame_idx, {})

    candidate_obj_ids = sorted(int(obj_id) for obj_id in matched_boxes_seg.keys())
    masks_by_obj = {}
    for obj_id in candidate_obj_ids:
        pred_mask = _find_pred_mask_for_obj(predictor, inference_state, obj_id, frame_idx)
        if pred_mask is not None:
            masks_by_obj[int(obj_id)] = pred_mask

    vis_obj_ids = [obj_id for obj_id in candidate_obj_ids if obj_id in masks_by_obj]
    return {
        "frame_idx": frame_idx,
        "obj_ids": vis_obj_ids,
        "masks_by_obj": masks_by_obj,
        "matched_det_boxes": {
            int(obj_id): _as_xyxy_np(box) for obj_id, box in matched_boxes_from_det.items()
        },
        "matched_seg_boxes": {
            int(obj_id): _as_xyxy_np(box) for obj_id, box in matched_boxes_seg.items()
        },
        "unmatched_det_boxes": {
            int(det_id): _as_xyxy_np(box) for det_id, box in unmatched_det_boxes.items()
        },
    }


def install_step2_capture_hook(predictor):
    original_match = predictor._match_det2track

    def _wrapped_match(self, frame_idx, inference_state, keep_det_boxes=False):
        out = original_match(frame_idx, inference_state, keep_det_boxes=keep_det_boxes)
        snapshots = inference_state.setdefault("_step2_snapshots", {})
        snapshots.clear()
        snapshots[int(frame_idx)] = snapshot_step2_state(
            self, inference_state, frame_idx
        )
        return out

    predictor._match_det2track = types.MethodType(_wrapped_match, predictor)
    return original_match


def restore_step2_capture_hook(predictor, original_match):
    predictor._match_det2track = original_match


def _resize_mask_to_image(mask_tensor, height, width):
    mask = mask_tensor
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        if mask.shape[0] == 1:
            mask = mask[:, None]
        else:
            mask = mask[None]
    elif mask.ndim != 4:
        raise ValueError(f"Unexpected mask ndim={mask.ndim}")
    mask = F.interpolate(
        mask.float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return (mask > 0)[0, 0].cpu().numpy().astype(bool)


def _resolve_colortab(colortab):
    try:
        return colormaps[colortab]
    except KeyError as exc:
        raise ValueError(
            f"Unknown matplotlib colortab `{colortab}`. Try names like `tab10`, `tab20`, or `Set2`."
        ) from exc


def _color_for_obj_id_bgr(obj_id, color_table):
    colors = getattr(color_table, "colors", None)
    if colors is None:
        rgb = color_table(((int(obj_id) - 1) % 256) / 255.0)[:3]
    else:
        rgb = colors[(int(obj_id) - 1) % len(colors)]
    return tuple(int(round(c * 255.0)) for c in rgb[::-1])


def _draw_box_top_banner(image_bgr, box_xyxy, text, fill_bgr):
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_font_scale = 0.62
    min_font_scale = 0.55
    thickness = 2
    pad_x = 6
    pad_y = 5
    image_h, image_w = image_bgr.shape[:2]
    x0, y0, x1, _ = [int(round(v)) for v in box_xyxy]
    x0 = max(0, min(image_w - 1, x0))
    x1 = max(0, min(image_w - 1, x1))
    y0 = max(0, min(image_h - 1, y0))
    if x1 < x0:
        x0, x1 = x1, x0

    font_scale = base_font_scale
    banner_w = max(1, x1 - x0 + 1)
    max_text_w = max(1, banner_w - (2 * pad_x))
    while True:
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        if text_w <= max_text_w or font_scale <= min_font_scale:
            break
        font_scale = max(min_font_scale, font_scale - 0.02)

    banner_h = text_h + baseline + (2 * pad_y)
    banner_y0 = max(0, y0 - banner_h)
    banner_y1 = min(image_h - 1, banner_y0 + banner_h - 1)
    cv2.rectangle(image_bgr, (x0, banner_y0), (x1, banner_y1), fill_bgr, thickness=-1, lineType=cv2.LINE_AA)
    text_x = x0 + max(0, int(round((banner_w - text_w) / 2.0)))
    text_y = min(image_h - 1 - baseline, banner_y0 + pad_y + text_h)
    cv2.putText(
        image_bgr,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        image_bgr,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def _draw_status_banner(image_bgr, text):
    if not text:
        return
    banner_h = 28
    overlay = image_bgr.copy()
    cv2.rectangle(
        overlay,
        (0, 0),
        (image_bgr.shape[1] - 1, min(image_bgr.shape[0] - 1, banner_h)),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.45, image_bgr, 0.55, 0.0, dst=image_bgr)
    cv2.putText(
        image_bgr,
        text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )


def draw_step2_overlay(
    frame_bgr,
    snapshot,
    alpha=0.38,
    draw_ids=True,
    show_masks=True,
    show_status=True,
    colortab=_DEFAULT_COLORTAB,
    require_box_match_for_masks=True,
):
    image_bgr = np.asarray(frame_bgr).copy()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected frame_bgr with shape HxWx3, got {tuple(image_bgr.shape)}")

    height, width = image_bgr.shape[:2]
    color_table = _resolve_colortab(colortab)
    matched_det_boxes = snapshot.get("matched_det_boxes", {})
    visible_mask_obj_ids = [
        obj_id
        for obj_id in snapshot.get("obj_ids", [])
        if not require_box_match_for_masks or matched_det_boxes.get(obj_id) is not None
    ]
    if show_masks:
        mask_canvas = np.zeros_like(image_bgr, dtype=np.float32)
        mask_alpha = np.zeros((height, width, 1), dtype=np.float32)
        for obj_id in visible_mask_obj_ids:
            mask_t = snapshot["masks_by_obj"].get(obj_id)
            if mask_t is None:
                continue
            mask_bool = _resize_mask_to_image(mask_t, height, width)
            if not mask_bool.any():
                continue
            color_bgr = np.asarray(_color_for_obj_id_bgr(obj_id, color_table), dtype=np.float32)
            mask_canvas[mask_bool] = color_bgr
            mask_alpha[mask_bool, 0] = float(alpha)

        image_float = image_bgr.astype(np.float32)
        image_float = image_float * (1.0 - mask_alpha) + mask_canvas * mask_alpha
        image_bgr = np.clip(image_float, 0.0, 255.0).astype(np.uint8)

    for obj_id in snapshot.get("obj_ids", []):
        box = matched_det_boxes.get(obj_id)
        if box is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        color_bgr = _color_for_obj_id_bgr(obj_id, color_table)
        cv2.rectangle(image_bgr, (x0, y0), (x1, y1), color_bgr, thickness=2, lineType=cv2.LINE_AA)

    if draw_ids:
        for obj_id in snapshot.get("obj_ids", []):
            box = matched_det_boxes.get(obj_id)
            if box is None:
                continue
            _draw_box_top_banner(
                image_bgr,
                box,
                str(obj_id),
                _color_for_obj_id_bgr(obj_id, color_table),
            )

    for det_id, box in snapshot.get("unmatched_det_boxes", {}).items():
        if box is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        red_bgr = (26, 26, 255)
        cv2.rectangle(image_bgr, (x0, y0), (x1, y1), red_bgr, thickness=2, lineType=cv2.LINE_AA)
        label = f"det {det_id}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        label_x0 = max(0, x0)
        label_y1 = max(text_h + baseline + 4, y0)
        cv2.rectangle(
            image_bgr,
            (label_x0, max(0, label_y1 - text_h - baseline - 4)),
            (min(image_bgr.shape[1] - 1, label_x0 + text_w + 6), label_y1),
            red_bgr,
            thickness=-1,
        )
        cv2.putText(
            image_bgr,
            label,
            (label_x0 + 3, label_y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    if show_status:
        num_prop = len(snapshot.get("obj_ids", []))
        num_match = sum(
            1
            for obj_id in snapshot.get("obj_ids", [])
            if snapshot.get("matched_det_boxes", {}).get(obj_id) is not None
        )
        num_unmatched = sum(
            1 for box in snapshot.get("unmatched_det_boxes", {}).values() if box is not None
        )
        status = (
            f"f={snapshot.get('frame_idx', -1):04d} | propagated={num_prop} "
            f"| matched det={num_match} | unmatched det={num_unmatched}"
        )
        _draw_status_banner(image_bgr, status)

    return image_bgr
