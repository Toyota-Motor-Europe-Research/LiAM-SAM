import warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment 
import torch
from typing import Union
import torch.nn.functional as F

def format_none_frames(bbox, nan=False):
    if bbox is None:
        bbox = np.zeros(4,dtype=np.int64)
        if nan:
            bbox *= np.nan
    return bbox

def resize_bbox(bbox, source_size, target_size):
    """
    Scale a bounding box from `source_size` --> `target_size`.

    Parameters
    ----------
    bbox : list/tuple/ndarray of length 4
        [xmin, ymin, xmax, ymax] in *source* pixel coordinates.
    source_size : tuple  (w_src, h_src)
        Width and height of the image the bbox currently belongs to.
    target_size : tuple  (w_tgt, h_tgt)
        Width and height of the image you want the bbox mapped to.

    Returns
    -------
    list  [xmin, ymin, xmax, ymax] in *target* pixel coordinates,
          clipped so they never exceed the target bounds.
    """
    xmin, ymin, xmax, ymax = bbox
    w_src, h_src = source_size
    w_tgt, h_tgt = target_size
    # scales
    x_scale = w_tgt / w_src
    y_scale = h_tgt / h_src
    # scaling, keeping inclusive upper edge by scaling (max+1) then -1
    xmin_t = int(round(xmin * x_scale))
    xmax_t = int(round((xmax + 1) * x_scale - 1))
    ymin_t = int(round(ymin * y_scale))
    ymax_t = int(round((ymax + 1) * y_scale - 1))
    # cliping to valid pixel range
    xmin_t = max(0, xmin_t)
    ymin_t = max(0, ymin_t)
    xmax_t = min(w_tgt - 1, xmax_t)
    ymax_t = min(h_tgt - 1, ymax_t)
    return [xmin_t, ymin_t, xmax_t, ymax_t]

def resize_bbox_torch(bbox, source_size, target_size):
    """
    Scale a bounding box (or batch of boxes) from `source_size` --> `target_size`.
    Parameters
    ----------
    bbox : Tensor | list-like
        [..., 4] as [xmin, ymin, xmax, ymax] in *source* pixel coords.
        Accepts a single box (4,) or a batch (N, 4). If not a tensor,
        it will be converted to a torch tensor (float32).
    source_size : tuple  (w_src, h_src)
    target_size : tuple  (w_tgt, h_tgt)
    Returns
    -------
    Tensor
        int64 tensor with shape (4,) for a single box or (N, 4) for a batch,
        in *target* pixel coords, clipped to valid bounds.
    """
    w_src, h_src = source_size
    w_tgt, h_tgt = target_size
    # to tensor on its existing device (if already a tensor)
    t = torch.as_tensor(bbox, dtype=torch.float32)
    single = t.ndim == 1
    if single:
        t = t.unsqueeze(0)  # (1, 4)
    device = t.device
    x_scale = torch.tensor(w_tgt / w_src, dtype=t.dtype, device=device)
    y_scale = torch.tensor(h_tgt / h_src, dtype=t.dtype, device=device)

    xmin, ymin, xmax, ymax = t.unbind(dim=-1)
    # keeping inclusive upper edge by scaling (max+1) then -1
    xmin_t = torch.round(xmin * x_scale)
    xmax_t = torch.round((xmax + 1) * x_scale - 1)
    ymin_t = torch.round(ymin * y_scale)
    ymax_t = torch.round((ymax + 1) * y_scale - 1)

    out = torch.stack([xmin_t, ymin_t, xmax_t, ymax_t], dim=-1).to(torch.int64)
    # cliping to [0, w_tgt-1] for x and [0, h_tgt-1] for y
    out[..., 0::2] = out[..., 0::2].clamp(0, w_tgt - 1)  # x: xmin, xmax
    out[..., 1::2] = out[..., 1::2].clamp(0, h_tgt - 1)  # y: ymin, ymax

    return out[0] if single else out

def mask2bbox(mask, actual_im_size = None):
    """
    """
    # squeezing mask to 2D if not
    mask_2d = np.squeeze(mask)
    # indices of all non-zero pixels
    ys, xs = np.where(mask_2d > 0)
    # returning None if no foreground pixels are found
    if len(xs) == 0 or len(ys) == 0:
        return None
    # computing the bbox coordinates
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    bbox = [xmin, ymin, xmax, ymax]
    if actual_im_size is not None:
        bbox = resize_bbox(
            bbox,
            source_size=mask_2d.shape,
            target_size=actual_im_size)
    return bbox

def mask2bbox_torch(masks: torch.Tensor, actual_im_size = None, return_array = True):
    """
    compute bounding box given an input mask

    Inputs:
    - masks: [B, 1, H, W] masks, dtype=torch.Tensor

    Returns:
    - box_coords: [B, 1, 4], contains (x, y) coordinates of top left and bottom right box corners, dtype=torch.Tensor
    """
    if len(masks.shape) == 3:
        B, h, w = masks.shape
    else:
        B, _, h, w = masks.shape
    device = masks.device
    xs = torch.arange(w, device=device, dtype=torch.int32)
    ys = torch.arange(h, device=device, dtype=torch.int32)
    grid_xs, grid_ys = torch.meshgrid(xs, ys, indexing="xy")
    if len(masks.shape) > 3:
        grid_xs = grid_xs[None, None, ...].expand(B, 1, h, w)
        grid_ys = grid_ys[None, None, ...].expand(B, 1, h, w)
    if masks.dtype is not torch.bool:
        masks = masks>0
    min_xs, _ = torch.min(torch.where(masks, grid_xs, w).flatten(-2), dim=-1)
    max_xs, _ = torch.max(torch.where(masks, grid_xs, -1).flatten(-2), dim=-1)
    min_ys, _ = torch.min(torch.where(masks, grid_ys, h).flatten(-2), dim=-1)
    max_ys, _ = torch.max(torch.where(masks, grid_ys, -1).flatten(-2), dim=-1)
    bbox_coords = torch.stack((min_xs, min_ys, max_xs, max_ys), dim=-1)
    if actual_im_size is not None:
        bbox_coords = resize_bbox_torch(
            bbox_coords,
            source_size=masks.shape[-2:],
            target_size=actual_im_size)
    if B==1:
        bbox_coords = bbox_coords.squeeze()
    if return_array:
        bbox_coords = bbox_coords.cpu().numpy()
    return bbox_coords

def mask_areas_torch(
    masks: torch.Tensor,
    return_array: bool = True,
    return_val_if_single = True
):
    
    if masks.ndim == 3:
        B, H, W = masks.shape
        m = masks
    else:
        B, _, H, W = masks.shape
        m = masks.squeeze(1)  # [B, H, W], safe if already [B,H,W]
    device = m.device
    # binarize if logit
    if m.dtype is not torch.bool:
        m = m > 0
    # flattening to [B, HW] and casting to float
    m_flat = m.reshape(B, -1).to(dtype=torch.float32)
    # areas per mask: [B]
    areas = m_flat.sum(dim=1, dtype=torch.int32).to(torch.float32)
    if return_val_if_single and B==1:
        areas = areas[0]
    if return_array:
        return areas.detach().cpu().numpy()
    return areas

def bin_mask_dilation(mask, r_dilation):
    if mask.dtype!=torch.bool:
        mask = mask > 0
    return F.max_pool2d(
            mask.float(), 
            kernel_size=2*r_dilation + 1, 
            stride=1, padding=r_dilation
        ) > 0

@torch.no_grad()
def bin_mask_erosion(mask: torch.Tensor, r: int):
    # mask: (1,1,H,W) bool/0-1
    if r <= 0:
        return (mask > 0)
    m = (mask > 0).float()  # 0/1
    k = 2*r + 1
    # outside treated as 0 --> proper erosion at borders; exact for binary masks
    er = F.avg_pool2d(m, kernel_size=k, stride=1, padding=r, count_include_pad=True) == 1.0
    return er


def masks_iou_matrix_torch(
    masks: torch.Tensor,
    return_array: bool = True,
    empty_value = 0.0,
) -> Union[torch.Tensor, "np.ndarray"]:
    """
    Compute the pairwise IoU matrix for a stack of masks along the batch dim.
    Inputs:
    - masks: [B, H, W] or [B, 1, H, W] tensor. Any non-bool dtype will be
             thresholded with (> 0) to get binary masks.
    Returns:
    - iou: [B, B] matrix of IoUs. If return_array is True, returns a NumPy array
           on CPU. Otherwise returns a torch.Tensor on the same device as input.
    Notes:
    - Empty to empty comparisons are defined as IoU = 0.0.
    - Complexity is O(B^2 * HW) but implemented via a single matmul for speed.
    """
    if masks.ndim == 3:
        B, H, W = masks.shape
        m = masks
    else:
        B, _, H, W = masks.shape
        m = masks.squeeze(1)  # [B, H, W]
    device = m.device
    # binarize if logit
    if m.dtype is not torch.bool:
        m = m > 0
    # flatten to [B, HW] and cast to float for fast intersections via matmul
    m_flat = m.reshape(B, -1).to(dtype=torch.float32)
    # areas per mask: [B]
    areas = m_flat.sum(dim=1, dtype=torch.int32).to(torch.float32)
    # pairwise intersections via matrix multiply: [B, B]
    intersections = m_flat @ m_flat.t()
    # unions: [B, B]
    unions = areas[:, None] + areas[None, :] - intersections
    # handling empty to empty: IoU = 1; else when union==0 (shouldn't happen except empty to empty), IoU = 0
    empty = areas == 0
    both_empty = empty[:, None] & empty[None, :]
    # avoiding division by zero
    iou = torch.zeros_like(intersections, dtype=torch.float32, device=device)
    valid = unions > 0
    iou[valid] = intersections[valid] / unions[valid]
    iou[both_empty] = empty_value # 0 denom filler
    if return_array:
        return iou.detach().cpu().numpy()
    return iou

import torch
from typing import Union, Literal, Optional

def mask_areas_torch(
    masks: torch.Tensor,
    return_array: bool = True,
    return_val_if_single: bool = True,
):
    """
    Per-mask pixel counts (sum of 1s). Accepts [B,H,W] or [B,1,H,W].
    Uses exact integer accumulation; no need for bf16/fp16 here.
    """
    m = masks if masks.ndim == 3 else masks.squeeze(1)          # [B,H,W]
    if m.dtype is not torch.bool:
        m = m > 0

    B = m.shape[0]
    areas = m.flatten(1).sum(dim=1, dtype=torch.int32).to(torch.float32)  # [B]

    if return_val_if_single and B == 1:
        areas = areas[0]  # scalar tensor

    if return_array:
        return areas.detach().cpu().numpy()
    return areas


def masks_iou_matrix_torch_fast(
    masks: torch.Tensor,
    return_array: bool = True,
    empty_value: float = 0.0,
    precision: Literal["fp32","bf16","fp16"] = "fp16",
    chunk: Optional[int] = None,
) -> Union[torch.Tensor, "np.ndarray"]:
    """
    Pairwise IoU for masks stacked along B. Accepts [B,H,W] or [B,1,H,W].

    - `precision="fp32"`: single fp32 matmul (simple, exact).
    - `precision="bf16"`: chunked bf16 matmuls, fp32 accumulation (exact if chunk ≤ 256).
    - `precision="fp16"`: chunked fp16 matmuls, fp32 accumulation (exact if chunk ≤ 2048).

    `empty_value` is written for empty to empty comparisons (IoU undefined).
    """
    # normalizing and binarizing
    m = masks if masks.ndim == 3 else masks.squeeze(1)          # [B,H,W]
    if m.dtype is not torch.bool:
        m = m > 0

    B, H, W = m.shape
    HW = H * W
    device = m.device

    # Areas: exact counts -> fp32
    areas = m.flatten(1).sum(dim=1, dtype=torch.int32).to(torch.float32)   # [B]

    # Intersections
    if precision == "fp32":
        m_flat_f32 = m.flatten(1).to(torch.float32)                        # [B,HW]
        intersections = m_flat_f32 @ m_flat_f32.t()                        # [B,B] fp32
    else:
        # choosing dtype + safe default chunk ensuring exact partial sums
        if precision == "bf16":
            low_dtype = torch.bfloat16
            default_chunk = 256    # all integers ≤256 are exactly representable in bf16
        elif precision == "fp16":
            low_dtype = torch.float16
            default_chunk = 2048   # all integers ≤2048 are exactly representable in fp16
        else:
            raise ValueError("precision must be 'fp32', 'bf16', or 'fp16'")

        c = default_chunk if chunk is None else max(1, min(int(chunk), HW))

        m_flat_bool = m.flatten(1)                                        # [B,HW] bool
        intersections = torch.zeros(B, B, device=device, dtype=torch.float32)
        for start in range(0, HW, c):
            part = m_flat_bool[:, start:start+c].to(low_dtype)            # [B,c]
            # each (part @ part.t()) entry ≤ c --> exactly representable in chosen dtype
            intersections += (part @ part.t()).to(torch.float32)          # accumulate in fp32

    unions = areas[:, None] + areas[None, :] - intersections               # [B,B] fp32

    # IoU with guard for union==0 (empty-empty)
    iou = torch.where(
        unions > 0,
        intersections / unions,
        torch.full_like(unions, empty_value, dtype=torch.float32, device=device),
    )

    # making empty-empty exactly `empty_value`
    empty = areas == 0
    iou[empty[:, None] & empty[None, :]] = empty_value

    if return_array:
        return iou.detach().cpu().numpy()
    return iou


def bbox_area_numpy(bboxes):
    """
    Compute the area for each bounding box.
    bboxes: numpy array of shape (N, 4) in [x_min, y_min, x_max, y_max] format.
    Returns an array of shape (N,) with each box's area.
    """
    if len(bboxes.shape)==1:
        widths = np.maximum(0, bboxes[2] - bboxes[0])
        heights = np.maximum(0, bboxes[3] - bboxes[1])
    else:
        widths = np.maximum(0, bboxes[:, 2] - bboxes[:, 0])
        heights = np.maximum(0, bboxes[:, 3] - bboxes[:, 1])
    return widths * heights


def bbox_iou_numpy(boxes1, boxes2=None):
    """
    Compute the IoU between each pair of boxes from two arrays.
    boxes1: numpy array of shape (N, 4)
    boxes2: numpy array of shape (M, 4), if None same as boxes1
    Returns an (N, M) array containing the IoU for each pair.
    """
    area1 = bbox_area_numpy(boxes1)  #len() Shape: (N,)
    if boxes2 is None:
        boxes2=boxes1.copy()
        area2=area1.copy()
    else:
        area2 = bbox_area_numpy(boxes2)  # Shape: (M,)

    inter_xmin = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_ymin = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_xmax = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_ymax = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_width = np.maximum(0, inter_xmax - inter_xmin)
    inter_height = np.maximum(0, inter_ymax - inter_ymin)
    inter_area = inter_width * inter_height

    union_area = area1[:, None] + area2[None, :] - inter_area
    iou = inter_area / union_area
    return iou

def bbox_ior_numpy(boxes1, boxes_ref=None):
    """
    Compute the IoU between each pair of boxes from two arrays.
    boxes1: numpy array of shape (N, 4)
    boxes_ref: numpy array of shape (M, 4), if None same as boxes1
    Returns an (N, M) array containing the IoU for each pair.
    """
    area1 = bbox_area_numpy(boxes1)  #len() Shape: (N,)
    # if boxes_ref is None:
    #     boxes_ref=boxes1.copy()
    #     area_ref=area1.copy()
    # else:
    area_ref = bbox_area_numpy(boxes_ref)  # Shape: (M,)

    inter_xmin = np.maximum(boxes1[:, None, 0], boxes_ref[None, :, 0])
    inter_ymin = np.maximum(boxes1[:, None, 1], boxes_ref[None, :, 1])
    inter_xmax = np.minimum(boxes1[:, None, 2], boxes_ref[None, :, 2])
    inter_ymax = np.minimum(boxes1[:, None, 3], boxes_ref[None, :, 3])

    inter_width = np.maximum(0, inter_xmax - inter_xmin)
    inter_height = np.maximum(0, inter_ymax - inter_ymin)
    inter_area = inter_width * inter_height

    if area_ref==0:
        iou = np.inf
    else:
        iou = inter_area / area_ref
    return iou

@torch.no_grad()
def sample_points_from_mask(
        mask: torch.Tensor, 
        n: int, 
        replace: bool = False,
        return_as_numpy=True,
        original_image_size = None
    ):
        """
        Uniform sampling inside a binary mask using torch.multinomial.
        mask: (H, W) bool / {0,1} tensor
        n: number of points
        replace: sample with/without replacement
        returns: (n, 2) int tensor of [y, x] pixel indices
        """
        
        if mask.dtype != torch.bool:
            mask = mask > 0

        mask = mask.squeeze()
        H, W = mask.shape
        # 1) Collecting linear indices of True pixels (size M)
        valid_flat = mask.view(-1).nonzero(as_tuple=True)[0]   # (M,)
        M = valid_flat.numel()
        if M == 0:
            raise ValueError("Mask has no True pixels.")
        if not replace and n > M:
            raise ValueError("n > number of True pixels; set replace=True to allow duplicates.")

        # 2) Multinomial sampling with uniform weights over the M valid pixels
        picks_in_valid = torch.multinomial(
            torch.ones(M, device=mask.device), n, replacement=replace
        )                                                      # (n,)
        flat = valid_flat[picks_in_valid]                     # (n,)
        y = flat // W
        x = flat %  W

        if original_image_size is not None and original_image_size!=(H, W):
            # resizing point coord to original size
            H0, W0 = int(original_image_size[0]), int(original_image_size[1])
            sy = H0 / float(H)
            sx = W0 / float(W)
            y = ((y.float() + 0.5) * sy - 0.5).round().clamp_(0, H0 - 1).long()
            x = ((x.float() + 0.5) * sx - 0.5).round().clamp_(0, W0 - 1).long()
        points = torch.stack([x,y], dim=1)   

        if return_as_numpy:
            points = points.cpu().numpy()  .astype(np.float32)
        return points

import torch
import torch.nn.functional as F

@torch.no_grad()
def mask_convex_center(
    mask: torch.Tensor,
    return_as_numpy: bool = True,
    original_image_size=None,
    shape: str = "square",   # "square" (fast) or "disk" (accurate)
    eps: float = 1e-6, 
):
    """
    Returns a single point [x, y] near the center guaranteed to lie inside `mask`, fully on GPU.

    Strategy:
      1) Try subpixel center-of-mass (COM); if inside -> return.
      2) Else, center of largest inscribed square (avg_pool2d) or disk (conv2d) via binary search.

    Args:
        mask: (H, W) bool / {0,1} tensor (CPU or CUDA). Will stay on its device.
        return_as_numpy: return np.float32 on CPU if True, else torch.float32 on mask.device
        original_image_size: optional (H0, W0) to map coordinates back (float, subpixel)
        shape: "square" (fast, uses avg_pool2d) or "disk" (conv2d with circular kernel)
        eps: tolerance for float comparisons

    Returns:
        [x, y] float32; guaranteed inside the mask.
    """
    if mask.dtype != torch.bool:
        mask = mask > 0
    mask = mask.squeeze()
    assert mask.ndim == 2, "mask must be 2D (H, W)"
    device = mask.device
    H, W = mask.shape
    if mask.sum() == 0:
        raise ValueError("Mask has no True pixels.")

    m_float = mask.to(torch.float32)

    # ---- 1) Subpixel Center of Mass (fast path)
    yy = torch.arange(H, device=device, dtype=torch.float32).view(H, 1)
    xx = torch.arange(W, device=device, dtype=torch.float32).view(1, W)
    mass = m_float.sum()
    cy = (m_float * yy).sum() / mass
    cx = (m_float * xx).sum() / mass

    # Bilinear sample at (cx, cy) to test if COM is inside without rounding
    # grid_sample expects normalized coords in [-1, 1]
    if H > 1 and W > 1:
        xn = (cx / (W - 1)) * 2 - 1
        yn = (cy / (H - 1)) * 2 - 1
    else:
        # Degenerated tiny images: treating as inside if that pixel is True
        xn, yn = torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

    val = F.grid_sample(
        m_float[None, None, ...],  # (1,1,H,W)
        torch.stack([xn, yn], dim=0).view(1, 1, 1, 2),  # (1,1,1,2)
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True
    ).squeeze()

    if val >= 0.5 - eps:
        x_out, y_out = cx, cy
    else:
        # ---- 2) Largest inscribed shape via binary search 
        # Helper testing radius r and return a boolean map of valid centers
        def valid_centers_square(r: int):
            if r == 0:
                # 1x1 window: valid wherever mask==1
                return m_float[None, None, ...] >= 1.0 - eps
            k = 2 * r + 1
            avg = F.avg_pool2d(m_float[None, None, ...], kernel_size=k, stride=1, padding=r)
            return avg >= 1.0 - eps  # fully inside if average==1

        def valid_centers_disk(r: int):
            if r == 0:
                return m_float[None, None, ...] >= 1.0 - eps
            k = 2 * r + 1
            # building a circular kernel on the fly (small number of times due to log search)
            yy = torch.arange(-r, r + 1, device=device).view(-1, 1).float()
            xx = torch.arange(-r, r + 1, device=device).view(1, -1).float()
            K = ((xx * xx + yy * yy) <= float(r * r)).float()
            s = K.sum()
            out = F.conv2d(m_float[None, None, ...], K[None, None, ...], padding=r)
            return out >= (s - 0.5)  # tolerate tiny FP error

        is_square = shape.lower().startswith("sq")
        valid_fn = valid_centers_square if is_square else valid_centers_disk

        lo, hi = 0, int(min(H, W) // 2)
        best_r = 0
        best_map = None

        while lo <= hi:
            mid = (lo + hi) // 2
            vmap = valid_fn(mid)  # (1,1,H,W) bool
            if vmap.any():
                best_r = mid
                best_map = vmap
                lo = mid + 1
            else:
                hi = mid - 1

        # If everything failed (shouldn’t), falling back to any True pixel
        if best_map is None:
            iy, ix = torch.nonzero(mask, as_tuple=True)
            y_px, x_px = iy[0].float(), ix[0].float()
        else:
            # picking a valid center (tie-breaker: nearest to COM)
            v = best_map.squeeze(0).squeeze(0)  # (H,W) bool
            iy, ix = torch.nonzero(v, as_tuple=True)
            # Choosing the valid center closest to (cx, cy)
            d2 = (ix.float() - cx).pow(2) + (iy.float() - cy).pow(2)
            k = torch.argmin(d2)
            y_px, x_px = iy[k].float(), ix[k].float()

        x_out, y_out = x_px, y_px

    # maping to original image size (subpixel, clamped)
    if original_image_size is not None and original_image_size != (H, W):
        H0, W0 = int(original_image_size[0]), int(original_image_size[1])
        sy = H0 / float(H)
        sx = W0 / float(W)
        y_out = ((y_out + 0.5) * sy - 0.5).clamp(0, H0 - 1)
        x_out = ((x_out + 0.5) * sx - 0.5).clamp(0, W0 - 1)

    if return_as_numpy:
        import numpy as np
        return np.array([float(x_out), float(y_out)], dtype=np.float32)
    else:
        return torch.stack([x_out, y_out]).to(torch.float32)


@torch.no_grad()
def intersec_bbox_mask(
    bbox: np.ndarray,
    mask: torch.Tensor,
    clamp_to_image: bool = True,
    rounding: str = "floor_ceil",   # "floor_ceil" or "round"
    img_size_bbox=None              # Optional (H0, W0): scale bbox coords to mask size
) -> torch.Tensor:
    """
    Return the input binary mask cropped to the bbox *while preserving the original mask shape*.
    Pixels outside the bbox are set to False. Always returns dtype=bool on mask.device.

    Inputs:
      - bbox: [x1, y1, x2, y2] with x2,y2 *exclusive* (float or int), shape (4,).
      - mask: (H, W) bool/{0,1} torch tensor (CPU or CUDA).
      - img_size_bbox: (H0, W0) if bbox was defined on a different image size (will be scaled).
      - rounding: "floor_ceil" (x0=floor,y0=floor,x1=ceil,y1=ceil) or "round".
      - clamp_to_image: clip the box to [0,W]x[0,H] before cropping.

    Returns:
      (H, W) bool tensor on the same device as `mask`.
    """
    # binarizing
    if mask.dtype != torch.bool:
        mask = mask > 0
    mask = mask.squeeze()
    if mask.ndim != 2:
        raise ValueError("mask must be 2D (H, W) after squeeze().")
    H, W = mask.shape
    device = mask.device

    # validating bbox shape (single bbox only; keeps output shape == mask.shape)
    b = np.asarray(bbox, dtype=np.float32)
    if b.ndim != 1 or b.shape[0] != 4:
        raise ValueError("bbox must be a single box with shape (4,), [x1, y1, x2, y2].")

    # rescaling bbox coords from (H0, W0) -> (H, W)
    if img_size_bbox is not None:
        H0, W0 = int(img_size_bbox[0]), int(img_size_bbox[1])
        if H0 <= 0 or W0 <= 0:
            raise ValueError("img_size_bbox must be positive (H0, W0).")
        sx = W / float(W0)
        sy = H / float(H0)
        b = b.copy()
        b[[0, 2]] *= sx
        b[[1, 3]] *= sy

    x1f, y1f, x2f, y2f = b[0], b[1], b[2], b[3]
    if rounding == "round":
        xi0 = int(np.round(x1f))
        yi0 = int(np.round(y1f))
        xi1 = int(np.round(x2f))
        yi1 = int(np.round(y2f))
    else:  # "floor_ceil"
        xi0 = int(np.floor(x1f))
        yi0 = int(np.floor(y1f))
        xi1 = int(np.ceil (x2f))
        yi1 = int(np.ceil (y2f))

    if clamp_to_image:
        xi0 = int(np.clip(xi0, 0, W))
        yi0 = int(np.clip(yi0, 0, H))
        xi1 = int(np.clip(xi1, 0, W))
        yi1 = int(np.clip(yi1, 0, H))
    else:
        # We still need safe slice bounds for the tensor (negative indices wrap)
        # so intersecting with image just for slicing 
        xi0 = max(0, min(W, xi0))
        yi0 = max(0, min(H, yi0))
        xi1 = max(0, min(W, xi1))
        yi1 = max(0, min(H, yi1))

    out = torch.zeros_like(mask, dtype=torch.bool, device=device)
    if (xi1 > xi0) and (yi1 > yi0):
        out[yi0:yi1, xi0:xi1] = mask[yi0:yi1, xi0:xi1]
    return out

@torch.no_grad()
def iou_bbox_mask(
    bbox: np.ndarray,
    mask: torch.Tensor,
    return_as_numpy: bool = True,
    clamp_to_image: bool = True,
    rounding: str = "floor_ceil",   # "floor_ceil" (x1,y1=floor; x2,y2=ceil) or "round"
    img_size_bbox=None,             # Optional (H0, W0): bbox coords live in this image size
    eps: float = 1e-7
):
    """
    Intersection-over-Union between a bbox (NumPy) and a binary mask (Torch), with optional
    rescaling of bbox coordinates from another image size to the mask size.

    Inputs:
      - bbox: [x1, y1, x2, y2] with x2,y2 *exclusive* (float or int), shape (4,) or (M,4).
      - mask: (H, W) bool/{0,1} torch tensor (CPU or CUDA). Computation stays on mask.device.
      - img_size_bbox: (H0, W0) if bbox was defined on a different image size; when given,
                       bbox coords are scaled to the mask size (H, W) before IoU.
      - rounding: how to map float edges to pixel indices:
          * "floor_ceil" -> x0=floor(x1), y0=floor(y1), x1=ceil(x2), y1=ceil(y2)  (default)
          * "round"      -> all edges round to nearest int
      - clamp_to_image: clip the box to [0,W]x[0,H] before computing areas.

    Returns:
      IoU as np.float32 (scalar or (M,)) if return_as_numpy else torch.float32 on mask.device.
    """
    # binarizing
    if mask.dtype != torch.bool:
        mask = mask > 0
    mask = mask.squeeze()
    if mask.ndim != 2:
        raise ValueError("mask must be 2D (H, W) after squeeze().")
    H, W = mask.shape

    # Empty mask -> IoU 0s
    if mask.sum() == 0:
        if np.asarray(bbox).ndim == 1:
            return np.float32(0.0) if return_as_numpy else torch.tensor(0.0, device=mask.device)
        out = np.zeros((np.asarray(bbox).shape[0],), dtype=np.float32) if return_as_numpy \
              else torch.zeros((np.asarray(bbox).shape[0],), device=mask.device)
        return out

    device = mask.device
    m_float = mask.to(torch.float32)

    # Integral image on device (prefix sums) for O(1) rectangle sums
    S = m_float.cumsum(dim=0).cumsum(dim=1)                    # (H, W)
    S = F.pad(S, pad=(1, 0, 1, 0), mode='constant', value=0)   # (H+1, W+1)

    def rect_sum_int(y0, y1, x0, x1):
        # Sum over [y0:y1, x0:x1), all tensors same length
        return S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]

    # preparing boxes
    b = np.asarray(bbox, dtype=np.float32)
    single = (b.ndim == 1)
    if single:
        b = b[None, :]  # (1,4)

    # rescaling bbox coords 
    if img_size_bbox is not None:
        H0, W0 = int(img_size_bbox[0]), int(img_size_bbox[1])
        if H0 <= 0 or W0 <= 0:
            raise ValueError("img_size_bbox must be positive (H0, W0).")
        sx = W / float(W0)
        sy = H / float(H0)
        b = b.copy()
        b[:, [0, 2]] *= sx   # x1, x2
        b[:, [1, 3]] *= sy   # y1, y2

    # Discretize edges to pixel indices (exclusive end)
    x1f, y1f, x2f, y2f = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    if rounding == "round":
        xi0 = np.round(x1f).astype(np.int64)
        yi0 = np.round(y1f).astype(np.int64)
        xi1 = np.round(x2f).astype(np.int64)
        yi1 = np.round(y2f).astype(np.int64)
    else:  # "floor_ceil"
        xi0 = np.floor(x1f).astype(np.int64)
        yi0 = np.floor(y1f).astype(np.int64)
        xi1 = np.ceil (x2f).astype(np.int64)
        yi1 = np.ceil (y2f).astype(np.int64)

    if clamp_to_image:
        xi0 = np.clip(xi0, 0, W)
        yi0 = np.clip(yi0, 0, H)
        xi1 = np.clip(xi1, 0, W)
        yi1 = np.clip(yi1, 0, H)

    # Move indices to device
    xi0_t = torch.from_numpy(xi0).to(device=device, dtype=torch.int64)
    yi0_t = torch.from_numpy(yi0).to(device=device, dtype=torch.int64)
    xi1_t = torch.from_numpy(xi1).to(device=device, dtype=torch.int64)
    yi1_t = torch.from_numpy(yi1).to(device=device, dtype=torch.int64)

    # Intersection
    inter = rect_sum_int(yi0_t, yi1_t, xi0_t, xi1_t).to(torch.float32)
    valid = ((xi1_t > xi0_t) & (yi1_t > yi0_t)).to(torch.float32)
    inter = inter * valid

    # Areas
    box_w = (xi1_t - xi0_t).clamp(min=0).to(torch.float32)
    box_h = (yi1_t - yi0_t).clamp(min=0).to(torch.float32)
    box_area = box_w * box_h
    mask_area = m_float.sum()

    union = box_area + mask_area - inter
    iou = inter / (union + eps)

    if single:
        iou = iou.squeeze(0)

    if return_as_numpy:
        return iou.detach().cpu().numpy().astype(np.float32)
    else:
        return iou


def matching_hungarian(seg_boxes, det_boxes, iou_threshold=0.3):
    """
    Match two bbox lists with the Hungarian algorithm.

    Parameters
    ----------
    boxes1, boxes2 : ndarray, shape (N,4) and (M,4)
        Bounding boxes in [xmin, ymin, xmax, ymax].
    iou_threshold : float
        Pairs whose IoU is below this value are discarded.

    Returns
    -------
    matches : list of (idx1, idx2, iou)
        A list of accepted matches.
    unmatched_1 : list of ints
        Indices in boxes1 that were not matched.
    unmatched_2 : list of ints
        Indices in boxes2 that were not matched.
    """
    N, M = len(seg_boxes), len(det_boxes)
    if N == 0 or M == 0:
        return [], list(range(N)), list(range(M))
    iou = bbox_iou_numpy(seg_boxes, det_boxes)            # (N,M)
    cost = 1.0 - iou                                # maximise IoU --> minimise 1-IoU
    # Pad to square so Hungarian can assign every row/col
    dim = max(N, M)
    pad_cost = np.full((dim, dim), 1.0)             # worst cost (IoU = 0)
    pad_cost[:N, :M] = cost
    row_ind, col_ind = linear_sum_assignment(pad_cost)
    matches, unmatched_1, unmatched_2 = [], [], []
    for r, c in zip(row_ind, col_ind):
        if r < N and c < M:                         # real rows & cols
            if iou[r, c] >= iou_threshold:          # keep only good IoU pairs
                matches.append((r, c, float(iou[r, c])))
            else:
                unmatched_1.append(r)
                unmatched_2.append(c)
        elif r < N:
            unmatched_1.append(r)                   # row assigned to dummy col
        elif c < M:
            unmatched_2.append(c)                   # col assigned to dummy row
    # add any rows/cols the algorithm left untouched (possible when N≠M)
    unmatched_1 += [r for r in range(N) if r not in {m[0] for m in matches} and r not in unmatched_1]
    unmatched_2 += [c for c in range(M) if c not in {m[1] for m in matches} and c not in unmatched_2]
    return matches, unmatched_1, unmatched_2

def matching_greedy(seg_boxes, det_boxes, det_matched, iou_threshold=0.3):
    # should be faster than hungarian because conflicts should be few
    # iom.shape                 ==> (#seg , #det)
    iom = bbox_iou_numpy(seg_boxes, det_boxes)
        # iom[i,j]                  ==> iou of seg[i] with det[j]
    # det_matched.shape         ==>  #det , i.e. len(frame_detections[frame_idx]) 
    # det_bestMatch_value.shape ==>  #det
    # det_bestMatch_index.shape ==>  #det
    iom[iom < iou_threshold] = -1  
    iom[:,det_matched] = -1 # excluding already assigned values
    det_bestMatch_value = np.max(iom, axis=0)
    det_bestMatch_index = np.argmax(iom, axis=0)
    num_det = det_boxes.shape[0]
    num_seg = seg_boxes.shape[0]
    seg_assignement = {}
    det_assignement = {}
    for detIdx in range(num_det):
        if detIdx in det_assignement.keys():
            continue
        unmatched = True
        nit = 0
        while unmatched and nit < num_det: 
            found_conflict = False
            seg_match_idx = det_bestMatch_index[detIdx]
            if seg_match_idx in seg_assignement.keys():
                # moving to next if already assigned and not already excluded
                iom[seg_match_idx, detIdx] = -1
                det_bestMatch_value = np.max(iom, axis=0)
                det_bestMatch_index = np.argmax(iom, axis=0)
                nit+=1  
                continue
            for detCompetIdx in [i for i in range(num_det) if i!=detIdx]:
                # iterating potential competitors with same best match
                seg_compet_idx = det_bestMatch_index[detCompetIdx]
                if seg_match_idx == seg_compet_idx:
                    found_conflict = True

                    if det_bestMatch_value[detIdx] < det_bestMatch_value[detCompetIdx]:
                        # COMPETITOR WINS 
                        if seg_compet_idx not in seg_assignement.keys():
                            # assigning match to competitor
                            seg_assignement[seg_compet_idx] = detCompetIdx
                            det_assignement[detCompetIdx] = seg_compet_idx
                        # iom[seg_match_idx, detIdx] = -1
                        for d in [i for i in range(num_det) if i!=detCompetIdx]:
                            iom[seg_match_idx, d] = -1 # removing the match from original detection
                        # updating original detection best match
                        det_bestMatch_value = np.max(iom, axis=0)
                        det_bestMatch_index = np.argmax(iom, axis=0)
                        nit+=1  # we chunk_start_idx a new while loop iteration to check potential conflict with new match
                        break                        
                    else:
                        # ORIGINAL DET WINS 
                        # iom[seg_compet_idx, detCompetIdx] = -1
                        for d in [i for i in range(num_det) if i!=detIdx]:
                            iom[seg_match_idx, d] = -1
                        det_bestMatch_value = np.max(iom, axis=0)
                        det_bestMatch_index = np.argmax(iom, axis=0)
                        seg_assignement[seg_match_idx] = detIdx
                        det_assignement[detIdx] = seg_match_idx
                        unmatched = False # we exit while loop and move to next detection (first for loop)
                        break
            if not found_conflict:
                # seg_match_idx is uncontested --> original det win
                seg_assignement[seg_match_idx] = detIdx
                det_assignement[detIdx] = seg_match_idx
                unmatched = False # we exit while loop and move to next detection (first for loop)
            elif unmatched:
                # if conflict but still unmatched
                nit+=1     
        # if unmatched:
        #     print(f'WARNING : #{detIdx} detection was never matched')
            # else:
            #     nit += 1
    unmatched_seg = [i for i in range(num_seg) if i not in seg_assignement.keys()]
    return det_bestMatch_index, det_bestMatch_value, iom, det_matched, unmatched_seg
                            

def duplicate_clusters(X: np.ndarray, tol: float = 1.0):
    """
    Find all clusters of rows in X where any two rows in a cluster
    differ by <= tol (in Chebyshev / L∞ metric). Returns a list of
    tuples of indices, each of length >= 2.
    """
    n = X.shape[0]
    # build the tree and get all i<j with max_k |X[i,k]-X[j,k]| <= tol
    tree  = cKDTree(X)
    pairs = tree.query_pairs(r=tol, p=np.inf)

    # union-find setup
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i,j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    
    # merge all connected pairs
    for i,j in pairs:
        union(i,j)
    
    # gather members by root
    clusters = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)
    
    # only keep those with more than one member
    return [tuple(sorted(members)) for members in clusters.values() if len(members) > 1]


def filter_multiple_detections(
        detections, 
        tol=1.0):
    """
    From each group of nearly-duplicate boxes, drop all but the highest-confidence one.
    """
    drop = []
    for cluster in duplicate_clusters(detections.xyxy, tol=tol):
        cluster = list(cluster)
        scores  = detections.confidence[list(cluster)]
        best_i  = cluster[np.argmax(scores)]
        drop.extend(i for i in cluster if i != best_i)
    if len(drop)==0:
        return detections
    # n = detections.xyxy.shape[0]
    n = len(detections.confidence)
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[drop] = False
    detections.confidence = detections.confidence[keep_mask]
    detections.class_id   = detections.class_id[keep_mask]
    detections.xyxy       = detections.xyxy[keep_mask]
    return detections

# liam_sam/utils/mot.py

import numpy as np

def filter_detections_nms(
    detections,
    iou_thd: float = 0.65,
    class_agnostic: bool = False,
):
    """
    IoU-based Non-Maximum Suppression over the detector outputs.

    Args:
        detections: object with at least attributes
            - xyxy:      (N,4) [xmin, ymin, xmax, ymax]
            - confidence:(N,)  float scores
            - class_id:  (N,)  ints (optional if class_agnostic=True)
        iou_thd: IoU threshold for suppression 
        class_agnostic: if True, run NMS across all boxes together; otherwise per class.

    Returns:
        The input detections object, filtered in-place (attributes sliced).
    """
    # print(f'\nNMS {iou_thd}')
    # ----------- guard rails -----------
    # pull arrays as numpy
    boxes = np.asarray(getattr(detections, "xyxy", np.zeros((0, 4), dtype=np.float32)))
    scores = np.asarray(getattr(detections, "confidence", np.zeros((len(boxes),), dtype=np.float32)))
    if boxes.size == 0:
        return detections

    if not class_agnostic and hasattr(detections, "class_id"):
        classes = np.asarray(detections.class_id)
    else:
        classes = None

    # global sort by score desc for greedy NMS
    order = np.argsort(-scores)
    boxes  = boxes[order]
    scores = scores[order]
    if classes is not None:
        classes = classes[order]

    keep_global = []

    # ----------- helper: IoU vs one box -----------
    def _iou_with(box, others):
        # others: (M,4)
        # computes IoU(box[None,:], others) -> (M,)
        x1 = np.maximum(box[0], others[:, 0])
        y1 = np.maximum(box[1], others[:, 1])
        x2 = np.minimum(box[2], others[:, 2])
        y2 = np.minimum(box[3], others[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        a1 = (box[2] - box[0]) * (box[3] - box[1])
        a2 = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
        return inter / (a1 + a2 - inter + 1e-9)

    # ----------- NMS (class-aware or agnostic) -----------
    if classes is None:
        # one pass, agnostic
        idxs = np.arange(len(boxes))
        while idxs.size > 0:
            i = idxs[0]
            keep_global.append(i)
            if idxs.size == 1:
                break
            ious = _iou_with(boxes[i], boxes[idxs[1:]])
            idxs = idxs[1:][ious <= iou_thd]
    else:
        # per-class
        for c in np.unique(classes):
            cls_mask = (classes == c)
            idxs = np.nonzero(cls_mask)[0]
            while idxs.size > 0:
                i = idxs[0]
                keep_global.append(i)
                if idxs.size == 1:
                    break
                ious = _iou_with(boxes[i], boxes[idxs[1:]])
                idxs = idxs[1:][ious <= iou_thd]

    keep_global = np.array(sorted(keep_global))  # keep in score-desc order already

    # ----------- slice the detections object in-place -----------
    N = len(order)
    inv_order = np.empty(N, dtype=np.int64)
    inv_order[order] = np.arange(N)
    # map back to original indices
    keep_orig = order[keep_global]

    def _slice_attr(obj, name):
        if not hasattr(obj, name):
            return
        arr = getattr(obj, name)
        try:
            # numpy / list
            if isinstance(arr, np.ndarray):
                setattr(obj, name, arr[keep_orig])
            elif hasattr(arr, "__len__"):
                # generic sequence
                setattr(obj, name, [arr[i] for i in keep_orig])
        except Exception:
            # be conservative: ignore non-indexable attrs
            pass

    # Common attributes to slice
    for attr_name in [
        "xyxy", "confidence", "class_id",
        # add more here if your container carries them (e.g. masks, track ids, logits)
        "mask", "logits", "track_id"
    ]:
        _slice_attr(detections, attr_name)

    # If the container has any other vectorized attributes of length N, slice them too.
    # (Safe best-effort: only for plain attribute storage)
    if hasattr(detections, "__dict__"):
        for k, v in list(detections.__dict__.items()):
            if k in ("xyxy", "confidence", "class_id", "mask", "logits", "track_id"):
                continue
            try:
                if hasattr(v, "__len__") and len(v) == N:
                    if isinstance(v, np.ndarray):
                        detections.__dict__[k] = v[keep_orig]
                    else:
                        detections.__dict__[k] = [v[i] for i in keep_orig]
            except Exception:
                pass

    return detections


def filter_classes(
        detections, 
        classes_to_keep):
    """
    """
    n = len(detections.confidence)
    keep_mask = np.zeros(n, dtype=bool)
    for idx in range(n):
        cat = detections.class_id[idx]
        if cat in classes_to_keep:
            keep_mask[idx] = True
    detections.confidence = detections.confidence[keep_mask]
    detections.class_id   = detections.class_id[keep_mask]
    detections.xyxy       = detections.xyxy[keep_mask]
    return detections

# def pairwise_miou_from_logits(pred_masks: torch.Tensor) -> torch.Tensor:
#     """
#     Compute pairwise IoU (B x B) from per-object mask logits.

#     Args:
#         pred_masks: [B, 1, H, W] logits. We binarize with (logit > 0).

#     Returns:
#         iou: [B, B] matrix where iou[i,j] = IoU(mask_i, mask_j).
#              Diagonal entries are 1.0 (IoU with itself).
#     """
#     B = pred_masks.size(0)
#     if B == 1:
#         return pred_masks.new_ones(1, 1)

#     # Binarize with threshold at 0 (same convention used elsewhere in the code)
#     bin_masks = (pred_masks > 0).to(dtype=torch.float32)  # [B,1,H,W]
#     bin_masks = bin_masks.flatten(2)                       # [B,1,HW]
#     bin_masks = bin_masks.squeeze(1)                       # [B,HW]

#     # Intersection: (A & B)  -> elementwise min for binary
#     # Union: (A | B) -> A + B - A&B
#     # Efficient batched matmul trick: treat vectors as {0,1} and use dot-products.
#     inter = bin_masks @ bin_masks.t()                      # [B,B]
#     area = bin_masks.sum(dim=1, keepdim=True)              # [B,1]
#     union = area + area.t() - inter                        # [B,B]

#     # Avoid 0/0 when both masks are empty: define IoU=1 for identical empties
#     eps = 1e-6
#     iou = inter / (union + eps)
#     # If both rows are all-zero, union==0; make those IoUs 1 on the diagonal, 0 off-diagonal.
#     both_empty = (area == 0) & (area.t() == 0)             # [B,B] bool
#     iou = torch.where(both_empty, torch.eye(B, device=iou.device), iou)

#     return iou

import torch

def pairwise_miou_from_logits(pred_masks: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU (B x B) from per-object mask logits.

    Args:
        pred_masks: [B, 1, H, W] logits. We binarize with (logit > 0).

    Returns:
        iou: [B, B] where iou[i,j] = IoU(mask_i, mask_j).
             By design: if the union of a pair is 0 (both masks empty), IoU is set to 0.
             For non-empty masks, diagonal entries are 1.0.
    """
    # Binarize at 0, flatten to [B, HW]
    bin_masks = (pred_masks > 0).to(dtype=torch.float32)  # [B,1,H,W]
    bin_masks = bin_masks.flatten(2).squeeze(1)           # [B,HW]

    # Intersection and areas via dot-products on {0,1} vectors
    inter = bin_masks @ bin_masks.t()                     # [B,B]
    area = bin_masks.sum(dim=1, keepdim=True)             # [B,1]
    union = area + area.t() - inter                       # [B,B]

    # IoU with explicit zero-division handling: set to 0 wherever union == 0
    iou = torch.zeros_like(union, dtype=torch.float32)    # [B,B]
    nonzero_union = union > 0
    iou[nonzero_union] = inter[nonzero_union] / union[nonzero_union]

    return iou
