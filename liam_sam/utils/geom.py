import torch
import torch.nn.functional as F
import kornia.morphology as KM
from kornia.contrib import connected_components as connected_components_8

from typing import List, Dict, Any, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, patheffects

@torch.no_grad()
def connected_components_torch(
    mask: torch.Tensor,
    connectivity: int = 8,       # 8 (diagonals connect) or 4 (edges only --> more separation) 
    min_size: int = 0,           # drop components with area < min_size (pixels)
    sort_by_area: bool = True,   # largest component first
    output_bin_masks: bool = True,  # True --> list[bool tensor]; False --> label map
):
    # TODO: implement batched version
    """
    Pure-PyTorch connected components on a single 2D binary mask. 
    Args
    ----
    mask : (H, W) bool / 0-1 tensor
    connectivity : {4, 8}
    min_size : int
    sort_by_area : bool
    output_bin_masks : bool
        - True  --> returns (list_of_bool_masks, info)
        - False --> returns (labels_int32, info)
    Returns
    -------
    If output_bin_masks:
        bin_masks : list[(H, W) bool tensor]  # one tensor per component
        info      : list of dicts: {"id","area","centroid":(y,x),"bbox":(ymin,xmin,ymax,xmax)}
    Else:
        labels    : (H, W) int32 tensor, 0=bg, 1..K = component ids
        info      : same as above
    """
    if mask.ndim != 2:
        raise ValueError("mask must be 2D (H, W)")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    m = mask.to(dtype=torch.bool)
    H, W = m.shape
    device = m.device

    # giving each pixel a unique id; 0 for background.
    ids = torch.arange(H * W, device=device, dtype=torch.int64).view(1, 1, H, W)
    labels = torch.where(m.view(1, 1, H, W), ids, torch.zeros_like(ids))

    # propagating the max id across the chosen neighborhood until convergence.
    max_iters = max(H, W)  # upper bound
    for _ in range(int(max_iters)):
        prev = labels
        if connectivity == 8:
            neigh_max = F.max_pool2d(labels.float(), kernel_size=3, stride=1, padding=1)
        else:
            # 4-connectivity: take max over horizontal and vertical neighborhoods only
            horiz = F.max_pool2d(labels.float(), kernel_size=(1, 3), stride=1, padding=(0, 1))
            vert  = F.max_pool2d(labels.float(), kernel_size=(3, 1), stride=1, padding=(1, 0))
            neigh_max = torch.maximum(horiz, vert)
        labels = torch.where(m.view(1,1,H,W), neigh_max.to(torch.int64), torch.zeros_like(labels))
        if torch.equal(labels, prev):
            break

    labels2d = labels.view(H, W)

    # gathering unique foreground ids and areas
    uniq = torch.unique(labels2d)
    uniq = uniq[uniq > 0]
    if uniq.numel() == 0:
        if output_bin_masks:
            return [], []
        else:
            return labels2d.new_zeros((H, W), dtype=torch.int32), []

    # areas
    # (vectorized counting via broadcasting would be heavy; loop better for small K number of components)
    areas = torch.stack([(labels2d == u).sum() for u in uniq]).to(torch.int64)
    keep = areas >= int(min_size)
    uniq, areas = uniq[keep], areas[keep]
    if uniq.numel() == 0:
        if output_bin_masks:
            return [], []
        else:
            return labels2d.new_zeros((H, W), dtype=torch.int32), []

    if sort_by_area:
        order = torch.argsort(areas, descending=True)
        uniq, areas = uniq[order], areas[order]

    # remaping to contiguous ids 1..K
    lut = torch.zeros(int(uniq.max().item()) + 1, dtype=torch.int32, device=device)
    for i, u in enumerate(uniq, start=1):
        lut[int(u.item())] = i

    out = torch.zeros_like(labels2d, dtype=torch.int32)
    fg = labels2d > 0
    out[fg] = lut[labels2d[fg]]

    # building info and (optionally) boolean masks
    info = []
    if output_bin_masks:
        bin_masks = []
        for i in range(1, uniq.numel() + 1):
            comp = (out == i)
            ys, xs = comp.nonzero(as_tuple=True)
            area = int(ys.numel())
            cy = ys.float().mean().item()
            cx = xs.float().mean().item()
            ymin, xmin = int(ys.min().item()), int(xs.min().item())
            ymax, xmax = int(ys.max().item()) + 1, int(xs.max().item()) + 1
            bin_masks.append(comp)
            info.append({"id": i, "area": area, "centroid": (cy, cx), "bbox": (ymin, xmin, ymax, xmax)})
        return bin_masks, info
    else:
        for i in range(1, uniq.numel() + 1):
            ys, xs = (out == i).nonzero(as_tuple=True)
            area = int(ys.numel())
            cy = ys.float().mean().item()
            cx = xs.float().mean().item()
            ymin, xmin = int(ys.min().item()), int(xs.min().item())
            ymax, xmax = int(ys.max().item()) + 1, int(xs.max().item()) + 1
            info.append({"id": i, "area": area, "centroid": (cy, cx), "bbox": (ymin, xmin, ymax, xmax)})
        return out, info



def _shift2d(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift HxW or 1x1xHxW tensor by (dy, dx) with zero/False padding."""
    assert x.dim() in (2, 4)
    if x.dim() == 2:
        x = x[None, None]
        squeeze_back = True
    else:
        squeeze_back = False

    b, c, h, w = x.shape
    pad_left   = max(dx, 0)
    pad_right  = max(-dx, 0)
    pad_top    = max(dy, 0)
    pad_bottom = max(-dy, 0)
    x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))

    y0 = pad_top
    y1 = y0 + h
    x0 = pad_left
    x1 = x0 + w
    y = x_pad[:, :, y0:y1, x0:x1]

    if squeeze_back:
        y = y[0, 0]
    return y

def _disk_kernel(radius: int, device, dtype):
    r = int(radius)
    ys, xs = torch.meshgrid(
        torch.arange(-r, r + 1, device=device),
        torch.arange(-r, r + 1, device=device),
        indexing='ij'
    )
    ker = ((xs * xs + ys * ys) <= r * r).to(dtype)
    return ker.view(*ker.shape) # ker.view(1,1, *ker.shape)

# -------------------------------------------------
# Mask-aware Sobel with coverage gating for quality
# -------------------------------------------------
def _masked_sobel_grad(
    value_image: torch.Tensor,  # [1,1,H,W] float
    value_mask: torch.Tensor,   # [1,1,H,W] {0,1} where values are valid and finite
    min_grad_coverage: float = 0.7,
):
    """
    Returns (grad_magnitude, reliable_mask).
    'reliable_mask' requires that the convolution kernel saw enough valid support locally.
    """
    device, dtype = value_image.device, value_image.dtype

    # Sobel kernels
    kx = torch.tensor([[1, 0, -1],
                       [2, 0, -2],
                       [1, 0, -1]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[1,  2,  1],
                       [0,  0,  0],
                       [-1, -2, -1]], device=device, dtype=dtype).view(1, 1, 3, 3)

    # Local valid coverage for each kernel
    ones = torch.ones_like(value_mask, dtype=dtype)
    denom_x = F.conv2d(value_mask, kx.abs(), padding=1)
    denom_y = F.conv2d(value_mask, ky.abs(), padding=1)
    max_x   = F.conv2d(ones,        kx.abs(), padding=1).clamp_min(1e-6)
    max_y   = F.conv2d(ones,        ky.abs(), padding=1).clamp_min(1e-6)

    coverage_x = (denom_x / max_x)
    coverage_y = (denom_y / max_y)

    gx = F.conv2d(value_image * value_mask, kx, padding=1) / denom_x.clamp_min(1e-6)
    gy = F.conv2d(value_image * value_mask, ky, padding=1) / denom_y.clamp_min(1e-6)
    grad_mag = torch.sqrt(gx * gx + gy * gy)

    reliable = (coverage_x >= min_grad_coverage) & (coverage_y >= min_grad_coverage) & (value_mask > 0.5)
    grad_mag = grad_mag * reliable.to(dtype)
    return grad_mag, reliable

# -----------------------------------------
# Hysteresis (Canny-like) until convergence
# -----------------------------------------
def _hysteresis_from_grad(
    grad_norm: torch.Tensor,   # [1,1,H,W] in [0,1]
    region_mask: torch.Tensor, # [1,1,H,W] {0,1} allowed area
    low: float,
    high: float,
    max_iter_cap: int,
):
    """Propagate strong through weak inside region_mask until convergence."""
    strong = (grad_norm >= high) & (region_mask > 0.5)
    weak   = (grad_norm >= low)  & (region_mask > 0.5)

    edges = strong.clone()
    k3 = torch.ones((3, 3), device=edges.device, dtype=grad_norm.dtype)
    it = 0
    while True:
        it += 1
        grown = KM.dilation(edges.to(grad_norm.dtype), k3) > 0.5
        edges_next = (edges | (grown & weak))
        if torch.equal(edges_next, edges) or it >= max_iter_cap:
            break
        edges = edges_next
    return edges.to(grad_norm.dtype)

# -------------------------------------------------------
# Optional 4-connected components
# -------------------------------------------------------
def _connected_components_4(binary_mask: torch.Tensor, max_iter_cap: int = 2048) -> torch.Tensor:
    """
    4-neighbor CCL via max-propagation across (up, down, left, right).
    binary_mask: [1,1,H,W] float in {0,1}
    returns labels (same shape, float for parity with Kornia; cast later by caller).
    """
    assert binary_mask.ndim == 4 and binary_mask.shape[1] == 1
    b, _, h, w = binary_mask.shape
    mask_bool = binary_mask == 1
    labels = torch.arange(b * h * w, device=binary_mask.device, dtype=torch.float32).view(b, 1, h, w)
    labels[~mask_bool] = 0.0

    it = 0
    while True:
        it += 1
        l = labels
        n_up    = _shift2d(l,  0, -1)
        n_down  = _shift2d(l,  0,  1)
        n_left  = _shift2d(l, -1,  0)
        n_right = _shift2d(l,  1,  0)
        l_next = torch.max(torch.max(torch.max(torch.max(l, n_up), n_down), n_left), n_right)
        l_next = torch.where(mask_bool, l_next, torch.zeros_like(l_next))
        if torch.equal(l_next, l) or it >= max_iter_cap:
            labels = l_next
            break
        labels = l_next
    return labels

# ---------------------------------------------------------
# segment_depth_edges_masked 
# ---------------------------------------------------------
def segment_depth_edges_masked(
    depth: torch.Tensor,
    valid: torch.Tensor = None,
    low_high=(0.10, 0.30),
    edge_dilate=1,
    min_region_px=9,
    stats_erosion_radius=2,
    # quality knobs
    min_grad_coverage: float = 0.70,
    # jump gate
    gap_abs_m: float = 0.30,
    gap_rel: float   = 0.10,
    use_gap_gate: bool = True,
    gap_space: str = "depth",           # NEW: "depth" | "disparity"
    # hysteresis growth limiter
    hyst_steps: int | None = None,      # NEW: bound growth; None = unlimited
    connectivity: str = "8",
    # fallback band split
    force_band_split: bool = False,     # NEW: add Otsu band barrier if True
    band_space: str = "disparity",      # NEW
    band_nbins: int = 128,              # NEW
    # sorting
    sort_by: Optional[str] = None,
    sort_desc: bool = True,
    scale = 1.0,
):
    assert depth.ndim == 4 and depth.shape[0] == 1 and depth.shape[1] == 1
    device, dtype = depth.device, depth.dtype
    _, _, H, W = depth.shape
    eps = 1e-6

    # 0) masks
    value_valid = (torch.isfinite(depth) & (depth > 0)).to(dtype)
    region_valid = (valid > 0.5).to(dtype) if valid is not None else value_valid.clone()
    kernel33 = torch.ones(3, 3, device=device, dtype=dtype)
    region_valid = KM.closing(region_valid, kernel33)

    # 1) disparity for gradients
    disparity = torch.zeros_like(depth)
    good_vals = (value_valid > 0.5)
    disparity[good_vals] = (1.0 / depth.clamp_min(1e-3)[good_vals]).to(dtype=disparity.dtype)

    # 2) masked sobel
    grad_raw, grad_reliable = _masked_sobel_grad(disparity, value_valid, min_grad_coverage=min_grad_coverage)

    # 3) robust normalization on reliable area
    vv = grad_raw[grad_reliable]
    if vv.numel() > 0:
        lo, hi = torch.quantile(vv.float(), torch.tensor([0.02, 0.98], device=device))
        grad_norm = ((grad_raw - lo) / (hi - lo + eps)).clamp(0, 1)
    else:
        grad_norm = torch.zeros_like(grad_raw)

    # 4) hysteresis inside region_valid (define max_hyst_iter here!)
    max_hyst_iter = int(H + W)
    edges_hyst = _hysteresis_from_grad(
        grad_norm=grad_norm,
        region_mask=region_valid,
        low=float(low_high[0]),
        high=float(low_high[1]),
        max_iter_cap=max_hyst_iter,
        max_steps=hyst_steps,   # can be None
    )

    # 5) jump barriers
    if use_gap_gate and (gap_abs_m > 0 or gap_rel > 0):
        gap_barriers = _depth_jump_barriers(
            depth_m=depth, value_mask=value_valid,
            gap_abs=float(gap_abs_m), gap_rel=float(gap_rel),
            use_diagonals=(connectivity == "8"),
            gap_space=gap_space,
        )
    else:
        gap_barriers = torch.zeros_like(edges_hyst)

    # 5b) optional band barrier inside valid region
    if force_band_split:
        inside = ((region_valid > 0.5) & (value_valid > 0.5)).to(edges_hyst.dtype)
        band_barriers = _band_barriers_by_otsu(depth, inside, nbins=band_nbins, space=band_space)
    else:
        band_barriers = torch.zeros_like(edges_hyst)

    # 6) union + optional thickening
    barriers = (edges_hyst > 0.5) | (gap_barriers > 0.5) | (band_barriers > 0.5) \
               | (region_valid < 0.5) | (value_valid < 0.5)
    if edge_dilate and edge_dilate > 1:
        k_dil = torch.ones(int(edge_dilate), int(edge_dilate), device=device, dtype=dtype)
        barriers = KM.dilation(barriers.to(dtype), k_dil) > 0.5
    if connectivity == "4" and (edge_dilate == 0 or edge_dilate == 1):
        k_boost = torch.ones(2, 2, device=device, dtype=dtype)
        barriers = KM.dilation(barriers.to(dtype), k_boost) > 0.5

    # 7) seeds away from barriers
    region_seed_mask = ((region_valid > 0.5) & (value_valid > 0.5) & (~barriers)).to(torch.uint8)

    # 8) connected components
    if connectivity == "8":
        labels = connected_components_8(region_seed_mask.to(depth.dtype))
    elif connectivity == "4":
        labels = _connected_components_4(region_seed_mask.to(depth.dtype), max_iter_cap=max_hyst_iter)
    else:
        raise ValueError("connectivity must be '8' or '4'.")

    # 9) drop tiny regions
    lbl = labels[0, 0]
    uniq, counts = torch.unique(lbl, return_counts=True)
    small = uniq[(uniq != 0) & (counts < int(min_region_px))]
    if small.numel():
        drop_mask = torch.zeros_like(lbl, dtype=torch.bool)
        for rid in small:
            drop_mask |= (lbl == rid)
        lbl = torch.where(drop_mask, torch.zeros_like(lbl), lbl)
    labels = lbl.unsqueeze(0).unsqueeze(0)

    # 10) ids
    region_ids = torch.unique(labels); region_ids = region_ids[region_ids != 0]

    # 11) stats on eroded core
    stats = {}
    depth2d = depth[0, 0]
    value_valid2d = (value_valid[0, 0] > 0.5)
    se = _disk_kernel(stats_erosion_radius, device, dtype) if stats_erosion_radius > 0 else None
    valid_area = (valid.sum() if valid is not None else region_valid.sum()).clamp_min(1).item()

    for rid in region_ids.tolist():
        rid = int(rid)
        m = (labels[0, 0] == rid)
        if se is not None:
            eroded = KM.erosion(m.to(dtype).unsqueeze(0).unsqueeze(0), se) > 0.5
            core = eroded[0, 0]
        else:
            core = m
        core = (core & value_valid2d)
        if core.sum() == 0:
            core = (m & value_valid2d)
        if core.sum() == 0:
            continue

        vals = (depth2d[core] / scale).float()
        stats[rid] = {
            "mean":  float(vals.mean()),
            "min":   float(vals.min()),
            "max":   float(vals.max()),
            "count": int(core.sum().item()),
            "area":  float(m.sum().item() / max(1.0, float(valid_area))),
        }

    # 12) optional sort/remap
    if sort_by in ("mean", "area") and len(stats) > 0:
        metrics = []
        for old_id, st in stats.items():
            metric = st.get(sort_by, 0.0)
            if isinstance(metric, (int, float)):
                metrics.append((float(metric), int(old_id)))
        if metrics:
            metrics.sort(key=lambda t: t[0], reverse=sort_desc)
            old_to_new = {old: i+1 for i, (_, old) in enumerate(metrics)}
            # include any missing ids at the end
            for oid in [int(i) for i in region_ids.tolist()]:
                if oid not in old_to_new:
                    old_to_new[oid] = len(old_to_new) + 1
            lbl = labels[0, 0]
            max_id = int(lbl.max().item())
            lut = torch.zeros(max_id + 1, device=device, dtype=lbl.dtype)
            for oid, nid in old_to_new.items():
                if 0 <= oid <= max_id: lut[oid] = nid
            lbl_new = lut[lbl.long()].to(torch.int32)
            labels = lbl_new.unsqueeze(0).unsqueeze(0)
            stats  = {old_to_new[k]: v for k, v in stats.items() if k in old_to_new}

    # 13) masks
    region_ids = torch.unique(labels); region_ids = region_ids[region_ids != 0]; region_ids = torch.sort(region_ids).values
    region_masks = [(labels == rid) for rid in region_ids]
    return labels.to(torch.int32), region_masks, stats


def _hysteresis_from_grad(
    grad_norm: torch.Tensor,   # [1,1,H,W] in [0,1]
    region_mask: torch.Tensor, # [1,1,H,W] {0,1}
    low: float,
    high: float,
    max_iter_cap: int,
    max_steps: int | None = None,   # NEW: hard cap on growth steps (in addition to max_iter_cap)
):
    """Propagate strong through weak inside region_mask until convergence."""
    strong = (grad_norm >= high) & (region_mask > 0.5)
    weak   = (grad_norm >= low)  & (region_mask > 0.5)

    edges = strong.clone()
    k3 = torch.ones((3, 3), device=edges.device, dtype=grad_norm.dtype)
    it = 0
    while True:
        it += 1
        grown = KM.dilation(edges.to(grad_norm.dtype), k3) > 0.5
        edges_next = (edges | (grown & weak))
        if torch.equal(edges_next, edges):           # converged
            break
        if it >= max_iter_cap:                       # global cap
            edges = edges_next
            break
        if (max_steps is not None) and (it >= max_steps):   # NEW: user cap
            edges = edges_next
            break
        edges = edges_next
    return edges.to(grad_norm.dtype)

def _depth_jump_barriers(
    depth_m: torch.Tensor,     # [1,1,H,W]
    value_mask: torch.Tensor,  # [1,1,H,W]
    gap_abs: float,
    gap_rel: float,
    use_diagonals: bool = False,
    gap_space: str = "depth",  # "depth" | "disparity"
):
    """Mark 4/8-neighbor pairs whose difference exceeds abs+rel threshold (in depth or disparity)."""
    assert gap_space in ("depth", "disparity")
    vm = (value_mask > 0.5)

    if gap_space == "depth":
        s = depth_m
    else:
        s = torch.zeros_like(depth_m)
        good = vm & torch.isfinite(depth_m) & (depth_m > 1e-6)
        s[good] = 1.0 / depth_m.clamp_min(1e-6)[good]

    neighbor_dirs = [(0,-1),(0,1),(-1,0),(1,0)]
    if use_diagonals:
        neighbor_dirs += [(-1,-1),(1,-1),(-1,1),(1,1)]

    barrier = torch.zeros_like(s, dtype=torch.bool)
    for dx, dy in neighbor_dirs:
        s_nb  = _shift2d(s, dx, dy)
        vm_nb = _shift2d(vm.to(s.dtype), dx, dy) > 0.5
        both  = vm & vm_nb
        diff  = (s - s_nb).abs()
        thr   = gap_abs + gap_rel * torch.minimum(s, s_nb)
        cut   = both & torch.isfinite(diff) & (diff > thr)
        barrier |= cut
        barrier |= _shift2d(cut, -dx, -dy)

    return barrier.to(s.dtype)

def _band_barriers_by_otsu(
    depth_m: torch.Tensor,     # [1,1,H,W]
    inside_mask: torch.Tensor, # [1,1,H,W] {0,1}
    nbins: int = 128,
    space: str = "disparity",  # "depth" | "disparity"
):
    """Create a 1px barrier along 4-N band label changes after Otsu thresholding in (1/z) or z."""
    mask = (inside_mask > 0.5)
    if space == "disparity":
        s = torch.zeros_like(depth_m)
        good = mask & torch.isfinite(depth_m) & (depth_m > 1e-6)
        s[good] = 1.0 / depth_m.clamp_min(1e-6)[good]
    else:
        s = depth_m

    vals = s[mask]
    if vals.numel() < 32:
        return torch.zeros_like(depth_m, dtype=torch.uint8)

    vmin = torch.quantile(vals.float(), 0.01)
    vmax = torch.quantile(vals.float(), 0.99)
    if not torch.isfinite(vmin) or not torch.isfinite(vmax) or (vmax - vmin) < 1e-9:
        return torch.zeros_like(depth_m, dtype=torch.uint8)

    vv   = vals.clamp(vmin, vmax)
    hist = torch.histc(vv.float(), bins=nbins, min=float(vmin), max=float(vmax))
    edges = torch.linspace(float(vmin), float(vmax), nbins+1, device=vv.device)
    mids  = 0.5*(edges[:-1]+edges[1:])
    p = hist / hist.sum().clamp_min(1)
    omega = torch.cumsum(p, 0)
    mu    = torch.cumsum(p * mids, 0)
    mu_t  = (p * mids).sum()
    sigma_b2 = (mu_t*omega - mu)**2 / (omega*(1.0-omega)).clamp_min(1e-12)
    sigma_b2[~torch.isfinite(sigma_b2)] = -1
    thr = float(mids[int(torch.argmax(sigma_b2))])

    band = (s >= thr).to(torch.uint8) * mask.to(torch.uint8)

    # 4-N band-change barrier
    def neq(a,b): return (a != b) & (mask > 0.5)
    barrier = torch.zeros_like(band, dtype=torch.bool)
    for dx, dy in [(0,-1),(0,1),(-1,0),(1,0)]:
        band_nb = _shift2d(band, dx, dy)
        barrier |= neq(band, band_nb)
    return barrier.to(torch.uint8)


# -------------------------------
# Visualizer 
# -------------------------------
def to_hw_numpy(x):
    """Accepts torch.Tensor or np.ndarray in shape [H,W] or [1,1,H,W] and returns [H,W] np.ndarray."""
    if isinstance(x, torch.Tensor):
        x = x.float().detach().cpu().numpy()
    x = np.asarray(x)
    if x.ndim == 4 and x.shape[0] == 1 and x.shape[1] == 1:
        x = x[0, 0]
    elif x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2:
        raise ValueError("Expected [H,W] or [1,1,H,W].")
    return x

def masks_to_label_image(mask_list):
    """Converts a list of boolean masks [H,W] into a single integer label image [H,W]."""
    if len(mask_list) == 0:
        raise ValueError("mask_list is empty.")
    label_image = np.zeros_like(to_hw_numpy(mask_list[0]), dtype=np.int32)
    for idx, mask in enumerate(mask_list, start=1):
        m = to_hw_numpy(mask).astype(bool)
        label_image[m] = idx
    return label_image

def visualize_depth_regions(
    depth_map,
    label_image=None,
    region_masks=None,          # optional list of boolean masks [H,W]
    region_stats=None,          # {label_id: {"mean","min","max","count"}}
    valid_mask=None,
    depth_unit="m",
    region_alpha=0.65,
    colormap_name="tab20",
    title="Depth segmentation (colors) + per-region stats)",
    show_now=True,
    axes=None,
    # aliases
    unit=None,
    alpha=None,
    # style
    outline=True,
    outline_width=0.6,
    outline_alpha=0.9,
    outline_color="k",
    small_markers=True,         # draw a dot at centroid to reveal tiny regions
    palette=None,               # optional list of RGB tuples; overrides colormap

    # NEW: label readability controls
    place_labels_outside=True,  # put label outside cluster w/ arrow
    label_offset_px=42,         # how far to push labels from centroid
    min_label_separation=26,    # push labels apart if they collide
    draw_leader=True,           # arrow from text box -> region centroid
    label_box=True,             # white bbox behind text
    box_alpha=0.9,
    fontsize=8,
):
    """
    - Up to ~3 regions that sit near each other: labels are placed outside the
      cluster with leader lines and won't overlap.
    - First three colors are *fixed*: orange, green, blue , and their names are
      appended to the label text: e.g. "2 (orange): μ=..."
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import cm, patheffects

    if unit is not None:  depth_unit = unit
    if alpha is not None: region_alpha = alpha

    def _to_hw(x):
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        if x.ndim == 4 and x.shape[:2] == (1, 1):
            x = x[0, 0]
        return x
    depth_map = depth_map.float()
    depth_hw = _to_hw(depth_map).astype(np.float32)

    # labels or masks --> labels
    if label_image is None and region_masks is None:
        raise ValueError("Provide either label_image or region_masks.")
    if label_image is None:
        lab = np.zeros_like(_to_hw(region_masks[0]), dtype=np.int32)
        for i, m in enumerate(region_masks, start=1):
            lab[_to_hw(m).astype(bool)] = i
        label_image = lab
    else:
        label_image = np.ascontiguousarray(_to_hw(label_image)).astype(np.int32)

    # valid background
    if valid_mask is not None:
        valid_mask = _to_hw(valid_mask).astype(bool)
    else:
        valid_mask = np.isfinite(depth_hw) & (depth_hw > 0)

    vv = depth_hw[valid_mask & np.isfinite(depth_hw)]
    if vv.size:
        lo, hi = np.percentile(vv, [2, 98]).tolist()
        bg = np.clip((depth_hw - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        bg = np.zeros_like(depth_hw)

    # region ids
    region_ids = [int(rid) for rid in np.unique(label_image) if rid != 0]
    n = len(region_ids)

    # --- palette & color names ----------------------------------------------
    # First three are fixed (as requested): ORANGE, GREEN, BLUE
    fixed3 = [
        (0.95, 0.35, 0.10),  # orange
        (0.15, 0.80, 0.35),  # green
        (0.20, 0.60, 1.00),  # blue
    ]
    fixed3_names = ["orange", "green", "blue"]

    if palette is None:
        if n <= 10:
            # extend beyond the first 3 with your previous set
            base = [
                (0.90, 0.10, 0.50),  # magenta-ish
                (0.50, 0.45, 0.95),  # purple
                (0.85, 0.70, 0.15),  # mustard
                (0.10, 0.80, 0.85),  # teal
                (0.75, 0.55, 0.35),  # brown
            ]
            palette = fixed3 + base
        else:
            cmap = cm.get_cmap(colormap_name, max(n, 3))
            palette = fixed3 + [cmap(i % cmap.N)[:3] for i in range(n)]
    else:
        # if a custom palette provided, still force the first 3 colors
        palette = list(palette)
        for i, c in enumerate(fixed3[:min(3, len(palette))]):
            palette[i] = c

    # color-name lookup 
    color_names = {region_ids[i]: fixed3_names[i] for i in range(min(3, n))}

    # composing RGBA overlay from labels
    h, w = label_image.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for i, rid in enumerate(region_ids):
        mask = (label_image == rid)
        if not mask.any():
            continue
        color = np.array(palette[i % len(palette)], dtype=np.float32)
        rgba[mask, :3] = color
        rgba[mask,  3] = region_alpha

    # figure/axes
    if axes is None:
        plt.ion()
        fig, axes = plt.subplots(figsize=(8, 6), constrained_layout=True)
    else:
        fig = axes.figure

    # drawing background + fills
    axes.imshow(bg, cmap="gray", interpolation="nearest", zorder=1)
    axes.imshow(rgba, interpolation="nearest", zorder=2)

    # thin vector outlines
    if outline and n > 0:
        max_id = int(label_image.max())
        levels = np.arange(0.5, max_id + 0.5, 1.0)
        axes.contour(
            label_image,
            levels=levels,
            colors=outline_color,
            linewidths=outline_width,
            alpha=outline_alpha,
            antialiased=False,
            zorder=3,
        )

    # tiny region dots
    if small_markers and n > 0:
        for i, rid in enumerate(region_ids):
            ys, xs = np.nonzero(label_image == rid)
            if ys.size == 0:
                continue
            cy, cx = ys.mean(), xs.mean()
            axes.plot([cx], [cy], marker='o', markersize=3.0,
                      color=palette[i % len(palette)], zorder=4)

    axes.set_axis_off()
    axes.set_title(title)

    # --- label placement ---------------------------------------------
    if region_stats and n > 0:
        # centroids
        cents = []
        for rid in region_ids:
            ys, xs = np.nonzero(label_image == rid)
            if ys.size == 0:
                cents.append((None, None))
            else:
                cents.append((float(xs.mean()), float(ys.mean())))  # (cx, cy)

        # cluster center
        valid_c = np.array([(cx, cy) for (cx, cy) in cents if cx is not None], dtype=float)
        cluster_cx, cluster_cy = valid_c.mean(axis=0) if len(valid_c) else (w/2, h/2)

        # initial positions: pushing away from cluster center
        label_pos = []
        for (cx, cy) in cents:
            if cx is None:
                label_pos.append((None, None))
                continue
            vx, vy = cx - cluster_cx, cy - cluster_cy
            norm = (vx**2 + vy**2)**0.5
            if norm < 1e-3:
                # nearly identical centroids --> giving each a different direction
                # (left-up, right-up, down)
                dirs = [(-1, -0.7), (1, -0.7), (0.0, 1.0)]
                idx = len(label_pos) % len(dirs)
                vx, vy = dirs[idx]
                norm = (vx**2 + vy**2)**0.5
            vx, vy = vx / norm, vy / norm
            label_pos.append((cx + vx * label_offset_px, cy + vy * label_offset_px))

        # simple repulsion so text boxes don't collide (greedy)
        def push_apart(P, iters=80, k=min_label_separation):
            P = np.array(P, float)
            for _ in range(iters):
                moved = False
                for i in range(len(P)):
                    if np.isnan(P[i]).any(): 
                        continue
                    for j in range(i+1, len(P)):
                        if np.isnan(P[j]).any(): 
                            continue
                        dx, dy = P[j] - P[i]
                        d2 = dx*dx + dy*dy
                        if d2 == 0:
                            dx, dy = 1.0, 0.0
                            d2 = 1.0
                        d = d2**0.5
                        if d < k:
                            # pushing them away from each other
                            s = (k - d) * 0.5
                            ux, uy = dx / d, dy / d
                            P[i] -= s * np.array([ux, uy])
                            P[j] += s * np.array([ux, uy])
                            moved = True
                if not moved:
                    break
            return [tuple(p) if not np.isnan(p).any() else (None, None) for p in P]

        if place_labels_outside and n <= 6:
            label_pos = push_apart(label_pos)

        # drawing labels
        outline_fx = [patheffects.withStroke(linewidth=2.5, foreground="white", alpha=0.95)]
        for i, rid in enumerate(region_ids):
            cx, cy = cents[i]
            if cx is None: 
                continue
            st = region_stats.get(int(rid))
            if st is None:
                continue

            # text string with color name (first three only)
            cname = color_names.get(rid)
            prefix = f"{rid} ({cname})" if cname else f"{rid}"
            # DETAILED
            txt = (
                f"{prefix}: μ={st['mean']:.3g}{depth_unit}\n"
                f"[{st['min']:.3g}, {st['max']:.3g}]"
            )
            # # COMPACT
            # txt = (
            #     f"{st['mean']:.3g}{depth_unit}"
            # )
            # target position and leader/box styling
            if place_labels_outside:
                tx, ty = label_pos[i]
            else:
                tx, ty = cx, cy

            bbox = None
            if label_box:
                bbox = dict(
                    boxstyle="round,pad=0.05",
                    fc="white", ec=palette[i % len(palette)],
                    lw=0.8, alpha=box_alpha
                )

            if draw_leader and place_labels_outside:
                axes.annotate(
                    txt,
                    xy=(cx, cy),
                    xytext=(tx, ty),
                    textcoords="data",
                    ha="center", va="center",
                    fontsize=fontsize, color="black",
                    bbox=bbox,
                    path_effects=outline_fx,
                    arrowprops=dict(
                        arrowstyle="-", lw=1.0,
                        color=palette[i % len(palette)],
                        shrinkA=0, shrinkB=6, alpha=0.9
                    ),
                    zorder=6,
                )
            else:
                axes.text(
                    tx, ty, txt,
                    ha="center", va="center",
                    fontsize=fontsize, color="black",
                    bbox=bbox, path_effects=outline_fx, zorder=6
                )

    if show_now:
        plt.show(block=False)
        plt.pause(0.01)

    u, c = np.unique(label_image, return_counts=True)
    print({int(k): int(v) for k, v in zip(u, c)})

    return fig, axes
