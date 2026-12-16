import torch
import torch.nn.functional as F
import kornia.morphology as KM
import numpy as np

def robust_depth_stats(depth_map_tensor, mask_bool_tensor, trim=0.05):
        """
        Robust mean/std of depth within trimmed mask.
        NOTE: filters invalid depth (non-finite or <= 0) before computing stats.
        """
        unvalid_return = stats = {
            "mean":  float('nan'),
            "madsig": float('nan'),
            "count": 0,
            "valid": False,
            "sigma":  float('nan'),
            "spread":  float('nan'),
            "min":   float('nan'),
            "max":    float('nan'),
            "q25":    float('nan'),
            "q75":    float('nan'),
        }
        d = depth_map_tensor[mask_bool_tensor].float().view(-1)
        if d.numel() == 0:
            return unvalid_return

        # keeping only valid depth values (finite and > 0)
        valid = torch.isfinite(d) & (d > 0)
        if not valid.any():
            return unvalid_return

        d = d[valid]
        if d.numel() == 0:
            return unvalid_return

        d_sorted, _ = torch.sort(d)
        n = d_sorted.numel()
        k = int(np.max([1,int(n * trim)]))
        core = d_sorted[k:-k] if 2*k < n else d_sorted

        if core.numel() == 0:
            return unvalid_return

        mean = core.mean()
        med  = core.median()
        mad  = (core - med).abs().median()
        madsig = 1.4826 * mad  

        q25 = core.quantile(0.25)
        q75 = core.quantile(0.75)
        min = core.quantile(0.01)
        max = core.quantile(0.98)
        spread = max - min
        sigma = q75 - q25

        n_core = int(core.numel())

        stats = {
            "mean":  float(mean.item()),
            "madsig": float(madsig.item()),
            "sigma": float(sigma.item()),
            "spread":  float(spread.item()),
            "min":   float(min.item()),
            "max":   float(max.item()),
            "q25":   float(q25.item()),
            "q75":   float(q75.item()),
            "count": n_core,      
            "valid": True, 
        }

        return stats

def _as_bool_11HW(x: torch.Tensor) -> torch.Tensor:
    # expecting [1,1,H,W] boolean/0-1; expanding if [H,W]
    if x.ndim == 2:
        x = x[None, None]
    if x.ndim == 3:
        x = x[None]
    return (x > 0.5).to(torch.bool)

def _morph_edge(mask_bool: torch.Tensor, r: int = 1) -> torch.Tensor:
    # mask & ~erode(mask) : 1-px-ish inner edge
    k = torch.ones((2*r+1, 2*r+1), device=mask_bool.device, dtype=mask_bool.dtype)
    er = KM.erosion(mask_bool.to(torch.float32), k) > 0.5
    return mask_bool & (~er)

def _frontier_rings(maskA: torch.Tensor,
                    maskB: torch.Tensor,
                    ring_inner: int = 1,
                    touch_r: int = 1):
    """
    Build thin rings *inside* each mask right at their touching frontier.
    Returns ringA, ringB, frontierA, frontierB; all [1,1,H,W] bool.
    """
    A = _as_bool_11HW(maskA)
    B = _as_bool_11HW(maskB)
    k_touch = torch.ones((2*touch_r+1, 2*touch_r+1), device=A.device, dtype=A.dtype)

    # inner edges
    edgeA = _morph_edge(A, r=ring_inner)
    edgeB = _morph_edge(B, r=ring_inner)

    # “frontier = edge of A that is touching B (or vice-versa)”
    touchB = KM.dilation(B.to(torch.float32), k_touch) > 0.5
    touchA = KM.dilation(A.to(torch.float32), k_touch) > 0.5
    frontierA = edgeA & touchB
    frontierB = edgeB & touchA

    # thin rings just inside the masks near the frontier (grow frontier 1px, then AND with mask)
    k1 = torch.ones((3,3), device=A.device, dtype=A.dtype)
    ringA = (KM.dilation(frontierA.to(torch.float32), k1) > 0.5) & A
    ringB = (KM.dilation(frontierB.to(torch.float32), k1) > 0.5) & B

    return ringA, ringB, frontierA, frontierB

def _masked_median_std(depth_11HW: torch.Tensor, mask_11HW: torch.Tensor, scale: float = 1.0):
    """Return (median, robust_std) on VALID pixels inside mask, normalized by scale."""
    depth = depth_11HW
    valid = (torch.isfinite(depth) & (depth > 0))
    m = _as_bool_11HW(mask_11HW) & valid
    vals = depth[m]
    if vals.numel() == 0:
        return None, None, 0
    v = (vals.float() / float(scale)).contiguous()
    # robust median + MAD->std
    med = v.median().values
    mad = (v - med).abs().median().values
    rob_std = 1.4826 * mad
    return float(med), float(rob_std), int(vals.numel())

def _grad_on_frontier(depth_11HW: torch.Tensor,
                      frontier_bool_11HW: torch.Tensor,
                      grad_q: float = 0.75):
    """
    Gradient magnitude (Sobel on disparity) sampled on the frontier. Returns q-quantile.
    """
    d = depth_11HW
    device = d.device
    dtype  = torch.float32
    # disparity (fp32) only where depth valid
    valid = (torch.isfinite(d) & (d > 0))
    disp = torch.zeros_like(d, dtype=dtype)
    disp[valid] = (1.0 / d.clamp_min(1e-3))[valid]
    # Sobel
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], device=device, dtype=dtype).view(1,1,3,3)
    ky = torch.tensor([[1,2, 1],[0,0, 0],[-1,-2,-1]], device=device, dtype=dtype).view(1,1,3,3)
    gx = F.conv2d(disp, kx, padding=1)
    gy = F.conv2d(disp, ky, padding=1)
    g  = torch.sqrt(gx*gx + gy*gy)
    m  = _as_bool_11HW(frontier_bool_11HW) & valid
    if m.sum() == 0:
        return None
    qv = torch.quantile(g[m].float(), torch.tensor(grad_q, device=device))
    return float(qv)

def classify_front_back_by_frontier(
    depth_11HW: torch.Tensor,
    maskA_11HW: torch.Tensor,
    maskB_11HW: torch.Tensor,
    valid_11HW: torch.Tensor,
    scale_z: float,
    meas_rz_A: float = None,
    meas_rz_B: float = None,
    grad_min: float = 0.02, # in disparity space
    ring_inner: int = 1,
    touch_r: int = 1,
    min_px: int = 8,
    z_sigma_mult: float = 2.0,  # confidence gate vs pooled sigma
):
    ringA, ringB, frontierA, frontierB = _frontier_rings(maskA_11HW, maskB_11HW, ring_inner, touch_r)
    # restricting rings to 'valid'
    ringA = ringA & (valid_11HW > 0.5)
    ringB = ringB & (valid_11HW > 0.5)

    zA, sA, nA = _masked_median_std(depth_11HW, ringA, scale=scale_z)
    zB, sB, nB = _masked_median_std(depth_11HW, ringB, scale=scale_z)

    if nA < min_px or nB < min_px or zA is None or zB is None:
        return None, None, 0.0, dict(reason="insufficient_support", nA=nA, nB=nB)

    # pooled sigma using measurement rz when available
    if meas_rz_A is not None: sA = max(sA or 0.0, float(meas_rz_A))
    if meas_rz_B is not None: sB = max(sB or 0.0, float(meas_rz_B))
    pooled = max(1e-6, (sA**2 + sB**2) ** 0.5)

    # optional frontier strength
    gA = _grad_on_frontier(depth_11HW, frontierA, grad_q=0.75)
    gB = _grad_on_frontier(depth_11HW, frontierB, grad_q=0.75)
    g = 0.0 if (gA is None and gB is None) else max(gA or 0.0, gB or 0.0)

    dz = zB - zA     # >0 => A is closer (front)
    abs_dz = abs(dz)

    if g < grad_min:
        return None, None, 0.0, dict(reason="weak_frontier", grad=g, dz=dz, pooled_sigma=pooled)

    if abs_dz < z_sigma_mult * pooled:
        return None, None, abs_dz / pooled, dict(reason="dz_too_small", grad=g, dz=dz, pooled_sigma=pooled)

    if dz > 0:
        front, back = "A", "B"
    else:
        front, back = "B", "A"

    # confidence could mix normalized jump and gradient
    conf = min(1.0, (abs_dz / (z_sigma_mult * pooled)) * 0.7 + min(1.0, g / max(1e-3, grad_min)) * 0.3)
    return front, back, conf, dict(grad=g, dz=dz, pooled_sigma=pooled, nA=nA, nB=nB)

def carve_back_along_frontier(back_mask_11HW: torch.Tensor,
                              front_mask_11HW: torch.Tensor,
                              soften_px: int = 1):
    """
    Remove overlap and a 1 to 2 px band from the back where it touches the front.
    """
    A = _as_bool_11HW(front_mask_11HW)
    B = _as_bool_11HW(back_mask_11HW)
    k = torch.ones((2*max(1, soften_px)+1, 2*max(1, soften_px)+1), device=B.device, dtype=B.dtype)

    overlap = A & B
    touchB  = KM.dilation(A.to(torch.float32), k) > 0.5
    frontierB = _morph_edge(B, r=1) & touchB

    B_new = B & (~overlap) & (~KM.dilation(frontierB.to(torch.float32), torch.ones((3,3), device=B.device)) > 0.5)
    return B_new
