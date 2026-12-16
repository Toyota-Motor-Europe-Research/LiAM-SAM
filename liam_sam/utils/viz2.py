

import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch.nn.functional as F

def _ensure_nonblocking_plots():
    import os, matplotlib as mpl
    try:
        # setting mpl backend if not set
        if "MPLBACKEND" not in os.environ:
            mpl.use("WebAgg", force=True)
    except Exception:
        pass
    try:
        import tornado.platform.asyncio as tpa
        tpa.AsyncIOMainLoop().install()
    except Exception:
        pass
    import matplotlib.pyplot as plt
    plt.ion()
    if not getattr(plt.show, "_patched_nonblock", False):
        _orig = plt.show
        def _show(*a, **k):
            k.setdefault("block", False)
            return _orig(*a, **k)
        _show._patched_nonblock = True
        plt.show = _show

# _ensure_nonblocking_plots()  


def _ensure_dir(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def _save_fig(fig, save_dir: str, filename: str, dpi: int = 120, close: bool = True):
    _ensure_dir(save_dir)
    out_path = os.path.join(save_dir, filename)
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
    if close:
        plt.close(fig)
    return out_path


def _to_np_bool(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(bool)
    return np.asarray(x, dtype=bool)

def _depth_to_img(depth_1x1hw):
    d = depth_1x1hw.detach().cpu().numpy()[0,0]
    m = np.isfinite(d) & (d > 0)
    if not m.any():
        return np.zeros_like(d, dtype=np.float32)
    p1, p99 = np.percentile(d[m], [1, 99])
    dn = (d - p1) / (p99 - p1 + 1e-9)
    return np.clip(dn, 0, 1)


def _overlay_mask(ax, base_img, mask_bool, alpha=0.35, color=(1.0, 0.0, 0.0), draw_base=False,draw_edge=True):
    # drawing base
    if draw_base and base_img is not None:
        ax.imshow(base_img, cmap='gray', interpolation='nearest')

    mb = _to_np_bool(mask_bool)
    if mb.ndim == 4:
        mb = mb[0, 0]
    if mb.any():
        overlay = np.zeros((*mb.shape, 4), dtype=np.float32)
        overlay[mb, :3] = color
        overlay[mb, 3]  = alpha
        ax.imshow(overlay, interpolation='nearest')
        # edge outline
        if draw_edge:
            try:
                from scipy import ndimage as ndi
                edge = mb ^ ndi.binary_erosion(mb, iterations=1)
                ax.imshow(np.where(edge, 1.0, np.nan),
                        cmap=ListedColormap([color]),
                        interpolation='nearest')
            except Exception:
                pass

def _vis_pair_masks_fixed(
    depth_map,
    mask_blue,
    mask_red,
    title=None,
    show_now=False,           # default False since we’re file-saving
    save_dir=None,            # e.g. "debug/viz"
    filename=None,            # e.g. f"pair_f{frame_idx:05d}_{blue_id}_{red_id}.png"
    dpi=140,
):
    """
    Always draws the first mask in BLUE, the second in RED. Overlap is YELLOW.
    If save_dir is provided, saves PNG and returns its path; else returns fig.
    """
    base = _depth_to_img(depth_map.float())
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    axs[0].imshow(base, cmap='gray', interpolation='nearest')
    axs[1].imshow(base, cmap='gray', interpolation='nearest')

    # panel 1: overlay (blue vs red)
    _overlay_mask(axs[0], base, mask_blue, color=(0.20, 0.60, 1.00))
    _overlay_mask(axs[0], base, mask_red,  color=(0.95, 0.20, 0.20))
    axs[0].set_title('overlay (BLUE left arg, RED right arg)'); axs[0].axis('off')

    
    # union
    b = _to_np_bool(mask_blue); r = _to_np_bool(mask_red)
    if b.ndim == 4: b = b[0,0]
    if r.ndim == 4: r = r[0,0]
    union = (b | r)[None,None]
    _overlay_mask(axs[1], base, union, color=(0.75, 0.75, 0.00))
    axs[1].set_title('union'); axs[1].axis('off')

    # overlap (yellow)
    overlap = (b & r)[None,None]
    ax2 = axs[2]
    ax2.imshow(base, cmap='gray', interpolation='nearest')
    ov = _to_np_bool(overlap)
    if ov.ndim == 4: ov = ov[0,0]
    if ov.any():
        over = np.zeros((*ov.shape, 4), dtype=np.float32)
        over[ov, :3] = (1.0, 1.0, 0.0)
        over[ov, 3]  = 0.55
        ax2.imshow(over, interpolation='nearest')
    ax2.set_title('overlap (YELLOW)'); ax2.axis('off')

    if title: fig.suptitle(title)

    if save_dir:
        if not filename:
            filename = "pair.png"
        return _save_fig(fig, save_dir, filename, dpi=dpi, close=True)

    if show_now:
        plt.show(block=False)
    return fig



def _vis_pair_masks(depth_map, mask_i, mask_j, title=None, show_now=True):
    base = _depth_to_img(depth_map.float())
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    _overlay_mask(axs[0], base, mask_i, color=(0.9, 0.2, 0.2))
    _overlay_mask(axs[0], base, mask_j, color=(0.2, 0.6, 1.0))
    axs[0].set_title('pair overlay (i=red, j=blue)'); axs[0].axis('off')

    # union
    ui = _to_np_bool(mask_i); uj = _to_np_bool(mask_j)
    if ui.ndim == 4: ui = ui[0,0]
    if uj.ndim == 4: uj = uj[0,0]
    union = (ui | uj)[None,None]
    _overlay_mask(axs[1], base, union, color=(0.7, 0.7, 0.0))
    axs[1].set_title('union'); axs[1].axis('off')

    # overlap
    overlap = (ui & uj)[None,None]
    _overlay_mask(axs[2], base, overlap, color=(0.0, 0.0, 0.0))
    axs[2].set_title('overlap'); axs[2].axis('off')

    if title: fig.suptitle(title)
    if show_now: plt.show()
    return fig

def _vis_pair_masks_fixed_img(
    img,
    mask_blue,
    mask_red,
    title=None,
    show_now=False,           # default False since we’re file-saving
    save_dir=None,            # e.g. "debug/vis"
    filename=None,            # e.g. f"pairRGB_f{frame_idx:05d}_{blue_id}_{red_id}.png"
    denorm_mu = (0.485, 0.456, 0.406),
    denorm_sig = (0.229, 0.224, 0.225),
    dpi=340,
    frame_idx = "",
    i = "",
    j = "",
    resize_to_im = True,
):
    """
    Always draws the first mask in BLUE, the second in RED. Overlap is YELLOW.
    Background is the RGB image (expected in [0,1], CHW or HWC).
    If save_dir is provided, saves PNG and returns its path; else returns fig.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F

    # --- convert image --> uint8 HxWx3 (no resizing; assumes sizes already match masks) ---
    def _img_to_uint8(arr):
        if isinstance(arr, torch.Tensor):
            x = arr.detach().cpu()
            # Accept [1,3,H,W], [3,H,W], or [H,W,3]
            if x.ndim == 4 and x.shape[0] == 1:
                x = x[0]
            if x.ndim == 3 and x.shape[0] in (1, 3):  # CHW
                x = x.permute(1, 2, 0)
            x = (x.clamp(0, 1) * 255.0).to(torch.uint8).numpy()
            return x
        # numpy fallback
        x = np.asarray(arr)
        if x.dtype != np.uint8:
            x = np.clip(x, 0.0, 1.0)
            x = (x * 255.0).astype(np.uint8)
        return x

    img = img.float()
    if denorm_mu is not None:
        denorm_mu = torch.tensor(denorm_mu, dtype=torch.float32)[:, None, None]
        denorm_sig = torch.tensor(denorm_sig, dtype=torch.float32)[:, None, None]
        img *= denorm_sig.to(img.device)
        img += denorm_mu.to(img.device)
    if not resize_to_im:
        img =  F.interpolate(
                img.unsqueeze(1),
                size=(256,256),
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
        ).squeeze()
    else:
        mask_blue =  F.interpolate(
                mask_blue.float(),
                size=img.shape[-2:],
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
        ).squeeze() > 0 
        mask_red =  F.interpolate(
                mask_red.float(),
                size=img.shape[-2:],
                align_corners=False,
                mode="bilinear",
                antialias=True,  # use antialias for downsampling
        ).squeeze() > 0 
    base = _img_to_uint8(img)

    fig, axs = plt.subplots(1, 3, figsize=(30, 10))
    axs[0].imshow(base, interpolation='nearest')
    axs[1].imshow(base, interpolation='nearest')

    # panel 1: overlay (blue vs red)
    axs[0].set_title('overlay (BLUE left arg, RED right arg)'); axs[0].axis('off')

    # union
    b = _to_np_bool(mask_blue); r = _to_np_bool(mask_red)
    if b.ndim == 4: b = b[0,0]
    if r.ndim == 4: r = r[0,0]
    union = (b | r)[None, None]

    inter = (b & r)[None, None]
    axs[1].set_title('union'); axs[1].axis('off')

    # overlap (yellow)
    overlap = (b & r)[None, None]
    ax2 = axs[2]
    ax2.imshow(base, interpolation='nearest')
    ov = _to_np_bool(overlap)
    if ov.ndim == 4: ov = ov[0,0]
    if ov.any():
        over = np.zeros((*ov.shape, 4), dtype=np.float32)
        over[ov, :3] = (1.0, 1.0, 0.0)
        over[ov, 3]  = 0.55
        ax2.imshow(over, interpolation='nearest')
    ax2.set_title('overlap (YELLOW)'); ax2.axis('off')


    _overlay_mask(axs[0], base, mask_blue, color=(0.0, 0.4078, 0.2157), alpha=0.58) # green
    _overlay_mask(axs[0], base, mask_red,  color=(0.20, 0.60, 1.00), alpha=0.58)
    _overlay_mask(axs[0], base, inter,  color=(1, 0.784, 0.0 ), draw_edge=False, alpha=0.69) # R: 0.89093, G: 0.49419, B: 0.11584 

    # _overlay_mask(axs[0], base, mask_blue,   color=(0.20, 0.60, 1.00))
    # _overlay_mask(axs[0], base, mask_red,    color=(0.95, 0.20, 0.20))
    # _overlay_mask(axs[0], base, mask_green,  color=(0.20, 0.80, 0.20))
    # _overlay_mask(axs[0], base, mask_yellow, color=(1.00, 0.95, 0.20))


    _overlay_mask(axs[1], base, union, color=(0.75, 0.75, 0.00))

    if title:
        fig.suptitle(title)

    if save_dir:
        if not filename:
            filename = f"pair_rgb_{i}x{j}_{frame_idx}.png"
        return _save_fig(fig, save_dir, filename, dpi=dpi, close=True)

    if show_now:
        plt.show(block=False)
    return fig


def _vis_depth_regions(
    depth_map,
    depth_regions,
    valid_mask=None,
    title=None,
    show_now=False,          # default False for file-saving workflows
    save_dir=None,           # e.g. "debug/vis"
    filename=None,           # e.g. f"depth_regions_f{frame_idx:05d}.png"
    dpi=120,
):
    """
    Quick wrapper around visualize_depth_regions with a safe fallback.
    If save_dir is provided, saves PNG (returns its path); else returns fig.
    """
    labels, regs, stats = depth_regions
    try:
        from liam_sam.utils.geom import visualize_depth_regions as _viz_regs

        fig, ax = _viz_regs(
            depth_map     = depth_map.float(),
            label_image   = labels,
            region_stats  = stats,
            valid_mask    = valid_mask if valid_mask is not None
                                     else (torch.isfinite(depth_map) & (depth_map > 0)),
            depth_unit    = "m",
            colormap_name = "tab20",
            region_alpha  = 0.55,
            title         = title or "Depth regions",
            show_now      = show_now,
            axes          = None,
        )
    except Exception:
        # fallback
        base = _depth_to_img(depth_map.float())
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        ax.imshow(base, cmap='gray', interpolation='nearest')
        ax.set_title(title or "Depth regions")
        ax.axis('off')
        if show_now:
            plt.show(block=False)

    if save_dir:
        if filename is None:
            filename = "depth_regions.png"
        try:
            return _save_fig(fig, save_dir, filename, dpi=dpi, close=True)
        except NameError:
            # fallback 
            import os
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, filename)
            fig.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
            plt.close(fig)
            return out_path

    return fig


def _vis_region_allocation(
    depth_map,
    region_masks,
    allocation_dict,
    id_front,
    id_back,
    title=None,
    show_now=False,          # default False for file-saving workflows
    save_dir=None,           # e.g. "debug/vis"
    filename=None,           # e.g. f"alloc_f{frame_idx:05d}.png"
    dpi=120,
):
    """
    Paint allocated regions: green for front, magenta for back.
    allocation_dict: {obj_id: [region_mask_bool_tensor, ...], ...}
    Saves to disk if save_dir is provided (returns path); else returns fig.
    """
    base = _depth_to_img(depth_map.float())
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(base, cmap='gray', interpolation='nearest')

    H, W = base.shape
    overlay = np.zeros((H, W, 4), dtype=np.float32)

    # Pre-extract lists (may be missing)
    alloc_front = allocation_dict.get(id_front, []) or []
    alloc_back  = allocation_dict.get(id_back,  []) or []

    # Convert allocation lists to numpy bool once for cheap overlap checks
    alloc_front_np = []
    for m in alloc_front:
        mb = _to_np_bool(m)
        if mb.ndim == 4: mb = mb[0, 0]
        alloc_front_np.append(mb.astype(bool))

    alloc_back_np = []
    for m in alloc_back:
        mb = _to_np_bool(m)
        if mb.ndim == 4: mb = mb[0, 0]
        alloc_back_np.append(mb.astype(bool))

    # Color regions based on allocation overlap
    for rmask in region_masks:
        rm = _to_np_bool(rmask)
        if rm.ndim == 4: rm = rm[0, 0]
        rm = rm.astype(bool)
        if not rm.any():
            continue

        color = None
        # If this region overlaps any allocated-to-front mask --> GREEN
        if any((rf & rm).any() for rf in alloc_front_np):
            color = (0.0, 1.0, 0.0)   # front
        # Else if overlaps any allocated-to-back mask --> MAGENTA
        elif any((rb & rm).any() for rb in alloc_back_np):
            color = (1.0, 0.0, 1.0)   # back

        if color is not None:
            overlay[rm, :3] = color
            overlay[rm, 3]  = 0.35

    ax.imshow(overlay, interpolation='nearest')
    ax.set_title(title or "Region allocation")
    ax.axis('off')

    if show_now:
        plt.show(block=False)

    if save_dir:
        if filename is None:
            filename = "region_allocation.png"
        try:
            return _save_fig(fig, save_dir, filename, dpi=dpi, close=True)
        except NameError:
            import os
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, filename)
            fig.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
            plt.close(fig)
            return out_path

    return fig

def _mask_centroid_xy(mask_bool):
    m = _to_np_bool(mask_bool)
    if m.ndim == 4: m = m[0,0]
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    return float(xs.mean()), float(ys.mean())


from matplotlib.patches import Rectangle  #
def _vis_all_masks_overview(
    img,
    masks_list,
    obj_ids=None,
    title=None,
    show_now=False,           # default False
    resize_to_im=True,
    save_dir=None,            # e.g. "debug/vis"
    filename=None,            # e.g. f"overview_f{frame_idx:05d}.png"
    dpi=120,
    bboxes=None,              # NEW: optional boxes (list/np/tensor Nx4 or dict keyed by obj_ids)
):
    """
    One frame overview: RGB as background; each mask a distinct color from tab20.
    If `bboxes` is provided, draws each box using the same color as the mask.
      - If list/np/tensor: shape (N,4) aligned with masks_list order (x0,y0,x1,y1).
      - If dict and obj_ids provided: use bboxes[obj_ids[k]] for the k-th mask.
      - Boxes may be pixel coords or normalized [0..1]; normalized are auto-scaled.

    If save_dir is provided, saves PNG and returns its path; else returns fig.
    """
    # --- background to HxW ---
    base = img.float()
    if resize_to_im or len(masks_list) == 0:
        H, W = base.shape[-2:]
    else:
        H, W = masks_list[0].shape[-2:]
        base = F.interpolate(
            base, size=(H, W), align_corners=False, mode="bilinear", antialias=True
        )

    # Convert to uint8 HxWx3 correctly
    base_np = (base.clamp(0, 1) * 255.0).to(torch.uint8).permute(1, 2, 0).detach().cpu().numpy()

    fig, ax = plt.subplots(1, 1, figsize=(14.5, 11.5))
    ax.imshow(base_np, interpolation='nearest'); ax.axis('off')

    cmap = plt.get_cmap('tab20')

    def _color_for_index(k):
        # If we have IDs, we use them to choose colors so the same ID is always the same color
        if obj_ids is not None:
            oid = int(obj_ids[k])
            # IDs 1..20 -> colors 0..19; 21 -> 0 again, etc.
            idx = (oid - 1) % cmap.N
        else:
            # fallback: using position in the list
            idx = k % cmap.N
        # idx = 19-idx
        return cmap(idx)[:3]

    overlay = np.zeros((H, W, 4), dtype=np.float32)

    # --- rendering masks ---
    resized_masks_cache = []  # keeping resized ref for centroid & optional debug
    for k, m in enumerate(masks_list):
        if resize_to_im:
            m_res = F.interpolate(m.float(), size=(H, W), 
                                #   mode="nearest"
                                  mode="bilinear", antialias=True
                                  ) > 0
        else:
            m_res = (m > 0)
        resized_masks_cache.append(m_res)

        mb = _to_np_bool(m_res)
        if mb.ndim == 4: mb = mb[0,0]
        if not mb.any():
            continue
        color = _color_for_index(k)

        overlay[mb, :3] = color
        overlay[mb, 3]  = 0.40

    ax.imshow(overlay, interpolation='nearest')

    # --- annotating centroids ---
    if obj_ids is not None:
        for k, m_res in enumerate(resized_masks_cache):
            c = _mask_centroid_xy(m_res)
            if c is None:
                continue
            cx, cy = c
            ax.text(cx, cy, str(obj_ids[k]),
                    ha='center', va='center',
                    fontsize=14, weight='bold',
                    color='w', bbox=dict(boxstyle="round,pad=0.2", fc=(0,0,0,0.45), ec='none'))

    # --- drawing bboxes (same color per index) ---
    def _fetch_box_for_index(k):
        if bboxes is None:
            return None
        # dict keyed by obj_ids
        if isinstance(bboxes, dict):
            if obj_ids is None:
                return None
            bid = obj_ids[k]
            if bid in bboxes:
                return bboxes[bid]
            return None
        # list / numpy / tensor aligned with masks_list
        try:
            if len(bboxes) > k:
                return bboxes[k]
        except Exception:
            return None
        return None

    def _to_box_xyxy(box_like):
        if box_like is None:
            return None
        bx = box_like
        if isinstance(bx, torch.Tensor):
            bx = bx.detach().cpu().numpy()
        bx = np.asarray(bx).astype(np.float32).reshape(-1)
        if bx.size != 4:
            return None
        x0, y0, x1, y1 = bx.tolist()
        # sclaing normalized boxes
        if max(abs(x0), abs(x1)) <= 1.5 and max(abs(y0), abs(y1)) <= 1.5:
            x0 *= W; x1 *= W
            y0 *= H; y1 *= H
        # cliping to canvas
        x0, x1 = np.clip([x0, x1], 0, W - 1)
        y0, y1 = np.clip([y0, y1], 0, H - 1)
        # ensuring proper ordering
        if x1 < x0: x0, x1 = x1, x0
        if y1 < y0: y0, y1 = y1, y0
        return float(x0), float(y0), float(x1), float(y1)

    if bboxes is not None:
        for k in range(len(masks_list)):
            xyxy = _to_box_xyxy(_fetch_box_for_index(k))
            if xyxy is None:
                continue
            x0, y0, x1, y1 = xyxy
            color = _color_for_index(k)

            rect = Rectangle(
                (x0, y0),
                width=(x1 - x0),
                height=(y1 - y0),
                linewidth=1.8,
                edgecolor=color,
                facecolor='none'
            )
            ax.add_patch(rect)

    if title:
        ax.set_title(title)

    if save_dir:
        if not filename:
            filename = "overview.png"
        return _save_fig(fig, save_dir, filename, dpi=dpi, close=True)

    if show_now:
        plt.show(block=False)
    return fig
