from __future__ import annotations
import os, re
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt

# ---- small utils ----
def _slug(s: str) -> str:
    s = re.sub(r"[^\w\-./]+", "_", s)
    return s.strip("._")[:128] or "fig"

def figure_to_uint8_rgb(fig) -> np.ndarray:
    """Render a Matplotlib figure to HxWx3 uint8 (RGB) without showing it."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[..., :3].copy()  # drop alpha

# ---- sinks (pluggable) ----
class ImageSink:
    """Interface: implement log_figure() and/or log_image()."""
    def log_figure(self, tag: str, fig, step: Optional[int] = None): ...
    def log_image(self, tag: str, img_uint8_hwc: np.ndarray, step: Optional[int] = None): ...

class FileSink(ImageSink):
    """Save PNGs to disk. Works under debugger, non-interactive."""
    def __init__(self, root: str | Path = "debug_viz", dpi: int = 110):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.dpi = int(dpi)

    def _path(self, tag: str, step: Optional[int]) -> Path:
        name = _slug(tag)
        if step is not None:
            name = f"{int(step):06d}_{name}"
        return self.root / f"{name}.png"

    def log_figure(self, tag: str, fig, step: Optional[int] = None):
        p = self._path(tag, step)
        fig.savefig(p, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return str(p)

    def log_image(self, tag: str, img_uint8_hwc: np.ndarray, step: Optional[int] = None):
        from PIL import Image
        p = self._path(tag, step)
        Image.fromarray(img_uint8_hwc).save(p)
        return str(p)

class TensorBoardSink(ImageSink):
    """Thin adapter around torch.utils.tensorboard.SummaryWriter."""
    def __init__(self, writer):
        self.writer = writer

    def log_figure(self, tag: str, fig, step: Optional[int] = None):
        # add_figure serializes a PNG snapshot of the figure
        self.writer.add_figure(tag, fig, global_step=step, close=True)

    def log_image(self, tag: str, img_uint8_hwc: np.ndarray, step: Optional[int] = None):
        self.writer.add_image(tag, img_uint8_hwc, global_step=step, dataformats="HWC")

# async wrapper (offload IO to a thread without touching image loading asyncio loop)
class AsyncSink(ImageSink):
    def __init__(self, sink: ImageSink, max_workers: int = 1):
        from concurrent.futures import ThreadPoolExecutor
        self.sink = sink
        self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def log_figure(self, tag: str, fig, step: Optional[int] = None):
        # capture a snapshot now, close fig immediately, send bytes in background
        img = figure_to_uint8_rgb(fig)
        plt.close(fig)
        return self.pool.submit(self.sink.log_image, tag, img, step)

    def log_image(self, tag: str, img_uint8_hwc: np.ndarray, step: Optional[int] = None):
        return self.pool.submit(self.sink.log_image, tag, img_uint8_hwc, step)


def log_figure(fig, tag: str, step: Optional[int], sinks: Sequence[ImageSink]):
    """Send an existing Matplotlib figure to all sinks.
       Contract: sinks.log_figure(tag, fig, step) must NOT close the figure.
       We close the figure once at the end.
    """
    out = []
    need_img = False
    for s in sinks:
        lf = getattr(s, "log_figure", None)
        if callable(lf):
            try:
                out.append(lf(tag, fig, step))
                continue
            except TypeError:
                # sink has a different signature --> fallback to image
                need_img = True
        else:
            need_img = True

    if need_img:
        img = figure_to_uint8_rgb(fig)
        for s in sinks:
            if not callable(getattr(s, "log_figure", None)):
                out.append(s.log_image(tag, img, step))

    # closing
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def log_image(img_uint8_hwc: np.ndarray, tag: str, step: Optional[int], sinks: Sequence[ImageSink]):
    out = []
    for s in sinks:
        out.append(s.log_image(tag, img_uint8_hwc, step))
    return out
