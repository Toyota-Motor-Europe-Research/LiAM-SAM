
# ---------- sinks ----------
from __future__ import annotations
import os, time, threading
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non interactive --> not blocking
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image  # pillow

# -----------------------
# HTML gallery image sink
# -----------------------
import functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

_HTTP_SERVERS = []  # keeping refs so they don't get gc

def _start_http_server(root_dir: Path, host: str, port: int):
    """Serve the gallery folder non-bloquant in a background thread."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(root_dir))
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    _HTTP_SERVERS.append((httpd, t))  # keep alive
    print(f"[viz] HTML gallery serving at hingttp://{host}:{port}/  (root={root_dir})")
    return httpd, t

class HtmlGallerySink:
    """
    Very simple image sink that writes:
      <root>/
        index.html
        images/
          <tag>_s000123.png
          ...
    and appends entry cards to index.html.

    Contract with caller:
      - log_figure(tag, fig, step) must NOT close the figure.
      - log_image(tag, img, step) expects uint8 HxWx3.
    """

    def __init__(self, root_dir: str | Path, title: str = "Visual Log"):
        self.root_dir = Path(root_dir)
        self.img_dir = self.root_dir / "images"
        self.index_path = self.root_dir / "index.html"
        self.title = title
        self._lock = threading.Lock()

        self.img_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self._write_index_skeleton()

    def log_figure(self, tag, fig, step, dpi: int = 120):
        """Save matplotlib figure --> PNG and append a card."""
        tag_str = str(tag)
        fname = f"{_sanitize_tag(tag_str)}_s{int(step):06d}.png"
        out_path = self.img_dir / fname

        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        # DO NOT close here; wrapper will close once.

        self._append_card(tag_str, out_path, step)
        return str(out_path)

    def log_image(self, tag, img: np.ndarray, step):
        """Save uint8 HxWx3 image --> PNG and append a card."""
        tag_str = str(tag)
        fname = f"{_sanitize_tag(tag_str)}_s{int(step):06d}.png"
        out_path = self.img_dir / fname

        img = _ensure_uint8_rgb(img)
        Image.fromarray(img).save(out_path)

        self._append_card(tag_str, out_path, step)
        return str(out_path)

    # ------------- internals -------------
    def _write_index_skeleton(self):
        html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>{self.title}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 12px; background:#111; color:#eee; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); grid-gap: 12px; }}
    .card {{ background:#222; border-radius:12px; padding:10px; box-shadow: 0 1px 6px rgba(0,0,0,0.4); }}
    .meta {{ font-size:12px; color:#bbb; margin-bottom:6px; display:flex; gap:10px; flex-wrap:wrap; }}
    .meta .tag {{ color:#8ab4f8; }}
    img {{ width:100%; height:auto; border-radius:8px; display:block; background:#000; }}
    h1 {{ font-size: 20px; margin: 4px 0 12px 0; color:#fff; }}
    a {{ color:#8ab4f8; text-decoration:none; }}
  </style>
</head>
<body>
  <h1>{self.title}</h1>
  <div class="grid" id="grid">
  </div>
  <script>
    // keep most-recent items on top (we append at the end, then move it)
    function bumpLast() {{
      const grid = document.getElementById('grid');
      const last = grid.lastElementChild;
      if (last) grid.insertBefore(last, grid.firstChild);
    }}
  </script>
</body>
</html>
"""
        with self.index_path.open("w", encoding="utf-8") as f:
            f.write(html)

    def _append_card(self, tag: str, img_path: Path, step: int):
        rel = img_path.relative_to(self.root_dir).as_posix()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        card = (
            f'\n  <div class="card">'
            f'<div class="meta"><span class="tag">{_escape(tag)}</span>'
            f'<span class="step">step {int(step)}</span>'
            f'<span class="time">{ts}</span></div>'
            f'<img src="{rel}" loading="lazy"/></div>\n'
            f'  <script>bumpLast();</script>\n'
        )
        with self._lock:
            with self.index_path.open("a", encoding="utf-8") as f:
                f.write(card)

# ------------- helpers -------------
def _sanitize_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s)

def _escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;"))

def _ensure_uint8_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if arr.dtype in (np.float32, np.float64):
            arr = np.clip(arr, 0, 1) * 255.0
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr

# ------------- factory -------------
def make_viz_sinks(run_root="runs/liam_sam", tag="dbg", port: int | None = None,
                   host: str = "127.0.0.1", auto_serve: bool = True):
    """
    Returns (run_dir, writer, sinks) for compatibility with old TB setup.
    If `port` is provided, spins a tiny HTTP server in background to serve the gallery.
    """
    import socket
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    host_short  = socket.gethostname().split(".")[0]
    run_dir = Path(run_root) / f"{tag}-{host_short}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    sinks = [HtmlGallerySink(run_dir, title=f"{tag} @ {host_short} ({stamp})")]

    # local web server
    if port is not None and auto_serve:
        try:
            _start_http_server(run_dir, host, int(port))
        except OSError as e:
            print(f"[viz] HTTP server failed on {host}:{port} ({e}); "
                  f"open {run_dir/'index.html'} directly instead.")

    print(f"[viz] logging to: {run_dir}")
    return str(run_dir), None, sinks
