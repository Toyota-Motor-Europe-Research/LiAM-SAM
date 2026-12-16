"""Optional local UniK3D loading with explicit RGB units and native attention."""
from pathlib import Path
from types import MethodType
import json

import torch


def local_depth_path(value):
    """Require a local Hugging Face snapshot containing config and model weights."""
    if value is None or not str(value).strip():
        raise ValueError("Depth requires depth_model_path with local config.json and model.safetensors")
    path = Path(value).expanduser().resolve()
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing local depth model file: {path / name}")
    return path


def load_depth_config(path):
    """Validate the reviewed ViT-L constructor without optional model imports.

    UniK3D merges training, encoder and data options before constructing DINO.
    A local complete state must not trigger separate backbone initialization.
    """
    path = local_depth_path(path)
    config = json.loads((path / "config.json").read_text())
    if not isinstance(config, dict) or "config" in config:
        raise ValueError("Depth config must be an unwrapped UniK3D configuration")
    try:
        training, data = config["training"], config["data"]
        encoder = config["model"]["pixel_encoder"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Depth config requires training, data and model.pixel_encoder mappings") from exc
    if not all(isinstance(value, dict) for value in (training, data, encoder)):
        raise ValueError("Depth config requires training, data and model.pixel_encoder mappings")
    effective = {**training, **encoder, **data}
    if encoder.get("name") != "dinov2_vitl14":
        raise ValueError("This release supports the qualified UniK3D ViT-L encoder dinov2_vitl14")
    if "pretrained" not in encoder or encoder["pretrained"] is not None or effective.get("pretrained") is not None:
        raise ValueError("Local depth loading requires explicit encoder pretrained=null with no data override")
    return config


def prepare_depth_rgb(rgb):
    """Convert floating CHW/BCHW RGB in [0, 1] to float32 RGB in [0, 255].

    UniK3D applies its own division by 255 and ImageNet normalization. All
    tracker image loaders supply unit RGB. The input tensor is left unchanged.
    """
    if not isinstance(rgb, torch.Tensor):
        raise TypeError("RGB must be a torch.Tensor")
    if rgb.ndim not in {3, 4} or rgb.shape[-3] != 3 or not rgb.numel():
        raise ValueError("RGB must have nonempty CHW or BCHW shape with 3 channels")
    if not rgb.is_floating_point():
        raise TypeError("unit RGB must be floating point")
    if not bool(torch.isfinite(rgb).all()):
        raise ValueError("RGB contains nonfinite values")
    if bool((rgb < 0).any()) or bool((rgb > 1).any()):
        raise ValueError("unit RGB must be in [0, 1]")
    return rgb.to(dtype=torch.float32) * 255.0


class DepthInputAdapter(torch.nn.Module):
    """Adapt tracker unit RGB while retaining UniK3D's native normalization."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def infer(self, rgb, camera=None, rays=None, normalize=True):
        if normalize is not True:
            raise ValueError("The adapter requires UniK3D normalize=True")
        return self.model.infer(prepare_depth_rgb(rgb), camera=camera,
                                rays=rays, normalize=True)


def _sdpa_forward(self, x, attn_bias=None):
    if attn_bias is not None:
        raise ValueError("UniK3D SDPA inference requires dense tensors without attention bias")
    from unik3d.models.metadinov2.attention import Attention
    return Attention.forward(self, x)


def configure_depth_sdpa(model):
    """Use upstream dense SDPA on this model, preserving every parameter.

    Binding each DINO attention instance to the upstream fallback avoids
    process-wide xFormers flags and dependency-version-dependent execution.
    UniK3D's decoder already uses PyTorch scaled dot-product attention.
    """
    from unik3d.models.metadinov2.attention import MemEffAttention
    count = 0
    for module in model.modules():
        if isinstance(module, MemEffAttention):
            module.forward = MethodType(_sdpa_forward, module)
            count += 1
    if not count:
        raise ValueError("Unsupported UniK3D encoder: no DINO attention modules found")
    return count


def load_depth_model(path):
    """Load a strict local UniK3D state on CPU; caller chooses the tracker device.

    UniK3D remains an optional import. This function never downloads weights.
    Its model snapshot must match the installed UniK3D architecture.
    """
    path = local_depth_path(path)
    config = load_depth_config(path)
    try:
        from unik3d.models import UniK3D
    except ImportError as exc:
        raise ImportError("Depth requires UniK3D. See INSTALL.md, or choose human/liam.yaml.") from exc
    model = UniK3D.from_pretrained(str(path), local_files_only=True,
                                  strict=True, map_location="cpu", config=config).eval()
    count = configure_depth_sdpa(model)
    adapter = DepthInputAdapter(model).eval()
    adapter.runtime_metadata = {
        "model_path": str(path),
        "input_preprocessing": "unit_rgb_to_float32_byte_rgb_v1",
        "attention_backend": "torch_sdpa",
        "encoder_attention_modules": count,
    }
    return adapter
