# Installation

Last updated: 2026-11-04 16:11 UTC

Use Linux, Python 3.11 or newer, and an NVIDIA GPU for tracking. The tested software versions are Python 3.11, PyTorch 2.8.0 with CUDA 12.8, torchvision 0.23.0, RF-DETR 1.2.1, Transformers 4.51.0 and PEFT 0.15.2. Install in a separate environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e '.[benchmark]'
python -m pip install --no-deps --force-reinstall opencv-python==4.11.0.86
```

The package installation includes the no-depth tracker, live demo dependencies and TrackEval. It skips the optional connected-components CUDA extension. The final command restores the GUI OpenCV build because RF-DETR dependencies also install a headless OpenCV package that shares the `cv2` namespace. This permits installation without a CUDA compiler; it does not turn GPU inference into a CPU benchmark.

## Connected-components extension

The extension fills small mask holes and removes small regions. For a benchmark reproduction, record whether it is present and match the reference configuration. Disabling it can change masks when post-processing is enabled.

To build it, install a CUDA toolkit and C++ compiler compatible with the installed PyTorch build, then run:

```bash
SAM2_BUILD_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0 \
  python -m pip install --no-build-isolation -v -e '.[benchmark]'
```

The default source build attempts the extension and reports failures. `SAM2_BUILD_ALLOW_ERRORS=0` makes a failed extension build stop installation. FlashAttention is an optional acceleration dependency used by pruning paths. Match its wheel or source build to the exact PyTorch, CUDA and Python versions; it is not required by the default configuration with spatial pruning disabled.

## Checkpoints

Obtain SAM 2 or SAM 2.1 checkpoints from the [official SAM 2 repository](https://github.com/facebookresearch/sam2#download-checkpoints). Match the checkpoint generation and size to the selected configuration. `checkpoints/download_ckpts.sh` downloads the four official SAM 2.1 sizes when run from the directory where you want to store weights.

For Python tracking, construct detector-backed trackers with `liam_sam.inference.init_liam_sam` and explicit local SAM and detector checkpoint paths. Use `liam_sam.inference` for offline tracking as well; the former `liam_sam.benchmarks.inference` copy has been removed. The inherited `LiAMSAM_Base.from_pretrained` shortcut is removed: it returned an external SAM 2 video predictor and did not construct this tracker.

RF-DETR provides generic pretrained detector weights through its own loader. Fine-tuned DanceTrack, BDD100K and SportsMOT detector weights are separate artifacts. No verified public download for those experiment checkpoints is provided here. Pass local checkpoint paths explicitly in the benchmark commands. Generic pretrained weights can run the live demo, but do not reproduce the paper's fine-tuned detector results.

## Optional depth

The default `configs/liam/human/liam.yaml` does not load UniK3D. For depth configurations, use a dedicated environment containing both this tracker and [UniK3D](https://github.com/lpiccinelli-eth/UniK3D), and obtain its weights under their upstream license. Both packages must be available to the same Python interpreter. The reconstructed traffic setup uses UniK3D-L, source commit `29f7862f3c3ee79c53ef0153dfc901ce511df575`, and model revision `008aa54308b8bc142f74c9c7b098833aaede06bd` from `lpiccinelli/unik3d-vitl`. Keep `config.json` and `model.safetensors` together in a local directory, then pass `--depth-model-path "$CHECKPOINT_ROOT/unik3d-vitl"` to the benchmark or live CLI. The Python factory accepts the same directory as `depth_model_path`.

Depth loading is strict and local. This release supports the reviewed UniK3D ViT-L encoder. Its configuration must set `model.pixel_encoder.pretrained` to `null`, with no override from `data`, so construction cannot download separate backbone weights. Missing files and unsupported configurations fail before model construction. Select a depth configuration explicitly; installing UniK3D alone does not enable it.

The tracker converts unit RGB tensors to byte-scale float32 before UniK3D applies its native normalization. Each depth model uses the upstream PyTorch SDPA attention path explicitly, preserving its parameters and avoiding process-wide xFormers switches. UniK3D may still inspect optional xFormers imports during construction; use compatible dependencies in an isolated environment. The depth input correction changes historical depth-enabled inference. It does not establish reproduction of the paper's full-depth DanceTrack row.

For direct `track_video` calls on an MP4, supply its frame rate in the tracker configuration, for example `fps: 30.0`, and use `prefer_yml_conf=False` so the explicit value takes precedence. This API defaults to the configured rate, usually 20 FPS, and does not read MP4 timing. The live viewer reads file FPS and passes the time step explicitly. JPEG benchmark timing comes from the dataset recipe; BDD100K-MOT uses 5 FPS.

Direct MP4 loading decodes and stacks every frame before tracking, so long videos can require substantial RAM and VRAM. Setting `"offload_cache_to_cpu": True` in the configuration keeps the SAM image tensor on the CPU, but still loads the full video into RAM. The headless live viewer (`--input ... --no-display`) reads frames incrementally; its host lifecycle history still grows with the stream length.

YOLOX is a separate optional detector dependency. It is not installed by the RF-DETR setup above, and the published YOLOX test checkpoint and complete recipe have not been authenticated for this release. The supported reproduction commands use RF-DETR.

## Run and test

Follow the [live demo guide](docker/LIVE_LIAMSAM.md) for camera or video input and the [benchmark guide](liam_sam/benchmarks/README.md) for complete dataset inference and evaluation. SAM image size controls tracker preprocessing; RF-DETR resolution controls detector input. A reduced size changes the experiment and must be recorded.

```bash
python -m pip install -e '.[dev]'
python -m pytest tests
```

Build a distributable package with:

```bash
SAM2_BUILD_CUDA=0 python -m build --no-isolation
```

The wheel includes `liam_sam` modules and YAML configurations. It excludes checkpoints, data and private experiment material. The [Docker guide](docker/LIVE_LIAMSAM.md) describes the live container and mounted checkpoint paths.
