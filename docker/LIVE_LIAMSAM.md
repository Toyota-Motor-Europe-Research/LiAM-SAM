# Live LiAMSAM

Last updated: 2026-11-04 14:49 UTC

Track objects from a webcam, video file, or video URL. The viewer draws masks and detector matches after association; newly created tracks first appear in this view when propagated. Press `m` to toggle masks and `q` or Escape to exit. The Python package remains named `liam_sam`; LiAM-SAM is the paper name.

Follow [INSTALL](../INSTALL.md) for a local installation. Run `python -m liam_sam.live --help` to list the options. A camera, GPU, display, and checkpoint are not needed for `--help` or `--print-config`.

## Local commands

The recommended starting configuration uses large SAM2.1 at 1024 pixels and large RF-DETR at 1120 pixels. It favors model capacity; this release does not claim a measured optimum or a particular frame rate. Supply the SAM checkpoint from the [official SAM2 distribution](https://github.com/facebookresearch/sam2#download-checkpoints).

```bash
python -m liam_sam.live \
  --sam-backbone l --sam2-checkpoint /models/sam2.1_hiera_large.pt \
  --sam-resolution 1024 \
  --detector-name rf-detr-l --detector-ckpt hosted \
  --detector-resolution 1120 --tracked-classes 1
```

This lighter configuration uses small SAM2.1 and small RF-DETR, both with reduced input sizes. Evaluate quality and latency on your intended scenes before choosing it for deployment.

```bash
python -m liam_sam.live \
  --sam-backbone s --sam2-checkpoint /models/sam2.1_hiera_small.pt \
  --sam-resolution 512 \
  --detector-name rf-detr-s --detector-ckpt hosted \
  --detector-resolution 512 --tracked-classes 1
```

`--detector-resolution` controls the detector input. RF-DETR Small requires multiples of 32, while Base and Large require multiples of 56. `--resolution` remains an alias for the detector option. `--sam-resolution` controls the SAM encoder input and must be a multiple of 64 in this CLI. The package API accepts multiples of 32; the documented 512 and 1024 settings satisfy both checks. Other sizes need validation with the selected model. Camera capture size is controlled independently by `--camera-width` and `--camera-height`. Defaults are 1280 by 720 for capture, 1120 for the detector, and 1024 for SAM.

Hosted detector weights use COCO class IDs: person is 1, cat is 17, and dog is 18. Select several with `--tracked-classes 1 17 18`. Hosted weights may download at the first run and are cached by the detector. Set `LIAMSAM_RFDETR_CACHE_DIR` to a writable persistent directory to control that cache.

Custom checkpoints require both the output head size and the selected class IDs. A one-class person checkpoint normally uses class 0:

```bash
python -m liam_sam.live \
  --sam-backbone l --sam2-checkpoint /models/sam2.1_hiera_large.pt \
  --detector-name rf-detr-l --detector-ckpt /models/person_large.pth \
  --detector-num-classes 1 --tracked-classes 0
```

`--detector-num-classes` is the number of output class logits in the checkpoint, independent of the number of classes selected for tracking. Match the detector architecture to the checkpoint. The paper's custom detector weights are not bundled; no public download is supplied unless one is documented in the [benchmark guide](../liam_sam/benchmarks/README.md). Hosted COCO weights are a usable demonstration alternative and do not reproduce the paper's benchmark setting.

The default tracker recipe is `liam_sam/configs/liam/human/liam.yaml`, with depth disabled. Override individual YAML leaf names with repeatable `--liam-override KEY=VALUE`; unknown names, repeated keys, and incompatible scalar types fail before model construction. For example:

```bash
python -m liam_sam.live --print-config \
  --liam-override detector_conf_thd=0.35 \
  --liam-override cmem_update_freq=20
```

Pass `--conf-liam` with a local YAML path or a packaged alias such as `human/liam.yaml` to select another recipe. Packaged aliases work from any working directory; an existing local file takes precedence. Use `--model-cfg` with a nonstandard SAM checkpoint, or `--sam-backbone` when its architecture is known. Recognized checkpoint names and backbone shortcuts must agree.

Depth recipes also require `--depth-model-path` pointing to a local UniK3D ViT-L snapshot containing `config.json` and `model.safetensors`. Install the optional depth dependencies described in [INSTALL](../INSTALL.md) first. The loader uses the supplied local weights and explicit PyTorch SDPA. For a person-tracking demo with depth:

```bash
python -m liam_sam.live \
  --conf-liam human/liam_with_depth.yaml \
  --depth-model-path /models/unik3d-vitl \
  --sam2-checkpoint /models/sam2.1_hiera_large.pt \
  --detector-name rf-detr-l --detector-ckpt hosted --tracked-classes 1
```

Do not supply `--depth-model-path` with the default no-depth recipe. In Docker, mount the snapshot below `/models` and provide the same option; the standard demo image does not include UniK3D, so a depth-capable image also needs the optional installation described in INSTALL.

## Capture and recording

`--target-fps 5` limits camera sampling and the file processing rate. Camera capture retains only the latest frame while inference runs. Its motion model uses the requested sampling interval; if processing exceeds that interval, the observed frames are farther apart than the model timing assumes. Choose a target rate the measured per-frame processing time can sustain. File inputs retain every frame and use the video's recorded frame rate for the motion model and output recording; if unavailable, they use `--target-fps`. This timing behavior belongs to the live viewer. Direct Python `liam_sam.inference.track_video` calls use the tracker configuration's `fps`; they do not read the file frame rate automatically. For depth tracking, set `fps` to the actual source rate and pass `prefer_yml_conf=False` so that override takes effect. The elapsed processing time displayed in the viewer is measured per frame and excludes capture waiting and output rendering.

```bash
python -m liam_sam.live \
  --input /data/video.mp4 --no-display --save-output /data/tracked.mp4 \
  --max-frames 100 \
  --sam2-checkpoint /models/sam2.1_hiera_large.pt
```

For example, direct offline depth tracking of a video recorded at 30 FPS uses an explicit timing override:

```python
from liam_sam.inference import track_video

state = track_video(
    {
        "conf_liam": "human/liam_with_depth.yaml",
        "depth_model_path": "/models/unik3d-vitl",
        "sam2_checkpoint": "/models/sam2.1_hiera_large.pt",
        "detector_name": "rf-detr-l",
        "detector_ckpt": None,  # Hosted COCO weights; person class is 1.
        "tracked_classes": [1],
        "fps": 30,  # Replace with the actual source video frame rate.
    },
    "/data/video.mp4",
    prefer_yml_conf=False,
)
```

Direct `track_video` MP4 loading decodes and stacks every frame before tracking, so long videos can require substantial RAM and VRAM. Setting `"offload_cache_to_cpu": True` keeps the SAM image tensor on the CPU, but still loads the full video into RAM. The headless live viewer reads frames incrementally; its separate lifecycle-history limit below still applies.

Select a webcam with `--camera-index`, change its capture format with `--camera-fourcc MJPG`, and use `--camera-read-timeout` to bound a stalled read. `--offload-cache-to-cpu` trades device memory for transfers. The viewer keeps one overlay snapshot; the tracker retains its lifecycle history, so this is not a guarantee of constant memory over an unlimited recording.

## Docker

The image contains code and dependencies only. Mount checkpoints and inputs at runtime. The build context excludes datasets, weights, private working files, Git history, tests, and other demos.

```bash
docker/build-live-liam_sam.sh
```

To override the tag, set `IMAGE_TAG`. Additional arguments are passed to `docker build`, for example `docker/build-live-liam_sam.sh --build-arg BASE_IMAGE=...`. The default image includes PyTorch 2.8 with CUDA 12.8. Building its connected-components extension needs a CUDA development image but does not require access to a GPU. The default build targets CUDA architectures 8.0, 8.6, 8.9, and 9.0; change `--build-arg TORCH_CUDA_ARCH_LIST=...` for another target. Compilation errors stop the build. Build layers set `NVIDIA_VISIBLE_DEVICES=void` and reject exposed NVIDIA device nodes before running commands. GPU visibility is restored only after the final build command for explicitly GPU-enabled runtime containers. The no-depth reference preset explicitly disables hole filling to preserve its measured historical behavior; other recipes can use the compiled extension.

A headless run with an input file needs no display permissions:

```bash
docker run --rm --gpus all \
  --mount type=bind,source=/path/to/models,target=/models,readonly \
  --mount type=bind,source=/path/to/videos,target=/data/videos \
  --mount type=volume,source=liam_sam-cache,target=/data/cache \
  liam_sam-live \
  --input /data/videos/input.mp4 --no-display \
  --save-output /data/videos/tracked.mp4
```

For an X11 webcam session, use an existing Xauthority cookie. This example does not relax the X server's access policy:

```bash
docker run --rm --gpus all \
  --device /dev/video0:/dev/video0 \
  --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c '%g' /dev/video0)" \
  -e DISPLAY -e XAUTHORITY=/data/xauthority \
  --mount type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix,readonly \
  --mount type=bind,source="$XAUTHORITY",target=/data/xauthority,readonly \
  --mount type=bind,source=/path/to/models,target=/models,readonly \
  liam_sam-live
```

Set `XAUTHORITY` to the cookie file supplied by your desktop session. If the desktop does not offer an X11 session, use headless recording or the local Python viewer.

Flags after the image name are passed directly to the viewer, so the local backbone, class, resolution, and override examples apply unchanged. A command in place of flags runs that command, for example `liam_sam-live python -m liam_sam.live --print-config`.

## Python streaming interface

`predictor.init_stream_state(first_frame_rgb, frame_dt=...)` creates the same tracker state used by file inference. RGB frames have shape `(height, width, 3)` and are either `uint8` in 0 to 255 or floating point in 0 to 1. The loader resizes and normalizes the SAM input separately from the detector image. Every frame in a stream must have the same source dimensions.

Call `predictor.process_stream_frame(state, frame_idx=0)` once for the initial frame, then `predictor.track_stream_frame(state, next_frame_rgb)` for each subsequent frame. The return value is the zero-based frame index. `frame_dt` is the interval between tracked observations, in seconds, and controls the motion model. Cache offloading, batched propagation, and object limits use the same options as `init_state`.

A live stream's current last frame is not treated as the end of a file. Its conditional memory remains available for the next observation. Set `state["stream_has_ended"] = True` when the stream finishes if explicitly invoking final state cleanup. The viewer handles this lifecycle when it exits.
