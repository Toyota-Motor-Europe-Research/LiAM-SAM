# Tracker and backbone configurations

Last updated: 2026-11-04 18:59 UTC

The default is `human/liam.yaml`: SAM 2.1 large, conditional memory updates,
contrastive initiation and motion-based occlusion handling, without depth or
spatial pruning. Detector backbone, detector checkpoint and detector input
resolution are explicit inference arguments. SAM checkpoint paths are also
supplied by the caller.

| Configuration | Intended use | Depth | Spatial pruning |
| --- | --- | --- | --- |
| `human/liam.yaml` | DanceTrack no-depth reference | No | No |
| `human/liam_with_depth.yaml` | Human tracking with UniK3D | Yes | No |
| `sports/liam.yaml` | Recovered SportsMOT official test recipe | No | No |
| `traffic/liam.yaml` | BDD100K reconstruction selected on fixed training videos | Yes | No |

The traffic preset follows the paper supplement for controls exposed by this
tracker: birth confidence 0.50, birth coverage 0.90, contrastive coverage 0.60,
duplicate-mask rejection disabled, reference-promotion overlap 0.60 and depth
support separation 2.0. Exact checkpoint-to-run provenance remains unresolved.
The preset also sets the published score gap 4, score drop 2, suspected-loss
current-score cutoff 1 and trajectory window 12. The selected configuration uses
RF-DETR large at 1120, SAM 2.1 large at 1024, depth, a physical frame rate of 5 FPS
and no hole filling. The optional inner arbitration cutoff remains disabled and
the close-distance gate remains 5.991. The arbitration comparison on eight fixed
training videos did not establish a supported gain. A separate resolution
comparison on 24 complete training videos (4,755 frames) retained 1120: detector
560 changed detection-average IDF1 by -0.643 points (95% paired interval
[-1.556, 0.234]), HOTA by -1.026 and MOTA by -1.267. Both HOTA and MOTA intervals
were below the allowed -0.2-point margin. These are training-selection results,
not a claim that 1120 is superior on every video or dataset.

The available detector training manifests include these official training videos,
so the selection subset cannot be treated as a detector holdout.
The paper's Mahalanobis gate 6 is not uniquely
mapped: the source has a close-distance gate 5.991, a duplicate-percentile gate 6
and additional scaled gates. These semantics and the unresolved checkpoint-to-run
provenance prevent this reconstruction from certifying the BDD100K paper result.
See the [benchmark instructions](../benchmarks/bdd100k/README.md).
The sports recipe uses detector resolution 1176, birth confidence 0.70, matching
IoU 0.20, duplicate-mask overlap 0.15 and a five-frame memory update interval.
It disables hole filling to preserve the retained official test run's behavior
when the optional connected-components extension was unavailable.
The benchmark launcher supplies the detector configuration.

SAM 2 and SAM 2.1 each provide tiny, small, base-plus and large backbones in their
respective directories. Match checkpoint generation and size to the YAML.
Every model target resolves inside `liam_sam`; a separate `sam2` installation
is unnecessary. Checkpoint parameter loading is strict.

`init_liam_sam` accepts `detector_resolution` and `sam_resolution` separately.
RF-DETR base and large require detector sizes divisible by 56; small requires a
multiple of 32. The package API accepts SAM sizes divisible by 32; the live CLI
uses a stricter multiple-of-64 check. The documented SAM sizes 512 and 1024 pass
both checks. Other sizes need validation with the selected model. For example,
small RF-DETR at 512 and SAM 2.1 small at 512 reduce input sizes without implying a measured speed
or accuracy claim. The published DanceTrack configuration uses RF-DETR large at
1120 and SAM 2.1 large at 1024.

`tracked_classes` contains detector output IDs and only filters predictions.
Hosted COCO RF-DETR uses person ID 1; the published custom one-class heads use
ID 0. Custom checkpoint head size is read from the saved tensor, independently
of the filter. Optional `detector_num_classes` checks that output-logit count;
RF-DETR 1.2.1 internally takes a value one smaller when constructing the head.
A filter for one class never resizes hosted COCO weights.

The YAML section names group parameters for readability. Leaf names must be
unique and recognized by the tracker. `build_liam_from_conf(..., prefer_conf=False)` and
`init_liam_sam(..., prefer_yml_conf=False)` let explicit keywords override YAML
settings. Device, SAM backbone, checkpoint and input sizes always respect explicit
arguments. Unknown options, conflicting aliases, invalid class IDs and invalid
confidence/IoU ranges raise errors before model construction.
Factory defaults apply only to settings absent from both YAML and explicit
arguments. An existing local detector checkpoint takes precedence over a hosted
checkpoint with the same filename.

`cmem_update_freq` controls the update interval and `cmem_max_frame_in_att` caps
conditional frames used in attention. `max_num_lost_frame` bounds how long an
unmatched object remains active. `conf_thd_new_tracker` and
`iou_thd_new_tracker` gate births; `iou_thd_det2track_match` gates matching.
`clear_old_state` removes stale image and mask tensors. These controls affect
tracker behavior and should stay fixed for a benchmark reproduction.

Asynchronous JPEG loading preserves ready frames if a later frame fails. A
request for a missing frame reports the underlying loader error, or raises a
timeout after 2,000 polls at 10 ms when no error has been reported. This is
roughly 20 seconds of polling; system scheduling can add elapsed time.

The motion resolver exposes independent `score_history_size` (default 8),
`score_suspected_mean_thd` (3), `score_suspected_current_thd` (1),
`score_drop_margin` (3), `score_gap_margin` (3) and `trajectory_window` (18).
The two suspected-loss thresholds gate historical mean and current score before
trajectory routing. Drop and gap margins act later during score arbitration.
Human and sports presets preserve these source defaults. Changing the score
margins does not change the suspected-loss thresholds or trajectory window.

`score_arbitration_current_thd=None` disables the optional inner score branch.
With a numeric cutoff, it checks each suspect's current score and historical
mean, using `score_arbitration_mean_thd` (default 1). If exactly one suspect
qualifies, that suspect loses the overlap. When both or neither qualify, the
existing drop, gap and age rules decide. This reconstructs a historical source
branch; it does not authenticate the paper's unspecified dual-suspect behavior.
`traj_chi2_close_thd` exposes the existing squared close-distance gate (default
5.991), including its short-history scale factors. It does not change the
Kalman measurement gate or the separate duplicate-percentile gate.

`fill_hole_area=0` is explicit in the DanceTrack no-depth and SportsMOT reference
presets because their retained runs did not load the optional connected-components
extension. Traffic also explicitly disables hole filling, matching its measured
reconstruction. Other postprocessing remains enabled. Setting a positive area
requires that extension and changes the inference protocol. Depth requires UniK3D only when
`use_depth=true`; importing or constructing the no-depth tracker does not load it.
Depth-enabled construction also requires `depth_model_path`, an explicit local
UniK3D ViT-L snapshot containing `config.json` and `model.safetensors`. The encoder
must be `dinov2_vitl14` with `pretrained: null`; the factory loads the complete
state strictly without downloading an encoder. JPEG, video and live loaders
supply floating RGB in [0, 1]. The depth adapter converts this to float32 RGB in
[0, 255] before UniK3D's native normalization and uses PyTorch scaled dot-product
attention. See [installation](../../INSTALL.md) for the optional dependency.

The `fps` tracker setting must be finite and positive. It defines the physical
frame interval for image-folder
and offline-video motion models; the API does not infer it from video metadata.
Supply the sampled frame rate explicitly for another dataset. The live viewer
uses valid file frame-rate metadata and uses the requested target rate for cameras.

CUDA precision and stream setup occur only for an explicitly requested CUDA
model. GPU inference retains the reference bf16/TF32 policy on Ampere and newer
hardware, and fp16 on older hardware.

The no-depth preset preserves the authenticated historical control flow: it
skips three-dimensional position collection and Kalman updates. Motion routing
uses matched detector-box history and the configured measurement variance.
Runtime receipts identify this mode as `bbox_history`; depth-enabled tracking
uses `kalman_depth`. A repaired planar measurement helper exists internally but
is not enabled by the no-depth preset.
