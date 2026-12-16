# BDD100K-MOT

Last updated: 2026-11-04 19:12 UTC

The paper reports validation IDF1 73.4 and MOTA 64.8 with RF-DETR-L, SAM2.1 Hiera-L and depth. The selected reconstruction completes all 200 validation videos and 39,973 frames with detection-average IDF1 73.506944 and MOTA 64.797635. Its checkpoint-to-paper-run binding remains unresolved, so these results establish a complete reconstruction rather than an exact paper reproduction. Install the [optional depth dependencies](../../../INSTALL.md) and provide a local UniK3D-L directory containing `config.json` and `model.safetensors`.

Supply an RF-DETR-L checkpoint with these eight output classes in this order. No verified public download URL is available. The reconstruction uses a recovered candidate matching the paper's Large encoder, training resolution 560 and EMA epoch 6, with SHA256 `3cddb45c2a0585a56482faade00bdc55d9ec0a8a801db25b538e4bc9149d55fb`. Its association with the published tracking result remains unverified.

Available training manifests combine MOT training frames with detection stills. Detector selection manifests contain detection stills from all 200 MOT validation videos. Saved training logs agree with the manifest sizes, but no immutable historical dataset digest proves which files were consumed. This evidence does not establish the paper's stated MOT-only training and held-out evaluation protocol. Tracker candidates are selected on fixed official training videos; those videos are not a detector holdout.

| ID | Category |
| --- | --- |
| 0 | car |
| 1 | motorcycle |
| 2 | truck |
| 3 | rider |
| 4 | bus |
| 5 | pedestrian |
| 6 | bicycle |
| 7 | train |

Use the official MOT validation images and box-tracking annotations. Standard TrackEval expects `index` and `attributes.Crowd`; BDD annotations use `frameIndex` and `attributes.crowd`. Create a separate normalized annotation directory first:

```bash
python -m liam_sam.benchmarks.bdd100k.normalize_annotations \
  --input "$BDD_ROOT/labels/box_track_20/val" \
  --output "$BDD_ROOT/trackeval_labels/val"
```

The output directory must not exist. The normalizer preserves boxes, IDs, categories and ignore regions, leaving the original annotations unchanged. Run inference and evaluation with explicit paths:

```bash
python -m liam_sam.benchmarks.bdd100k.run_bdd100k \
  --input "$BDD_ROOT/images/track/val" \
  --gt "$BDD_ROOT/trackeval_labels/val" \
  --output "$OUTPUT_ROOT/bdd100k-val" \
  --sam2-checkpoint "$CHECKPOINT_ROOT/sam2.1_hiera_large.pt" \
  --depth-model-path "$CHECKPOINT_ROOT/unik3d-vitl" \
  --detector-name rf-detr-l \
  --detector-checkpoint "$CHECKPOINT_ROOT/bdd100k_rfdetr_large_best_ema.pth" \
  --detector-resolution 1120 --sam-resolution 1024
```

Detector inference resolution 1120 and SAM resolution 1024 are independent of the detector's training resolution 560. The packaged traffic preset sets 5 FPS, following the dataset's tracking sample rate, and disables hole filling explicitly. Depth input uses unit-range RGB converted to float32 byte-range RGB before UniK3D's native normalization. The local model is loaded strictly without a network download; the checkpoint, configuration, source and preprocessing identity are recorded for resume checks.

The selected preset leaves the optional inner score-arbitration cutoff disabled and uses the source close-distance threshold 5.991. Tracker selection finished before validation accuracy was opened. The cutoff comparison did not establish a supported gain. A fixed, nested 24-video training comparison then retained detector resolution 1120: switching to 560 changed detection-average IDF1 by -0.643386 points (95% paired interval [-1.555551, 0.234134]) and failed the declared HOTA and MOTA noninferiority requirements. The 24 videos include only one train trajectory, so rare-class evidence remains limited. See the [configuration notes](../../configs/README.md) for the exposed controls and unresolved paper semantics.

Each image directory represents one video and contains `VIDEO-0000001.jpg`, `VIDEO-0000002.jpg` and subsequent frames. Numeric filenames such as `0000001.jpg` are also supported. Frame suffixes determine order; duplicate frame numbers or mixed prefixes are rejected.

Output is one JSON file per video in `data/`, including every frame and detection-supported tracks with category names, stable IDs and `box2d` coordinates. Each `name` preserves the input basename and extension. Both `frameIndex` and TrackEval `index` are zero-based, so image suffix `0000001` maps to index 0. Complete evaluation requires matching image, prediction, receipt and annotation video sets, plus matching frame counts and indices. The official validation split contains 200 videos and 39,973 frames.

TrackEval 1.1.0 reports detection-averaged and class-averaged summaries separately. Detection-averaged IDF1 is the primary reconstruction metric, matching the aggregate family of the retained paper-reference outputs; the class average is also reported. Preserve these labels rather than selecting whichever aggregate is larger. This release documents validation only; test labels are unavailable.

The complete reconstruction has the following results. Scores are percentages; IDSW is a count. The 200-video run used a frozen scientific snapshot before final packaging changes. Final package checks have their own scope: integrated tests and a separate complete 202-frame public-command comparison.

| Aggregate | HOTA | IDF1 | MOTA | DetA | AssA | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Detection average | 63.201214 | 73.506944 | 64.797635 | 59.184311 | 68.196813 | 8849 |
| Class average | 44.846627 | 54.357122 | 39.795426 | 38.650016 | 52.824903 | 8849 |

All eight evaluated classes are included below. GT boxes and videos count the annotations retained by the evaluator for that class.

| Category | HOTA | IDF1 | MOTA | GT boxes | Videos with GT |
| --- | ---: | ---: | ---: | ---: | ---: |
| car | 66.167027 | 76.234259 | 69.470462 | 341335 | 200 |
| motorcycle | 44.701549 | 55.044612 | 32.483370 | 902 | 29 |
| truck | 52.074058 | 60.813774 | 44.024951 | 27414 | 160 |
| rider | 41.785725 | 56.975858 | 38.149606 | 2540 | 68 |
| bus | 60.275465 | 70.565014 | 50.804142 | 9078 | 92 |
| pedestrian | 51.928732 | 64.969066 | 53.526208 | 57101 | 148 |
| bicycle | 41.840459 | 50.254390 | 31.528046 | 4136 | 63 |
| train | 0.000000 | 0.000000 | -1.623377 | 308 | 6 |

Train has six annotated identities across six videos; its zero HOTA and IDF1 remain part of both reported aggregates. No settings were changed after observing validation results.

Retained historical predictions were evaluated on the same complete 200 videos with the same evaluator. The table gives reconstruction minus retained differences and 95% intervals from 10,000 paired whole-video bootstrap draws, seed 20261104. Each draw keeps all eight classes of a video together and recomputes the official aggregate. Score differences are percentage points.

| Detection-average metric | Retained | Reconstruction | Difference | 95% paired interval |
| --- | ---: | ---: | ---: | --- |
| IDF1 | 73.478899 | 73.506944 | +0.028045 | [-0.195810, +0.253578] |
| HOTA | 63.268061 | 63.201214 | -0.066847 | [-0.196581, +0.065960] |
| MOTA | 64.891806 | 64.797635 | -0.094170 | [-0.267513, +0.079917] |
| DetA | 59.718199 | 59.184311 | -0.533888 | [-0.645405, -0.424105] |
| AssA | 67.760181 | 68.196813 | +0.436632 | [+0.180438, +0.699019] |
| IDSW | 11431 | 8849 | -2582 | [-3115, -2094] |

The corresponding class-average differences are IDF1 +0.336635 (interval [-0.328011, +1.013913]), HOTA +0.084348 ([-0.311762, +0.505985]) and MOTA -0.424159 ([-0.927741, +0.032739]). The primary IDF1, HOTA and MOTA intervals include zero. Association accuracy increases and ID switches decrease in these outputs, while detection accuracy falls. The retained predictions' original source and checkpoint identity are unknown, so these mixed differences do not establish a controlled scientific improvement. The intervals describe video-sampling uncertainty conditional on the predictions; they do not account for the detector-selection exposure or checkpoint-lineage limits above.
