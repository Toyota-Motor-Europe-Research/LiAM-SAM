# DanceTrack

Last updated: 2026-11-04

The default is the paper's motion-grounded, no-depth configuration: RF-DETR-L with the DanceTrack one-class EMA checkpoint at detector resolution 1120, SAM2.1 Hiera-L at 1024, class ID 0, CTI and ACM enabled, and spatial pruning disabled. `human/liam.yaml` stores tracker parameters. `human/liam_with_depth.yaml` is the depth alternative and needs the optional depth dependencies.

Expected layout is `DATA_ROOT/val/SEQUENCE/img1/00000001.jpg`, with each sequence's `gt/gt.txt` and `seqinfo.ini`, and an official `val_seqmap.txt`. Supply the exact task-specific detector checkpoint, not generic COCO weights.

```bash
python -m liam_sam.benchmarks.dancetrack.run_dancetrack \
  --input "$DATA_ROOT/val" --output "$OUTPUT_ROOT/dancetrack-val" \
  --sam2-checkpoint "$CHECKPOINT_ROOT/sam2.1_hiera_large.pt" \
  --detector-checkpoint "$CHECKPOINT_ROOT/dancetrack_rfdetr_large_best_ema.pth" \
  --seqmap "$DATA_ROOT/val_seqmap.txt"
```

The no-depth preset explicitly sets `fill_hole_area=0`, preserving the retained reference's disabled hole filling whether or not the optional `liam_sam._C` extension is installed. Other postprocessing remains enabled. Setting a positive hole area changes the inference protocol and requires the compiled extension.

The source release does not include the finetuned detector or a public download URL. Its audited SHA256 is `d434e13acd70041145033410023a4204c2c2c489018b657dfbd6646daa758368`. The checkpoint has one class logit and class ID 0. A different checkpoint invalidates direct numerical comparison.

A fresh no-depth run completed all 25 validation sequences and 25,508 frames on L4 GPUs. Official TrackEval 1.1.0 evaluated both the fresh and retained predictions on the same complete split, containing 225,148 scored ground-truth detections. Rates below are percentages, displayed to six decimals; IDSW is a count.

| Complete validation | HOTA | IDF1 | MOTA | DetA | AssA | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh release validation snapshot | 78.352092 | 83.366248 | 92.360581 | 84.804594 | 72.484018 | 1474 |
| Retained predictions, corrected evaluation | 77.961642 | 82.789722 | 92.396557 | 84.855265 | 71.722036 | 1483 |

The fresh run used SAM checkpoint SHA256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` and the detector identified above. It preceded the separately qualified optional-depth and offline-video integration. Default-preserving regression tests and a five-frame paired historical/release check passed; the latter produced identical raw detections, filtered detections and exported rows. These checks do not establish complete numerical parity for every subsequent source change or authenticate the exact historical run source.

The following paired 95 percent intervals use 2,000 whole-sequence bootstrap samples, seed 20261104, and the official metric aggregation on each shared sample. Differences are fresh minus retained, in percentage points except IDSW. This measures sequence-sampling uncertainty conditional on these predictions and checkpoints; it excludes training randomness and historical source uncertainty.

| Metric | Difference | Paired 95 percent interval |
| --- | ---: | ---: |
| HOTA | +0.390450 | [-0.282010, +1.120621] |
| IDF1 | +0.576526 | [-0.226306, +1.451596] |
| MOTA | -0.035976 | [-0.193401, +0.090058] |
| DetA | -0.050671 | [-0.202848, +0.071395] |
| AssA | +0.761982 | [-0.423896, +2.026928] |
| IDSW | -9 | [-85, +71] |

Every interval includes zero. The observed results are close to the retained reference, without a demonstrated improvement or exact numerical reproduction.

The paper's printed Table 4 row G reports HOTA 78.2, IDF1 83.3, MOTA 92.4, DetA 84.8, AssA 72.2 and 1,456 ID switches. The historical evaluation consumed the first line of a headerless sequence map as a header, omitting `dancetrack0004`. That 24-sequence evaluation contained 220,562 scored ground-truth detections, although saved predictions covered all 25 sequences. Replaying the historical subset gives these diagnostic results:

| Historical 24-sequence subset | HOTA | IDF1 | MOTA | DetA | AssA | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained predictions | 78.207467 | 83.330142 | 92.363598 | 84.817081 | 72.208209 | 1456 |
| Fresh predictions | 78.467674 | 83.651197 | 92.320073 | 84.760977 | 72.736835 | 1447 |

The complete 25-sequence evaluation is the primary release result. The runner accepts headerless maps, includes their first sequence and verifies complete split coverage.

The paper's full-depth row H prints HOTA 78.5. Its DanceTrack test references are HOTA 79.6 with RF-DETR and 76.5 with YOLOX. These are separate configurations/splits, not validation targets. The exact YOLOX test checkpoint and run configuration have not been authenticated for this release; the adapter is available for explicit experiments, but there is no certified reproduction command for that row.

For test export, change the input to `test`, use `--split test --skip-eval`, and submit the `data/` text predictions according to the official DanceTrack evaluation instructions. Do not evaluate the test split against validation labels.
