# SportsMOT

Last updated: 2026-11-04 17:53 UTC

The official test result uses the SportsMOT hard-negative finetuned RF-DETR-L best EMA checkpoint, detector resolution 1176, SAM2.1 Hiera-L at 1024, and class ID 0. The tracker uses motion without depth. `sports/liam.yaml` records the recovered test settings: birth threshold 0.70, matching IoU 0.20, duplicate initialization threshold 0.15 and conditional-memory update period 5. Remaining lifecycle settings are recorded in that file.

The official test scores are HOTA 81.809, DetA 87.298, AssA 76.714, IDF1 86.384 and MOTA 94.948. They come from the submitted prediction archive, not from a new evaluation of this release.

The retained official-test log records unavailable connected-component postprocessing; the preset disables hole filling explicitly. Its `fill_hole_area=0` setting preserves that behavior even when the extension is installed. This postprocessing match does not establish complete numerical parity with the retained run or authenticate its full source snapshot.

```bash
python -m liam_sam.benchmarks.sportsmot.run_sportsmot \
  --input "$SPORTSMOT_ROOT/dataset/test" --split test \
  --output "$OUTPUT_ROOT/sportsmot-test" \
  --sam2-checkpoint "$CHECKPOINT_ROOT/sam2.1_hiera_large.pt" \
  --detector-checkpoint "$CHECKPOINT_ROOT/sportsmot_rfdetr_large_hardnegative_best_ema.pth" \
  --skip-eval
```

Expected sequences contain `img1/` images and `seqinfo.ini` with the full frame count. The NTO export keeps detection-supported boxes and IDs; propagation-only rows are excluded. Use the sequence text files in `data/` and follow the [official SportsMOT repository](https://github.com/MCG-NJU/SportsMOT#evaluation-kit) for evaluation and submission instructions. Test labels are not distributed.

The checkpoint's audited SHA256 is `63cdb6d859eec44450688ce5967e771795af64eb35c368878bee88be525af01a`. It has one class logit. No public checkpoint URL has been supplied. A generic detector or the earlier SportsMOT EMA checkpoint changes the experiment.

For validation, use `dataset/val`, `--split val`, its official sequence map and `--seqmap "$SPORTSMOT_ROOT/val_seqmap.txt"`, omitting `--skip-eval`. Validation results must be reported separately from official test scores.
