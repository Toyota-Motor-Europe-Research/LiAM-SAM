# Published tracking benchmarks

Last updated: 2026-11-04 19:12 UTC

These entry points run the `liam_sam.inference` implementation used by the live demo. They require explicit image, checkpoint and output paths. Each sequence runs in a fresh process on the logical device exposed to the process. The launchers preserve the scheduler's GPU visibility.

| Benchmark | Published split | Instructions |
| --- | --- | --- |
| DanceTrack | Validation and test | [DanceTrack](dancetrack/README.md) |
| BDD100K-MOT | Validation | [BDD100K](bdd100k/README.md) |
| SportsMOT | Official test | [SportsMOT](sportsmot/README.md) |

Install the package and benchmark dependencies using [INSTALL](../../INSTALL.md). Obtain each dataset from its official distribution and respect its license. No datasets or detector checkpoints are distributed in this source tree. A public download for the task-specific detector checkpoints has not been provided. Generic COCO checkpoints do not reproduce the reported results.

Detector resolution and SAM resolution are separate options. The default SAM input is 1024 square pixels. RF-DETR-L uses 1120 for DanceTrack and the selected BDD100K reconstruction, and 1176 for SportsMOT. Custom RF-DETR head size is checked against checkpoint tensors, independently of the classes selected for tracking.

Each command creates `data/`, `status/` and `run_shard*.json` configuration receipts in the output directory. DanceTrack and SportsMOT use ten-column MOTChallenge text, with one-based frame numbers, left/top/width/height boxes rounded to three decimal places, and confidence rounded to six. The published NTO protocol excludes propagation-only rows with category `-1`; detector-supported boxes retain tracker IDs. BDD100K uses JSON and its documented eight-class mapping.

Reusing outputs requires `--resume` and matching checkpoint content, source, resolved tracker YAML, image-list metadata and output fingerprints. Depth runs also bind the local model configuration, weights, source and RGB preprocessing. An explicit YOLOX experiment file is hashed. Image fingerprints cover filenames, sizes and modification times rather than image bytes; preserve the input dataset during a run.

Complete evaluation requires a completion receipt for every declared sequence, the full processed-frame count, disjoint shard manifests covering the current image split, and exact prediction and receipt file sets. MOT image counts must match `seqinfo.ini`; BDD annotations must cover the same videos and frames with aligned indices. Ground-truth contents are hashed for the evaluation receipt. A short qualification cannot be evaluated as complete by removing its frame-limit option.

Use `--sequence NAME --max-frames 20 --skip-eval` for qualification, with a separate output directory. Such an output is not a complete benchmark. For parallel inference, launch separate processes with `--num-shards N --shard-index K --skip-eval` and the same output directory, keeping `N` fixed and using each `K` once. Each process handles disjoint whole sequences; concurrent launches for the same shard are unsupported. After every shard finishes, run the same model/data command again with `--eval-only`, the official sequence map where applicable, and no shard/sequence/frame-limit options. Preserve all shard manifests.

Evaluation invokes TrackEval HOTA, CLEAR and Identity directly. Sequence maps with or without a header are normalized and must contain every sequence in the image split. The evaluator writes its configuration and normalized sequence map beside the results. Test predictions require the official benchmark evaluation service; the runner does not report local test metrics without ground truth.
