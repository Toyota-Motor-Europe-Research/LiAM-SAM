<div align="center">

# LiAM-SAM: Lifecycle-Aware Memory for Robust SAM2-Based MOT

Grégoire Francisco<sup>†</sup>, Alessandro D'Amico<sup>†</sup>, Samuele Costantini, Gianpiero Francesca, Lorenzo Garattoni

Toyota Motor Europe, Zaventem, Belgium

<sup>†</sup>Contracted services for Toyota Motor Europe.

<p align="center" style="display:flex; justify-content:center; align-items:center; gap:30px;">
  <img src="docs/static/images/logos/Toyota_logo.png" alt="Toyota" width="70px">
  <img src="docs/static/images/logos/TME_logo.png" alt="Toyota Motor Europe" width="150px">
</p>

**WACV 2027**

[![Project page](https://img.shields.io/badge/Project-Page-blue)](https://toyota-motor-europe-research.github.io/LiAM-SAM/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.28078-b31b1b)](https://arxiv.org/abs/2609.28078)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey)](LICENSE)

[**Project page**](https://toyota-motor-europe-research.github.io/LiAM-SAM/) | [**arXiv paper**](https://arxiv.org/abs/2609.28078) | [**PDF**](https://arxiv.org/pdf/2609.28078)

</div>

<p align="center">
  <img src="docs/static/images/method.png" alt="LiAM-SAM overview" width="90%">
</p>

## Overview

LiAM-SAM is a detector-prompted multi-object tracker (MOT) built on SAM 2. It treats tracking as a problem of keeping each object's memory reliable over its whole lifecycle, and adds one mechanism per failure stage:

| Module | Lifecycle stage | Role |
| --- | --- | --- |
| Contrastive Track Initialization (CTI) | Track birth | Prompts SAM 2 with negative points on overlapping tracked objects to suppress duplicate, false and sub-object tracks. |
| Adaptive Context Memory (ACM) | Re-identification | Keeps a curated bank of reliable, diverse references as long-term identity anchors after occlusion or re-entry. |
| Motion- and Geometry-Grounded correction (MGG) | Interactions | Resolves identity confusion with motion cues and corrects mask bleeding with monocular depth. |
| Similarity-Aware Spatial Pruning (SASP) | Efficiency (optional) | Keeps only relevant memory tokens in cross-attention, roughly doubling FPS for a small accuracy cost. |

The tracker itself is training-free: it uses pretrained SAM 2.1 weights and a dataset-specific detector (RF-DETR in the paper). The Python package is named `liam_sam`.

## Results

Paper results on the benchmark test or validation sets, with RF-DETR-L and SAM 2.1 Hiera-L:

| Benchmark | Split | HOTA | IDF1 | MOTA | AssA | DetA |
| --- | --- | --- | --- | --- | --- | --- |
| DanceTrack | Test | 79.6 | 83.6 | 94.3 | 72.6 | 87.3 |
| SportsMOT | Test | 81.8 | 86.4 | – | 76.7 | 87.3 |
| BDD100K-MOT | Validation | – | 73.4 | 64.8 | – | – |

On DanceTrack validation, LiAM improves a detector + SAM 2 baseline by +10.5 HOTA and +17.4 AssA and reduces identity switches by 96%. See the [project page](https://toyota-motor-europe-research.github.io/LiAM-SAM/) for the full comparison tables and qualitative videos, and the [benchmark guide](liam_sam/benchmarks/README.md) for what this release reproduces.

## Getting started

1. Install the package by following [INSTALL](INSTALL.md) (Linux, Python 3.11+, NVIDIA GPU).
2. Download SAM 2.1 checkpoints with [checkpoints/download_ckpts.sh](checkpoints/download_ckpts.sh) or from the [official SAM 2 repository](https://github.com/facebookresearch/sam2#download-checkpoints). Optionally, download the [RF-DETR checkpoints](https://huggingface.co/Lorenzo-Garattoni1/LiAM-SAM) fine-tuned on DanceTrack, BDD100K-MOT, and SportsMOT.
3. Run the live demo on a webcam or video, here with hosted COCO RF-DETR weights tracking people:

```bash
python -m liam_sam.live \
  --sam-backbone l --sam2-checkpoint checkpoints/sam2.1_hiera_large.pt \
  --detector-name rf-detr-l --detector-ckpt hosted --tracked-classes 1
```

The [live demo guide](docker/LIVE_LIAMSAM.md) covers video files, Docker, depth recipes and the Python streaming interface. The [benchmark guide](liam_sam/benchmarks/README.md) covers DanceTrack, BDD100K-MOT and SportsMOT inference and evaluation.

## Defaults

The default tracker configuration is `configs/liam/human/liam.yaml`: the no-depth DanceTrack configuration corresponding to paper Table 4 row G, with spatial pruning disabled. The full-depth alternative is `configs/liam/human/liam_with_depth.yaml` and requires a separate depth model installation. Tracker parameters, SAM backbone resolution and detector resolution are separate settings. See the [results and protocol correction](liam_sam/benchmarks/dancetrack/README.md) for exact evaluation scope and limits.

Reproduction requires the matching fine-tuned detector checkpoint, dataset split, export policy and evaluator; a generic pretrained detector is a different experiment. Benchmark guides state checkpoint availability and distinguish published results from new local measurements.

## Repository layout

| Path | Contents |
| --- | --- |
| `liam_sam/` | Tracker, shared inference entry points and SAM 2 model components |
| `liam_sam/configs/` | Human, traffic and sports tracker settings; SAM 2 and SAM 2.1 backbones |
| `liam_sam/benchmarks/` | [DanceTrack](liam_sam/benchmarks/dancetrack/README.md), [BDD100K-MOT](liam_sam/benchmarks/bdd100k/README.md) and [SportsMOT](liam_sam/benchmarks/sportsmot/README.md) inference and evaluation |
| `docker/` | Live demo container and usage guide |
| `tests/` | CLI, configuration, export and inference regression tests |
| `docs/` | Project page sources (GitHub Pages) |

Model checkpoints and datasets are supplied separately. No trained detector download is implied by this source release.

## Citation

If you find this work useful, please cite:

```bibtex
@article{francisco2026liam_sam,
  title={LiAM-SAM: Lifecycle-Aware Memory for Robust SAM2-Based MOT},
  author={Francisco, Grégoire and D'Amico, Alessandro and Costantini, Samuele and Francesca, Gianpiero and Garattoni, Lorenzo},
  journal={arXiv preprint arXiv:2609.28078},
  year={2026},
  doi={10.48550/arXiv.2609.28078}
}
```

## License and attribution

This project is released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](LICENSE). It derives from [SAM 2](https://github.com/facebookresearch/sam2), whose derived portions remain under the Apache License 2.0 ([LICENSE_sam2](LICENSE_sam2)), and uses [RF-DETR](https://github.com/roboflow/rf-detr) for detection. See [LICENSE_cctorch](LICENSE_cctorch) and [NOTICE](NOTICE) for retained notices. Dependency code, weights and datasets retain their own licenses.
