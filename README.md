# paper2_covis_submap

Covisibility-driven submap partitioning, multi-way spectral auto-K selection, Sim(3) stitching, and causal keyframe selection using internal representations from feed-forward 3D foundation models (Pi3 / VGGT).

## Overview

This repository provides modular pipelines and verification contracts for:

- **Covisibility & Internal Signal Probing**: Extracting and evaluating layer-wise covisibility signals from Pi3 (`L31`) and VGGT (`L22`) against geometric z-buffer ground truth (`src/covis_gt/`, `src/pi3_probe/`, `src/backbone_vggt/`).
- **Multi-Way Spectral Auto-K Partitioning & Leakage Cleanup**: Automated submap count (`K`) selection with spectral contrast, MST-based Sim(3) bridge stitching, local k-NN affinity leakage cleanup, and ordered trajectory temporal contiguity / loop-closure guard (`src/multiway_spectral/`, `src/leakage_cleanup/`, `src/auto_k_select/`, `src/kway_submap/`).
- **Causal Keyframe Selection & Map Support**: Online causal keyframe selection and map-support verification (`src/kf_select/`, `src/kf_heatmap_criteria/`, `src/map_support/`, `src/adaptive_kf/`).
- **Evaluation & Visualization**: Sim(3) pose/surface Chamfer evaluation, multi-scene benchmarks, and figure/PCA visualization (`src/eval/`, `src/sota_multiscene/`, `src/vis/`, `src/vis_pca/`).

## Repository Structure

```text
paper2_covis_submap/
├── src/        # Core modules (auto_k_select, multiway_spectral, leakage_cleanup, adaptive_kf, etc.)
├── tests/      # Unit tests and frozen contract tests
├── docs/       # Feature specifications, protocols, and related-work notes
└── scripts/    # Remote execution helper scripts
```

## Installation

Python 3.10+ is recommended. Install core dependencies:

```bash
pip install numpy scipy pytest
```

For GPU backbone probing and visualization scripts, additionally install PyTorch and any model-specific dependencies required by Pi3 / VGGT.

## Usage

Run the unit and frozen contract tests from the repository root:

```bash
pytest tests/unit -v
pytest tests/frozen -v
```

Example: running `select_auto_k_partition` with ordered trajectory mode (`ordered=True`):

```python
from src.auto_k_select.selector import AutoKConfig, select_auto_k_partition

cfg = AutoKConfig(ordered=True, min_seg_len=12, max_submap_size=72, loop_merge_thr=0.82)
result = select_auto_k_partition(s_k, s_a, cfg)
```

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgement

이 프로젝트는 2019년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 프로젝트임 (No.2019-0-01270,스마트 안경을 위한 WISE AR UI/UX 플랫폼 개발)

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) grant funded by the Korea government(MSIT) (No.2019-0-01270, WISE AR UI/UX Platform Development for Smartglasses)
