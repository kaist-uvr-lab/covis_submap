# 공시야 기반 서브맵 분할 및 키프레임 선택 (covis_submap)

## 목적

3D 파운데이션 모델(Pi3 / VGGT)의 내부 표현을 활용해 공시야(covisibility) 기반 서브맵 분할, 스펙트럼 자동 K 선택, Sim(3) 정합 및 인과적 키프레임 선택을 수행하는 연구 저장소입니다.

## Repository Structure

```text
covis_submap/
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
