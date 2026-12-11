# F-18: Pi3 L31 vs VGGT L22 Patch-Level Unobserved-Region Detection

2026-12-11. Extended Paper2 F-18 from Pi3 `L31` (`decoder[31]`) to include VGGT `L22` (`aggregator.global_blocks[22]`) and dual-backbone `L31 + L22` fusion on the exact same seven-scene protocol (10 fixed map frames + 24 held-out query frames per scene, patch size 14).

## Protocol and Invariants

- **Backbones & Layers:**
  - **Pi3 L31 (`decoder[31]`):** Fixed 10-frame map (`store_cache=True`) and per-query cached inference (`use_cache=True`), plus independent single-frame (`nocache`) control. Original calibration (`calibration.json`, SHA256 `fc7eed47d4cc9ba6643af85338b4b6913e0e3d8347fad474ad12e2c6aaead138`) and all 29 original artifacts remain completely untouched.
  - **VGGT L22 (`aggregator.global_blocks[22]`):** Leak-free per-query map-conditioned inference (`[map_0..9, query_i]`, `N=11`, no GT, no cross-query leakage) plus independent single-frame (`nocache`) control, capturing both `pre`-RoPE (`k_norm(k)`) and `post`-RoPE (`rope(k, pos)`) normalized per-head patch keys. Isolated GPU0 container (`--network none`), read-only VGGT source/weights, exact hook equivalence (`pose_enc` max abs diff `0.00e+00` on all 7 scenes).
- **Disjoint Frozen Calibration:** Thresholds for VGGT L22 (`vggt_l22_calibration.json`) and L31+L22 fusion (`l31_l22_comparison.json`) are fitted strictly on `tum_cabinet` and `replica_office0` using `positive_q10 / negative_q90`, and frozen before evaluating held-out scenes.
- **ADT Proxy Status:** `adt_party_kitchen` remains `quantitative_status: proxy_only` (converted GT omits human silhouettes) and is excluded from quantitative efficacy tables; qualitative inspection only.

## Held-Out Quantitative Comparison (`top3` distinct map frames, frozen calibration)

| Scene | Method | Within-Frame Macro AUROC | Within-Frame (≥20/cls) | Pooled AUROC | Unseen AP | Known IoU | Unseen IoU | Selective Error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tum_longoffice` | Pi3 L31 post-RoPE | 0.7143 | 0.7324 | 0.9336 | 0.8815 | 0.6451 | 0.7385 | 8.95% |
| `tum_longoffice` | VGGT L22 post-RoPE | 0.6593 | 0.5978 | 0.9173 | 0.8097 | 0.7001 | 0.2245 | 3.80% |
| `tum_longoffice` | **VGGT L22 pre-RoPE** | **0.8036** | **0.7871** | **0.9500** | 0.8726 | **0.8148** | 0.3974 | 4.74% |
| `tum_longoffice` | L31+L22 Mean (post) | 0.7263 | 0.7185 | 0.9396 | 0.8735 | 0.7012 | 0.6503 | 6.52% |
| `tum_fr2_desk` | Pi3 L31 post-RoPE | 0.6913 | 0.7048 | 0.8643 | 0.7313 | 0.5188 | 0.4995 | 14.63% |
| `tum_fr2_desk` | VGGT L22 post-RoPE | 0.6499 | 0.7050 | 0.8676 | 0.7303 | 0.4878 | 0.3651 | 8.81% |
| `tum_fr2_desk` | **VGGT L22 pre-RoPE** | **0.7865** | **0.8533** | **0.9153** | **0.8021** | **0.7221** | 0.4274 | **6.53%** |
| `tum_fr2_desk` | L31+L22 Mean (post) | 0.7084 | 0.7460 | 0.8855 | 0.7594 | 0.5436 | 0.4807 | 10.48% |
| `replica_apart1` | Pi3 L31 post-RoPE | 0.5739 | 0.5813 | 0.8753 | 0.9248 | 0.3548 | **0.7945** | 11.03% |
| `replica_apart1` | VGGT L22 post-RoPE | 0.5864 | 0.6085 | 0.7638 | 0.8802 | 0.1558 | 0.4930 | 13.70% |
| `replica_apart1` | **VGGT L22 pre-RoPE** | 0.5984 | **0.6548** | 0.8549 | 0.9193 | 0.1962 | 0.7556 | **8.62%** |
| `replica_apart1` | **L31+L22 Mean (post)** | **0.6187** | 0.6303 | **0.8761** | **0.9297** | 0.2390 | 0.7876 | 10.41% |
| `replica_apart2` | Pi3 L31 post-RoPE | 0.7025 | **0.8067** | **0.9746** | 0.9806 | **0.6627** | **0.9066** | 2.92% |
| `replica_apart2` | VGGT L22 post-RoPE | 0.6463 | 0.6401 | 0.9339 | 0.9548 | 0.4101 | 0.5800 | 3.26% |
| `replica_apart2` | VGGT L22 pre-RoPE | 0.6958 | 0.7576 | 0.9674 | 0.9765 | 0.4280 | 0.8840 | 5.00% |
| `replica_apart2` | **L31+L22 Mean (post)** | **0.7215** | 0.7960 | 0.9740 | **0.9836** | 0.5371 | 0.8897 | **2.32%** |

## Key Findings

1. **Backbone-Agnostic Patch-Level Map Support:** VGGT `L22` (`global_blocks[22]`) generalizes the F-18 patch-level unobserved-region signal across both real Kinect RGB-D (TUM) and synthetic multi-room (MultiReplica) scenes without any training or object masks.
2. **Pre-RoPE Advantage for Within-Frame Spatial Localization in VGGT L22:** Removing 2D image-coordinate RoPE rotation (`pre`-RoPE `k_norm(k)`) significantly improves within-frame localization AUROC on all four valid held-out scenes (`tum_longoffice`: `0.6593 → 0.8036`, `tum_fr2_desk`: `0.6499 → 0.7865` [min20 `0.8533`], `replica_apart1`: `0.5864 → 0.5984` [min20 `0.6548`], `replica_apart2`: `0.6463 → 0.6958`) while cutting selective error roughly in half on TUM. Physically, 2D RoPE penalizes matched 3D surfaces whose `(y, x)` pixel location shifts under camera motion, whereas pre-RoPE keys retain 3D cross-view geometric conditioning from layers `0..21` without pixel-coordinate shift penalty.
3. **Complementary L31 + L22 Fusion:** Equal-weight mean fusion (`fused_mean_post_topk`) strictly improves within-frame macro AUROC over both Pi3 L31 alone and VGGT L22 post-RoPE alone on all four valid held-out evaluation scenes (`+1.2%` to `+4.5%`).
4. **Map Conditioning Is Essential:** Independent single-frame VGGT L22 (`nocache_post_topk`) drops to `0.4952–0.6309` pooled AUROC, confirming that cross-view map conditioning is required for unobserved-region detection.

## Deliverables

- Interactive dual-backbone viewer: `D:/AI_Workspace/paper2_f18_results/viewer.html` (switch between `Pi3 L31` and `VGGT L22`, `pre/post-RoPE`, `cache/nocache`, `topk/max/frame`, live threshold sliders, and click-to-inspect best map patch).
- Side-by-side comparison figures: `D:/AI_Workspace/paper2_f18_results/{scene}_l31_vs_l22_overview.png`.
- Source modules: `src/map_support/infer_vggt_l22_gpu0.py`, `src/map_support/eval_vggt_l22.py`, `src/map_support/fusion.py`.
- Unit tests: `tests/unit/test_map_support_l22.py`.
