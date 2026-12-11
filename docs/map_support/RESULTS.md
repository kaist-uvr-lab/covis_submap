> Updated 2026-12-11: seven scenes now available. See [EXTENSION_RESULTS.md](EXTENSION_RESULTS.md) for freiburg2_desk, ADT kitchen (qualitative only), and Apart-2. The original four-scene report below is historical; use extension.py for the expanded manifest. Final checks: 15 unit tests, 2016 mock-DOM cases, seven-scene artifact checks.

# F-18 — TUM / MultiReplica dense map support pilot

Implemented 2026-12-11 for Paper2. This is separate from the Paper3 YOLO/SAM object-conditioned experiment. No object masks enter the dense readout.

## Deliverables

- Interactive full-frame viewer: `D:/AI_Workspace/paper2_f18_results/viewer.html` (standalone; select scene, query, pre/post RoPE, conditioning, aggregation; click query patch to inspect best map frame/patch).
- Static figures: `tum_longoffice_overview.png`, `replica_apart1_overview.png` in the same directory. Four chronological samples per evaluation scene; all24 queries available in viewer.
- Raw RGB, separate evaluation GT, keys, scores, labels, states, frozen calibration, per-frame metrics and runtime records are retained in that directory.
- Source: `src/map_support/`; unit tests: `tests/unit/test_map_support.py`.

## Protocol and scope

Fixed first10 map frames, 24 queries sampled uniformly from canonical indices10..95. TUM uses96 frames sampled from timestamp-associated RGB/depth/pose; maximum association20ms. MultiReplica uses existing Paper2 canonical two-agent96-frame protocols. Model input336×252 TUM,336×196 MultiReplica; patch14.

Calibration only: TUM fr3_cabinet, MultiReplica Office-0. Evaluation only: TUM fr3_long_office_household, MultiReplica Apart-1. No evaluation-based threshold tuning or choice of the primary method. This is four sequences, not a broad benchmark. Replica here is the existing MultiReplica derivative, not an unspecified original Replica split.

L31 means `decoder[31]` (zero-based). Keys are normalized separately per attention head. For each query patch and each map frame, take the maximum mean-head K–K cosine over that frame's patches. Primary score averages the strongest3 distinct map frames. Also retain global maximum, frame-constant baseline, mutual matching diagnostics and exact best frame/patch indices. Pre/post RoPE and cache-conditioned/independent-query features are compared.

Map inference uses `store_cache=True`, query inference uses `use_cache=True`. Independent-query comparison uses the same map bank but computes each query without cache conditioning; it is not an end-to-end no-cache mapping baseline. Read-only shadow source snapshot and weights, ephemeral GPU0 container, network disabled. No original source or GPU1 live service changes.

## Evaluation labels

GT current depth is backprojected through GT pose and projected into each map view, with positive depth, valid image bounds and depth agreement. A current surface observed in any map is supported. Occluded-in-map or out-of-FOV surfaces are unobserved. Missing map depth and query surface in front of inconsistent map depth are inconclusive unless another map view supports the surface. Invalid current depth is unknown. Static geometry is assumed; this run does not validate moving-object novelty.

Depth valid range0.1..10m. Tolerance `max(0.08m,0.05*z)` for TUM and `max(0.03m,0.02*z)` for MultiReplica. A patch needs80% known labels; supported fraction≥80% -> supported, ≤20% -> unseen, otherwiseunknown. These fixed tolerances and occupancy rules are declared before evaluation; depth-derived GT is approximate, not manually certified. Predictions never use the GT validity mask.

TUM fr3 calibration and depth scale5000 follow the dataset's [file-format documentation](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats); supplied fr3 images are already undistorted. Intrinsics `(535.4,539.2,320.1,247.6)` and PIL pixel-center resize mapping are used. MultiReplica follows the existing reader: depth scale6553.5 and `(600,600,599.5,339.5)` at1200×680.

## Frozen gate

For each method/profile/conditioning, low threshold=10th percentile of supported calibration scores; high threshold=90th percentile of unseen calibration scores. Crossed quantiles fall back to their midpoint±0.02. This is a heuristic abstention gate, not guaranteed probability calibration. Primary post-RoPE top3 thresholds: unsupported≤0.690481, supported≥0.810109; intermediate scores uncertain. No per-frame min-max score normalization.

## Results — distinguish within-image localization from pooled recognition

| Primary cached L31 post-RoPE top3 | TUM longoffice | MultiReplica Apart-1 |
|---|---:|---:|
| Within-image macro AUROC, both classes present | 0.7143 (22 frames) | 0.5739 (21 frames) |
| Same, at least20 patches per class | 0.7324 (13 frames) | 0.5813 (17 frames) |
| Pooled patch AUROC across all query frames | 0.9336 | 0.8753 |
| Unseen-positive pooled AP | 0.8815 | 0.9248 |
| GT-known-label fraction of all query patches | 53.77% | 90.14% |
| Decisions among GT-labeled patches | 80.34% | 82.20% |
| Error among those decided GT-labeled patches | 8.95% | 11.03% |
| Known-region IoU (abstentions penalized) | 0.6451 | 0.3548 |
| Unseen-region IoU (abstentions penalized) | 0.7385 | 0.7945 |

Pooled AUROC is helped by whole-frame familiarity differences. The frame-constant baseline itself gets0.9211/0.8485 pooled AUROC but0.5 within-frame AUROC. Therefore pooled numbers alone do not demonstrate precise dense localization. The primary model's within-frame result is modest, especially on Replica. No per-patch independence/significance claim.

| Other pooled AUROC comparisons | TUM | MultiReplica |
|---|---:|---:|
| Cache post-RoPE max | 0.9318 | 0.8683 |
| Cache pre-RoPE top3 | 0.9390 | 0.8816 |
| Independent-query post-RoPE top3 | 0.6551 | 0.5485 |

New-view surfaces and low similarity do not prove new object identity. Fixed-bank-size robustness, reliable ambiguity gating, motion-aware labels, additional seeds/scenes, and full F-18 integration remain future work. Mutual flags are diagnostic in this pilot and do not modify the three-state gate.

## Reproduce and verification

From implementation root, use `D:/AI_Workspace/conda/envs/kv_tracker/python.exe -B`:

1. `src/map_support/prepare.py` reads existing TUM/MultiReplica and writes only D: artifacts.
2. Run `infer_gpu0.py` in isolated GPU0 container with `/experiment` holding manifest and RGB-only packets, `/model-src/Pi3` shadow copy, `/weights/pi3` read-only weights. Copy keys/run records back.
3. `src/map_support/evaluate.py --labels-only`, then `src/map_support/evaluate.py`.
4. `src/map_support/render.py`.
5. `-m pytest tests/unit/test_map_support.py -q -p no:cacheprovider`, `src/map_support/verify_artifacts.py`, and `node src/map_support/verify_viewer.cjs`.

11 unit tests passed. Four-scene artifact/provenance checks passed. All hook/no-hook pose differences0. Mock DOM1152 combinations plus boundary patch click passed. Static figures visually inspected. Native browser interaction was not verified (browser host unavailable in this session). Fresh independent review found no blockers and confirmed primary metrics and GT separation. These checks do not substitute for broader research validation or formal MCP promotion.
