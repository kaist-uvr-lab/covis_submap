# F-18 additional scenes: frozen-calibration pilot

2026-12-11. User confirmed TUM freiburg2_desk. Actual GPU inference and visualization cover this scene, ADT Apartment_release_multiskeleton_party_seq102_M1292 kitchen, and MultiReplica Apart-2. Original Apart-1 and the other three original scenes remain available.

Open `D:/AI_Workspace/paper2_f18_results/viewer.html`. Select scene/query and click a query patch to inspect its best map frame/patch. The viewer exposes real L31 key cosine support, pre/post RoPE, cache-conditioned/independent query comparison, aggregation, and frozen three-state predictions. Low support is not proof of a new object or exact new-space boundary.

## Protocol

Keep first 10 map frames and 24 query frames per scene. L31 is decoder[31], zero-based. Primary readout averages the top 3 distinct map-frame maxima of mean-head normalized key cosine. No GT masks enter RGB inference or predictions. Original calibration is unchanged, SHA256 `fc7eed47d4cc9ba6643af85338b4b6913e0e3d8347fad474ad12e2c6aaead138`; low/high thresholds are 0.690481/0.810109. Additional scenes never tune these thresholds.

TUM fr2 uses ROS default pinhole intrinsics (525,525,319.5,239.5) with registered depth and no additional undistortion, as recommended in the [official file-format documentation](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). GT surface visibility remains approximate. MultiReplica follows the existing two-agent canonical protocol.

## Additional quantitative results

| Cached post-RoPE top3 | TUM freiburg2_desk | MultiReplica Apart-2 |
|---|---:|---:|
| Within-frame macro AUROC, both classes present | 0.6913 (22 frames) | 0.7025 (15 frames) |
| Within-frame macro AUROC, at least 20 patches/class | 0.7048 (16 frames) | 0.8067 (9 frames) |
| Pooled patch AUROC | 0.8643 | 0.9746 |
| Unseen-positive pooled AP | 0.7313 | 0.9806 |
| GT-labeled fraction of all patches | 50.13% | 96.58% |
| Decisions among GT-labeled patches | 65.77% | 86.07% |
| Errors among decided GT-labeled patches | 14.63% | 2.92% |
| Known / unseen IoU, abstentions penalized | 0.5188 / 0.4995 | 0.6627 / 0.9066 |
| Exploratory frame-level Spearman correlation | 0.8511 (10 frames) | 0.8995 (24 frames) |

Spearman compares full-image mean support against observed-surface fraction among valid GT patches, retaining frames with at least 50% label coverage. It measures rank association, not calibrated area accuracy. Pooled AUROC includes between-frame familiarity differences. The lower within-frame scores limit claims about precise localization. These few correlated sequences provide preliminary evidence for coarse map support, not statistical proof of generalization or object identity.

## ADT: visualization only, not quantitative efficacy evidence

The converted ADT instance/depth packets omit human silhouettes. A checked human SAM region maps to static fridge, apartment and cabinet IDs. Raw metadata contains Skeleton_T and Skeleton_C human IDs absent from the compact mapping. Filtering 304 static instance IDs does not solve this: background geometry remains behind the visible person. Consequently the stored ADT metrics compare against a digital-twin proxy, not valid current RGB surface labels.

ADT is explicitly `quantitative_status: proxy_only` in manifest, metrics and viewer. Its PNG labels the reference as a twin proxy and warns that humans are omitted. All 24 query predictions and key correspondences are available for qualitative inspection. Do not quote ADT AUC as evidence of dynamic novelty detection. A human-aware, camera-aligned visibility reference is required before such evaluation.

## Implementation and checks

New preparation and frozen-calibration evaluation live in `src/map_support/prepare_additional.py` and `extension.py`. Original `evaluate.py` rejects expanded manifests before writing. Viewer displays evaluation scope, within-frame/pooled metrics and denominators. Run preparation only when intentionally rebuilding inputs; run isolated RGB-only inference for the added manifest, then `extension.py --labels-only`, `extension.py`, and `render.py`.

15 unit tests passed; seven-scene checks validated splits, hook equivalence, finite real keys/scores, dimensions, indices and rotations. All 2,016 mock-DOM viewer combinations and boundary patch interaction passed. Native browser interaction was not verified. Overview figures were visually inspected. Original calibration and original four-scene numerical packets remain unchanged. GPU0 used isolated shadow source and read-only weights; hook pose difference was zero for every added scene. No formal F-18 maturity promotion is claimed.


## Adjustable viewer thresholds

The viewer now provides low/high sliders and numeric inputs (-1 to 1), immediate prediction recoloring, query state counts, and reset to the exact original calibration values. Overrides are kept per feature/conditioning/aggregation choice during the page session, shared across scenes, and cleared by page reload. Crossing thresholds are clamped to preserve low < high. Manual preview uses the embedded display scores; default mode preserves the original saved classifications. Stored evaluation metrics remain explicitly labeled as original frozen-threshold reference metrics, not manual-preview evaluation. No calibration or numerical experiment packets are rewritten. Verified 2,016 mock-DOM combinations plus threshold edits, bounds, blank input, reset and calibration immutability; native browser not tested.
