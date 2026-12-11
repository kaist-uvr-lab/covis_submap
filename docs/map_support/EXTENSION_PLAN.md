# F-18 frozen-calibration expansion — 2026-12-11

User explicitly selected TUM freiburg2_desk (not freiburg1_desk2). Add this, ADT multiskeleton_party_seq102_M1292 kitchen and MultiReplica Apart-2. Retain Apart-1 and all prior scenes in the viewer.

Keep original readout, first10 map /24 query sampling, fixed calibration file byte-for-byte. Original artifact manifests/calibration/metrics/viewer are saved under results/before_extension. SHA256 of calibration: fc7eed47d4cc9ba6643af85338b4b6913e0e3d8347fad474ad12e2c6aaead138.

TUM fr2 uses dataset-recommended ROS default pinhole intrinsics for pre-registered depth, no extra undistortion; approximate visibility GT caveat retained. ADT retains existing CW90 and mm-to-meter scale, reads intrinsic.txt, uses annotated static instance IDs via compact ID mapping for EVALUATION ONLY. Dynamic, unannotated and ID0 pixels are unknown in both map and query GT. Model RGB and feature bank are unmasked.

Correction after inspecting converted annotations: human silhouettes are absent from the ADT compact instance/depth packets; pixels on people retain static background IDs. Static-ID filtering therefore does NOT remove human occlusion. ADT is qualitative/proxy-only and excluded from quantitative efficacy evidence. Display this limitation in viewer and PNG. Preserve all methods and all query frames. Use dedicated extension.py so existing calibration is loaded/hashed rather than refitted. Original evaluate.py now rejects expanded manifests before writing labels or refitting calibration.

Secondary exploratory coarse statistic, declared before additional scores are inspected: Spearman correlation of each frame's full-image mean support with observed-surface fraction among valid GT patches, restricting frames to at least50% GT label coverage and at least3 nonconstant observations. Report retained frame count; this measures rank association, not calibrated area prediction or dynamic-object novelty.

Validation: red/green tests for immutable static evaluation mask, frozen calibration hash rejection, coarse statistic missing-coverage behavior; existing tests; 7-scene real artifact checks; all viewer combinations; independently inspect images and review changes. No evidence selected solely because it supports the hypothesis. Scoped files only; preserve prior vis_pca edits. Execute with executing-plans workflow and independent final review.
