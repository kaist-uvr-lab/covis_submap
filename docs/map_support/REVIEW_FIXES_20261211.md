# F18 review fixes / F20 prerequisite

2026-12-11. Scope: source-level correction of three findings from R-S-20261211-051310-2b6115-388ed6.

- Dense patch support no longer depends on nonzero spatial means. A pooled frame descriptor is valid only if every head has a nonzero mean; invalid map frames are excluded from this auxiliary baseline. If none remain (or query mean is zero), frame=NaN and frame_valid=false; dense max/topk/provenance are still returned. Classification remains UNCERTAIN and rank metrics report finite-score counts separately from GT coverage.
- Calibration uses identical UTF-8 bytes for save/hash. Old artifacts are NOT silently rewritten.
- New VGGT inference archives per-query joint map pre/post banks alongside query/map IDs, and immediately recomputes saved-key scores/indices. Old archives without these fields are rejected as legacy/unverifiable by the replay checker. No assertion that historical seven-scene banks were recovered.

Validation: original20 +6 added regression cases=26 passed. Observed failures before changes included pooled query/map/both cancellation, absent provenance utilities, and NaN metric propagation.

Public reusable APIs: core.patch_support(query H,Q,D; bank F,H,P,D; topk=3) returns patch max/topk/frame/frame_valid/best_frame/best_patch/mutual. Inputs contain no GT; query and bank may have different patch counts. provenance.save_joint_key_archive serializes Nquery,Nmap,H,P,D banks and Nquery,H,P,D query keys with original frame identities, no map/query overlap; current paired archive writer requires same patch grids. verify_joint_key_archive replays dense scores and indices. Calibration write_json_hashed returns actual file SHA256.

Limitations: original F18 scientific efficacy and ADT proxy limitations unchanged. Runtime kernel equivalence on updated serialization will require versioned GPU inference; code-level UNIT_VERIFIED is not a rerun of all historical experiments. F20 must produce fresh current-map evidence and may not reuse fixed10 scores after adding KFs. F20 promotion still requires its own evidence and review.

Second review fixes: min20 aggregation excludes undefined AUC (count0/null), display packets serialize undefined scores as null and gray uncertain heat, replay rejects missing/version/identity/profile/count/shape corruption. Current suite32 passed; historical artifacts unchanged.

Third review: partial L22 scene availability now explicitly switches selection, calibration, packet and display together to Pi3; actual template functions exercised in Node regression. Suite33 passed.

Nullable summary metrics now format N/A; 34 tests passed including undefined-metric regression. No historical artifact rewrite.

All-unknown GT now returns complete metrics schema with null undefined metrics and zero valid counts/coverage; end-to-end evaluator schema regression included. Suite35 passed.
