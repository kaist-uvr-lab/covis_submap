# F20: causal KF policy and replay audit

Stage A: deterministic causal F18-evidence KF policy and auditable contracts. Stage B: actual Pi3/VGGT mapping time and four-metric evaluation pending separate execution protocol. No measured quality preservation claimed.

This module consumes typed patch scores, and does not run F18, Pi3, VGGT, tracking, rendering, or metrics. UNIT_VERIFIED concerns synthetic logic only. Hashes are checked for format, not authenticated. All audit outputs retain `provenance_verified=false` and `research_certified=false`.

Support ratios do not guarantee a connected KF graph. Bootstrap connectivity, edge definitions and handling of disconnection are Stage B acceptance requirements. Replay covers contiguous input-list ordinals only, with min_gap measured in input positions, not original source indices. Direct observe permits increasing gaps, but those streams are outside the replay contract. Historical profile and input-mode constancy is enforced by replay only; online callers must freeze them independently.

`observe` bootstraps four frames, then adds a KF when enough patches are new candidates, enough remain supported by the current map, uncertainty is acceptable, temporal spacing is sufficient, and the KF budget is not exhausted. A new candidate is a low-support patch, not proven geometric novelty. Defaults are UNVALIDATED_DEFAULT; they are not recommended thresholds. Every accepted or skipped candidate enters processed history; only selected KFs change the map version. Future-conditioned and stale-map evidence is rejected.

`consensus` accepts one Pi3 L31 and one VGGT L22 source with matching frame geometry, grid, and map identities. Model preprocessing hashes may differ. Shared supported/new labels are retained; disagreement is uncertain. Real geometric grid correspondence must be checked before enabling this mode.

`protocol.make_split` returns source integer indices: 108 sampled frames, 96 input and 12 disjoint held-out frames. Resolve these through the source manifest to canonical string frame IDs. `uniform_ids` returns positions within the input list, not source indices. State, Evidence, replay and measurement envelopes use only canonical string IDs.

`replay` accepts rows with frame_id, ordinal, evidence, and requires a previously sealed expected_evidence_sha digest. Bootstrap evidence is None; later it is one Evidence or a pair of Evidence objects, with homogeneous mode across the stream. It recomputes decisions and verifies final KF identities and the declared input digest. Backbone profiles remain constant except per-query frame_sha. It cannot prove that scores came from a real backbone or causal map; a caller who changes both input and digest defeats provenance assurance, which is explicitly not provided here.

`quality_gate` consumes comparable measurement envelopes. It requires all input poses and held-out renders, matching single-global-Sim(3) alignment, renderer, split, backbone and timing scope. ATE tolerance is max(1 cm, 10% of reference), PSNR loss 0.5 dB, SSIM loss 0.01, LPIPS rise 0.02. These are provisional experimental tolerances. Numeric success additionally requires fewer KFs and shorter mapping time. It does not certify measurement provenance. Perfect PSNR is represented by psnr_perfect=true and psnr_db=null.

The reference must contain every input as a KF; partial references are INCOMPLETE. `quality_gate_f20` additionally requires the 96-input/12-held-out protocol. NumPy integer and floating scalars in declared evidence are serialized as Python numbers. Their values are retained; this does not authenticate F18 provenance.

## Stage B remains blocked

- Working target: local rgbd_dataset_freiburg2_desk (fr2/desk), explicitly stated after the user ended the dataset-name clarification. No silent fr2/desk2 alias is recorded. No experiment has run yet.
- Corrected execution plan and independently frozen acceptance contract must be approved, including a real integration command and ledger dependencies F-11B and F-18.
- Real causal score dry-run must select 4<K<96 on at least one scene. Static historical F18 scores with unrelated map snapshots cannot stand in for a causal stream.
- Bootstrap, skip, ADD/rebuild and query adapter consistency and backbone geometric grid correspondence must be validated.

Reference is the same-backbone full-96 map. Uniform matched-K is an additional baseline. F-11B supplies non-KF/full-stream poses. F-18 v0.1.0 UNIT_VERIFIED supplies score semantics; receipt R-S-20261211-062632-d30115-ab55d8 covers source verification, not rerunning historical GPU artifacts. Stage A has no runtime imports from either feature, but declares F-18 as a data-contract dependency in the ledger.

Mapping time means CUDA-synchronized Pi3/VGGT mapping execution. Stage B must pin inclusion boundaries and separately report selector, preprocessing, loading, I/O and full pipeline time. Timing repeats must not change causal geometry or be counted as additional mapping work. No GPU experiment or four-metric efficacy result is supplied here.
