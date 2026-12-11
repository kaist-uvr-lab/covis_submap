# F-18 implementation plan / 2026-12-11

Follow-up **F-18 / T-19**, corrected per user: [provide region evidence to Paper1 H](POINT_VALIDATION_PLAN.md). Paper1 F-05/T-08 uses supported/new/uncertain patch signals with Paper3 F-11 object correspondence. This is not a standalone Paper2 point-validation expansion. Implementation and efficacy evaluation pending.

User approved implementation and visualization on TUM and Replica. Use executing-plans inline; final fresh-context review required. Research pilot, not full F-18 efficacy validation.

- Implement/test pure core: normalized head-mean K-K max, top3 distinct-map-frame aggregation, mutual readout and raw best frame/patch provenance. Frame-constant baseline. No GT input.
- Implement/test evaluation-only current-surface visibility via metric GT backprojection and depth-consistent reprojection into declared map frames. Values1 supported,0 unseen,-1 unknown. Invalid depth, inconsistent foreground projection, mixed patches unknown. Static-scene assumption explicit; no dynamic claims in this run.
- Fixed four-scene protocol: TUM fr3_cabinet and Replica Office-0 calibration; TUM fr3_long_office_household and Replica Apart-1 evaluation. Each uses canonical96 uniformly sampled frames, map first10, query24 evenly sampled from remaining86. Model input336x252 TUM,336x196 Replica. Top3 support primary, max and frame-constant baselines; pre/post RoPE; independent single-query no-cache descriptor comparison.
- Gate calibration: low threshold 10th percentile supported calibration scores; high threshold90th percentile unsupported scores; if crossed use center +/- .02. Frozen pooled calibration, same parameters applied to both evaluation scenes; this is a heuristic, not guaranteed probability calibration. Retain three states and coverage/error rates.
- GT labels: pixel valid depth .1..10m; depth tolerance max(.08m,.05*z) TUM, max(.03m,.02*z) Replica; patch valid-label coverage>=.8, supported fraction>=.8 ->1, <=.2 ->0, elseunknown. Mixed patches and missing-depth comparisons excluded, coverage reported. GT is not model input or prediction validity mask.
- Run isolated GPU0 with shadow source snapshot, network none and read-only weights. Capture hook equivalence and pre/post keys; no existing GPU1 changes. Keep local runtime/cache on D:.
- Deliver all-query interactive HTML with current RGB, support heat, three-state overlay, GT overlay and clicked best-map patch; static contact sheets, metrics, raw data/features/config/provenance. No best-result filtering.
- Test numerical functions and artifacts; independent review; preserve prior src/vis_pca/render_patch_pca_figure.py edits.

Limitations: four sequences, not full dynamic evaluation; geometric GT is depth-derived approximate visibility, not manually certified ground truth. No-cache query features are an ablation of query conditioning against the same map descriptors, not an end-to-end no-cache mapping method. Fixed10 map bank; larger-bank robustness and additional motion-aware labels remain future work.
