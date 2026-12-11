# F-18 / T-19: provide region evidence for Paper1 H improvement

Corrected at the user's direction: the earlier standalone Paper2 3D-point-validation expansion was an assistant misinterpretation and is superseded. This path is retained so existing task links resolve.

The implementation owner is **Paper1 F-05 / T-08**. Paper2 F-18 provides patch-level MAP_SUPPORTED / UNSUPPORTED_CANDIDATE / UNCERTAIN evidence and map-frame/patch correspondence provenance. Paper3 F-11 contributes object-mask-conditioned correspondence and SAM region proposals. H optimization, static-anchor validation and acceptance decisions belong to Paper1.

For H, use geometrically verified existing-map anchors from supported query regions. New-region candidates without existing-map anchors must not be forced into correspondences; this is about H observability, not declaring their points wrong. Mixed old/new frames may still contribute valid supported-region correspondences. Moving objects and unresolved matches are not static H anchors.

User-corrected layer profiles: Pi3 object L27 Q/K MMQK with map L31 K-K; VGGT object L12 Q/K/K with map L22 K-K. The recent F11 Pi3 L31 SAM pilot is an additional comparison, not the complete object-layer catalog. Scores are correlated and are not independent correctness probabilities.

Detailed plan: [Paper1 region/object H plan](D:/AI_Workspace/paper1_multidevice_align/src/benchmark/hololens_h/H_REGION_OBJECT_PLAN.md).

T-19 scope: expose reusable F18 patch evidence to that Paper1 comparison, retain no-GT-inference and frozen calibration rules, and address existing F18 review findings before relying on its core. No independent point-cloud validation feature, new GPU result or feature promotion is claimed. Task scope was corrected through MCP plan application using the user's explicit scope correction, without an independent plan review.
