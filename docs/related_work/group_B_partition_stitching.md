# 관련연구 감사 — 그룹 B: graph partitioning / submap·chunk 구성 / chunk stitching

- 작성: 2026-12-10, 사실 대조 전용 (신규성 판정 없음)
- 서지 확인: `export.arxiv.org/api/query?id_list=` 로 제목·1저자·버전·comment 를 직접 대조했다. 게재처는 arXiv comment 에 적혀 있을 때만 쓰고, 없으면 "게재처 미확인"으로 둔다.
- 본문 확인: `arxiv.org/html/<ID>` 전문을 텍스트로 바꿔 grep 하고 method 절을 직접 읽었다. 작업 파일은 `D:/AI_Workspace/temp/claude/s/589298738616/scratchpad/rw_B/txt/` 에 있다. HTML 변환 과정에서 일부 표 셀이 사라져, 본문에서 확인되지 않은 표 수치는 "미확인"으로 표시했다.
- 비교 기준은 우리 초안의 세 기여다.
  - **C1**: frozen π³ L31·VGGT global L22 의 per-head Key cosine S^(K)·전체 patch-to-patch attention 질량의 head·query patch 평균 S^(A) 로 covisibility 와 방 분리를 예측한다.
  - **C2**: Wide-Margin Split-or-Keep gate, 재귀 K-way spectral split, top-k bridge frame, Kruskal bridge-weighted MST, 2단 trimmed Umeyama Sim(3).
  - **C3**: KF budget 선택, KV-cache tracking, VPR 없는 방 인식·Out-of-Map·pose-jump 감지.

---

## 1. 서지 확인 결과 (ID·제목·1저자·버전·게재처)

| # | 약칭 | arXiv ID (버전) | 정확한 제목 | 1저자 | comment 상 게재처 |
|---|---|---|---|---|---|
| 1 | Graph3R | 2610.16272v2 | Graph3R: Unifying View Graph Initialization with Feed-Forward Reconstruction | Jingwen Yu | 게재처 미확인 |
| 2 | G3AR | 2609.16603v2 | G3AR: Graph-Guided Neural Visual Geometry for Scalable Multi-Sequence Aerial Registration | Jeng Wen Joshua Lean | SIGGRAPH Asia 2026 Technical Communications |
| 3 | SwiftVGGT | 2511.18290v1 | SwiftVGGT: A Scalable Visual Geometry Grounded Transformer for Large-Scale Scenes | Jungho Lee | 게재처 미확인 (project page 만 있음) |
| 4 | DA-VGGT | 2607.01885v2 | Diversity-aware View Partitioning for Scalable VGGT | Jinsoo Park | ECCV 2026 |
| 5 | MERG3R | 2603.02351v1 | MERG3R: A Divide-and-Conquer Approach to Large-Scale Neural Visual Geometry | Leo Kaixuan Cheng | 게재처 미확인 |
| 6 | S-VGGT | **2603.17625v1** (ID 를 새로 찾음) | S-VGGT: Structure-Aware Subscene Decomposition for Scalable 3D Foundation Models | Xinze Li | ICME 2026 (comment "Accepted by ICME 2026") |
| 7 | VGGT-SLAM++ | 2604.06830v1 | VGGT-SLAM++ | Avilasha Mandal | CVPR 2026 Workshop (VOCVALC) |
| 8 | VGGT-SLAM 1.0 | 2505.12549v2 | VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold | Dominic Maggio | 게재처 미확인 |
| 9 | VGGT-Long | 2507.16443v2 | VGGT-Long: Chunk it, Loop it, Align it -- Pushing VGGT's Limits on Kilometer-scale Long RGB Sequences | Kai Deng | ICRA 2026 |
| 10 | HiP3R | 2610.31635v1 | HiP3R: Hierarchical Pose Graphs for Long-Horizon 3D Reconstruction | Zunnan Xu | "Technical Report", 게재처 미확인 |
| 11 | Scale Anchoring | 2611.06308v1 | Scale Anchoring via Implicit Semantics and Sequence-Consistent Loop Closure for VGGT-Based SLAM | Ziyi Jin | "Submitted to IEEE ICRA 2027" (투고 상태) |
| 12 | VGGT-Motion | **2602.05508v1** (ID 를 새로 찾음) | VGGT-Motion: Motion-Aware Calibration-Free Monocular SLAM for Long-Range Consistency | Zhuang Xiong | **게재처 미확인.** 요청서에는 "ICML 2026"으로 적혀 있지만 arXiv comment 와 본문 어디에도 ICML 언급이 없다 |
| 13 | Light3R-SfM | 2501.14914v1 | Light3R-SfM: Towards Feed-forward Structure-from-Motion | Sven Elflein | 게재처 미확인 |
| 14 | MASt3R-SfM | 2409.19152v1 | MASt3R-SfM: a Fully-Integrated Solution for Unconstrained Structure-from-Motion | Bardienus Duisterhof | 게재처 미확인 |
| 15 | SiLVR | 2502.02657v3 | SiLVR: Scalable Lidar-Visual Radiance Field Reconstruction with Uncertainty Quantification | Yifu Tao | T-RO ("Accepted by T-RO") |
| 16 | Co-VisiON | 2506.16805v3 | Co-VisiON: Co-Visibility ReasONing on Sparse Image Sets of Indoor Scenes | Chao Chen | 게재처 미확인 |
| 17 | CoMo3R-SLAM | **2605.30488v3** (ID 를 새로 찾음) | API 제목: "CoMo3R-SLAM: Collaborative Monocular Dense SLAM with Learned 3D Reconstruction Priors for Outdoor Multi-Agent Systems" / v3 HTML 본문 제목은 "...Multi-Robot Systems" (서로 다름) | Zhihao Cao | 게재처 미확인 (code·project URL 만 있음) |
| 18 (추가) | VGGT-SLAM 2.0 | 2601.19887v2 | VGGT-SLAM 2.0: Real-time Dense Feed-forward Scene Reconstruction | Dominic Maggio | 게재처 미확인 (abs 페이지에 comment 없음) |

ID 오류는 없었다. 요청서에서 ID 가 빠져 있던 세 편(S-VGGT, VGGT-Motion, CoMo3R-SLAM)은 위 굵은 ID 로 찾았다. 게재처 정정이 필요한 곳은 VGGT-Motion 하나다(ICML 근거 없음).

---

## 2. 방법 비교표 (본문 근거와 절·표 번호)

### 2-1. 분할(partition) 신호와 그래프 알고리즘

| 약칭 | backbone | training-free | 분할 신호 | 그래프 알고리즘 | split 기준 / gate | backbone 내부 attention·Key 사용 |
|---|---|---|---|---|---|---|
| S-VGGT | VGGT (VGGT∗) | 예. "no fine-tuning … zero-shot" (§III-A). 분할 행렬은 inference 중 gradient descent 약 10 iter 로 최적화 | VGGT 입력단 DINOv2 patch token 의 frame 평균 cosine S_ij (§II-B, Eq. f_DINO) | soft assignment 를 L_coh + L_bal + L_sharp 로 최적화 (§II-C). spectral·MST·CC 는 없음 | K = min(density, K_max=8). 크기를 균형 맞춘 분할(L_bal). "나누지 않음" 선택지는 없음. density threshold 값은 미확인 | 없음 (DINO token) |
| MERG3R | VGGT, π³, FastVGGT 등 | 예. "training-free" (Abstract, §1) | DINO 유사도 행렬 (§3.2) | 유사도 합 최대 Hamiltonian path 근사 → K-way interleave(비슷한 frame 분산) → 길이 T, overlap O 의 sliding window (§3.2) | 고정 크기 window, gate 없음 | 없음 |
| DA-VGGT | VGGT/VGGT∗. π³, LiteVGGT, FasterVGGT 에도 적용 (Tab. 6) | 예. "training-free and plug-and-play" | encoder patch token 평균 비유사도 δ = 1 − s, seed chunk pose 로 만든 공간 항 ρ, U = δ + ε·ρ (Eq. 1–7) | Kernighan–Lin 식 swap 으로 K-way balanced partition (Alg. 1) | 용량 c 로 K = ⌈N/c⌉. chunk 안의 다양성을 최대화한다. 비슷한 frame 을 묶는 K-means 가 더 나빴다 (Tab. 7–8) | attention entropy 를 분석(§3, Fig. 3)하지만 분할 신호로는 쓰지 않음 |
| Graph3R | π³ | **아니오.** verification head(BCE + supervised contrastive) 와 backbone full-layer LoRA 를 학습 (§3.2, §3.4, §4) | 학습 head 의 pairwise covisibility S_ij | threshold τ_s 를 넘는 edge 로 view graph 를 만든 뒤 connected components (§3.2 "View graph construction"). τ_s 값은 본문에서 미확인 | 고정 threshold. 서로 다른 장면(disjoint scenes) 분리가 목적 | 학습 head 출력이며, attention·Key 를 직접 읽지 않음 |
| G3AR | VGGT, Pi3, DA3 | 예. "no backbone retraining" (§1). 단 외부 UltraVPR, ALIKED+LightGlue 를 씀 | temporal·retrieval(UltraVPR)·propagation 후보 edge 를 USAC/MAGSAC inlier 로 가중: w_ij = \|M̂\|·max(ρ_i, ρ_j), τ = 200 (§3.1) | connected component 마다 weighted METIS + 경계 확장 (§3.2). b_p = 75, b_c = 95, overlap 35 (§4) | 크기 예산 이내 연결 성분은 유지, 초과 시 METIS 분할 (§3.2) | 없음 |
| SwiftVGGT | VGGT (depth head 만 사용) | 예. "fully training-free" (§4.1) | 고정 temporal sliding window (§3.1). KITTI B = 75, Waymo B = 60, O = 30 | 순차 chain + loop edge | 고정 크기 | loop 검출에 "VGGT's DINO patch tokens" 의 정규화·평균·power-norm·PCA whitening descriptor 를 씀 (§3.3). attention·Key 는 쓰지 않음. 정확한 layer 는 미확인 |
| VGGT-Long | VGGT | 명시 문구는 없음. "without requiring retraining" (§4.4) | 고정 길이 L, overlap O 의 sliding window (§3.1) | 순차 chain + loop | 고정 크기 | 없음 (loop 는 외부 SALAD) |
| VGGT-SLAM 1.0 | VGGT | 예. "without any additional training" (§1) | Lucas-Kanade disparity > τ_disparity (25 px, §5.1) 로 keyframe 선택, keyframe w 개가 submap 하나 (§4.1) | 시간 순서 | 고정 w | 없음 (loop 는 SALAD, τ_desc = 0.8) |
| VGGT-SLAM++ | VGGT. retrieval 은 DINOv2·AnyLoc 별도 | 명시 문구는 없음 | frame disparity 기반 submap (§3) | submap covisibility graph: DEM tile + DINOv2 + FAISS-HNSW 투표, τ_s 또는 top-K = 10 (§3) | disparity, 고정 | VGGT 내부 신호는 쓰지 않음 |
| HiP3R | frozen VGGT-Omega 1B / LingBot-MAP | 예. "without additional training or fine-tuning" (Intro) | 고정 sliding chunk C = 60, O = 30 (§3.1, Tab. 10) | chunk-level Sim(3) pose graph (adjacent + loop edge) | 고정 크기 | 없음 (loop 는 SALAD, 0.85, top-5) |
| Scale Anchoring | VGGT (VGGT-SLAM 2.0 기반) | 명시 문구는 없음. 학습 단계도 없음 | keyframe 변위 50 px, submap 당 16 keyframe + 공유 1장 (§III-A) | Sim(3) factor + GTSAM scale graph | 고정 크기 | 직접 읽지 않음. VGGT-SLAM 2.0 의 attention 검증을 이어받았다고 서술 (§II-A, §II-C) |
| VGGT-Motion | VGGT | 명시 문구는 없음. zero-shot 강조 (§4.3) | optical flow 로 static ratio·turning score 를 구해 S/T/L 상태 분류 → turning 구간은 한 submap, linear 구간은 N_max = 12, N_ovlp = 5 (§3.1, §4.1) | 시간축 구간 분할 | flow 상태 threshold (τ_flow = 0.7, τ_static = 0.6, τ_turn = 5, τ_palx = 15) | 없음 |
| Light3R-SfM | DUSt3R 구조 + MASt3R 초기화 + latent global alignment | **아니오.** 100k iter 학습 (App. A), "end-to-end learnable" (§3.3) | encoder token average-pool embedding 의 cosine S (§3.2, Eq. 4) | shortest path tree (SPT). root = argmin_j Σ_i −S_ij (§3.2) | 분할 없음 (spanning tree 한 개) | 학습한 latent attention 이며, frozen attention·Key 신호는 아님 |
| MASt3R-SfM | frozen MASt3R (2-view) | 예. retrieval 이 "training-free" (§4.1) | frozen MASt3R encoder token + ASMK retrieval similarity (§4.1) | FPS keyframe N_a = 20 개 완전 연결 + 나머지 k = 10 NN, 단일 CC 강제 (§4.1) | 분할 없음 (sparse pair 선택) | 없음 (encoder token 을 local feature 로 사용) |
| SiLVR | Nerfacto + lidar | 분할 자체는 학습 없음 (submap 마다 NeRF 학습) | COLMAP feature 공유 개수 = co-visibility metric (§IV-D2) | **Normalised Cuts** (Shi & Malik). Intro 는 "Spectral Clustering" 이라고 표현 (§IV-D2) | submap 수 K 결정 규칙, threshold, 재귀 여부는 본문에서 미확인 | 해당 없음 |
| Co-VisiON | CroCo v2 / MV-DUSt3R + 학습 head | **아니오.** BCE 분류 head 를 학습 (§4.3) | pairwise co-visibility 점수 d_ij, threshold τ → 인접행렬 (§3.1) | 분할 없음. Graph IoU·AUC 로 평가 (§3.2) | — | 없음 |
| CoMo3R-SLAM | MASt3R (MASt3R-SLAM front-end) | 새로 학습했다는 기술 없음. "training-free" 문구는 미확인 | 에이전트 간: MASt3R encoder → HOW head → ASMK retrieval, 양방향 decode match 비율 ≥ 0.1 (§III-B) | 분할 없음 (조각은 agent 별로 주어짐) | — | 없음 |

### 2-2. overlap frame 과 stitching, 데이터, 관련 수치

| 약칭 | overlap / 공유 frame | stitching | 전역 최적화 | 데이터 (장면 종류) | 관련 수치 (본문에서 확인) |
|---|---|---|---|---|---|
| S-VGGT | 모든 subscene 앞에 전역 Frame 0 를 붙임 (Anchor Frame Sharing, §II-D) | **정합 단계가 없다.** 모든 subscene 이 Frame 0 좌표계를 공유 | 없음 | 7-Scenes, NRGBD, ScanNet. room·multi-room 서술 없음 | ScanNet 1000 frame: ATE 0.145 (VGGT∗ 0.190) (Table II, §III-C) |
| MERG3R | window overlap O | 인접 subset (k, k+1) 의 겹친 frame 3D 점으로 Sim(3) 추정, Huber + IRLS (§3.4) | SuperPoint+LightGlue track 전역 BA (§3.5–3.6). 순차 chain 이며 MST 아님 | 7-Scenes, T&T, Cambridge, NRGBD, Zip-NeRF | 정량 표 셀은 미확인. 아래 본문 문장은 확인함 |
| DA-VGGT | 공유 anchor frame 0 | anchor pose 로 SE(3) 정렬만 함 (Eq. 8). Sim(3) 없음 | 없음 | 7Scenes, NRGBD, Bonn, ScanNet-50, TUM-RGBD, T&T | 분할 오버헤드 1000 frame 에서 1초 미만 (Tab. 11) |
| Graph3R | — | 없음. "downstream mapping stage" 에 맡김 (§3.3) | 없음 | GSV-Cities, 360Loc, ETH3D, OpenNavMap 등. 실외·혼합 | GLUEMAP 대비 35.9배 빠름 (§4.3) |
| G3AR | 경계 확장 overlap 35 장 | chunk graph (η_kℓ = \|O_kℓ\|·max w_ij) 의 **maximum spanning tree** 를 CC 마다 뽑고, 공유 image 3D 점으로 **IRLS Sim(3)** (VGGT-Long 방식) 추정 후 tree 경로를 따라 합성 (§3.3) | "neither global pose-graph LM refinement nor post-merge bundle adjustment" (§3.3) | Mill19, UrbanScene3D, MatrixCity. 항공·실외 | Table 1 runtime: Ours+Pi3 9분38초, SwiftVGGT 10분25초, MERG3R+Pi3 21분14초, VGGT-Long 23분50초. ATE 셀은 미확인 |
| SwiftVGGT | O = 30 | depth 를 첫 frame intrinsic 으로 정규화하고 신뢰 점만 골라 Umeyama 1회로 Sim(3) (IRLS 없음, §3.2) | Sim(3) Lie algebra LM (temporal + loop 항, §3.4) | KITTI, Waymo, Virtual KITTI. 실외 주행 | KITTI 00: chunk alignment 293.14→23.18 s, loop detection 52.68→1.19 s (Tab. 1) |
| VGGT-Long | O = L/2 (Tab. 1) | confidence × Huber 가중 IRLS, 반복마다 weighted Umeyama (§3.1) | Sim(3) LM (§3.3) | KITTI, Waymo, Virtual KITTI. 실외 | Sim(3) 정렬 약 0.2 s/chunk (§4.5) |
| VGGT-SLAM 1.0 | 이전 submap 마지막 frame 1장 + loop frame | overlap frame 에서 SL(4) homography 를 RANSAC 으로 추정 (§4.2). Sim(3) 변형도 있음 (§5.1) | SL(4) factor graph LM (§4.4) | 7-Scenes, TUM RGB-D. 실내. 정성 결과로 55 m office corridor loop (Fig. 2) | TUM 평균 ATE 0.053 m (§5.2) |
| VGGT-SLAM++ | 인접 submap | Sim(3) | Sim(3) pose graph + local BA | KITTI, TUM, 7-Scenes, Virtual KITTI, EuRoC, 자체 데이터 | VGGT-SLAM 대비 ATE 감소: KITTI 20%, TUM 45%, 7-Scenes 5% (§4) |
| HiP3R | O = 30 + loop 쌍 양 끝 20 frame | confidence 가중 IRLS (weighted Umeyama + Huber) (§3.2) | Stage I chunk Sim(3) pose graph, trust-region. Stage II frame SE(3) (§3.3) | 61 시퀀스: 7-Scenes, NRGBD, ETH3D, T&T, KITTI, VBR, Oxford Spires | 7-Scenes / NRGBD native ATE 0.037 / 0.019 m. 다중 방 실내 데이터 없음 |
| Scale Anchoring | 공유 1장 | direct Sim(3) factor (§III-D) | GTSAM scale graph + Sim(3) | TUM fr1 9개, OpenLORIS, Clio (Apartment·Cubicle·Office), LaMAR, ADVIO | TUM 평균 ATE 0.1018→0.0451 m (Tab. I) |
| VGGT-Motion | N_ovlp = 5 | 공유 anchor 픽셀 대응으로 Sim(3), Huber, inlier ratio < τ_in 이면 버림 (§3.2) | submap Sim(3) pose graph, Huber + LM (§3.3) | KITTI, Waymo, 4Seasons, Complex Urban, A2D2. 실외. 부록에 TUM-Mono | VGGT-Long 대비 총 처리시간 18–36배 단축 (§4.4) |
| Light3R-SfM | tree edge 마다 pairwise | SPT 를 BFS 로 돌며 pairwise pointmap 을 rigid Procrustes 로 누적 (§3.3) | BA 없음 | T&T, CO3Dv2, Waymo | Tab. 5(b), T&T, RRA@5/RTA@5: SPT 52.4/53.1, **MST 44.4/39.5**, GT-overlap Oracle 52.8/53.8 |
| MASt3R-SfM | pair 단위 | scaled rigid coarse 정렬 → BA 류 refinement (§4.3–4.4) | 있음 | T&T, ETH3D, CO3Dv2, RealEstate10K, MIP-360, LLFF, InLoc/Aachen | App. F, Table 11: kinematic tree 로 star, maximum spanning tree, hierarchical clustering 을 비교 (hierarchical 이 가장 좋음) |
| SiLVR | 경계는 uncertainty 로 처리 | **Sim(3) 정합이 필요 없다.** 모든 submap 이 전역 SLAM+COLMAP 궤적을 공유 | 분할 전에 COLMAP BA | HBAC, FSC, ROQ, Bodleian (Oxford, 실외·건물 복합). 관련연구에서 "multi-room indoor environments" 를 언급하지만 평가 장면은 실외 대규모 | 거리 기반 분할과 Fig. 11 로 정성 비교 (§VI) |
| Co-VisiON | — | 없음 | — | Gibson, HM3D (Habitat, 실내 다층 집). 시나리오당 평균 14장 | GPT-4o 와 Covis 가 상위 (§5) |
| CoMo3R-SLAM | agent 간 match | component 가 처음 연결될 때 matched 3D point 로 Umeyama Sim(3), 64개 미만이면 endpoint transform (§III-C) | keyframe Sim(3) pose graph LM-IRLS (§III-D) | T&T, Waymo (2 agent 로 나눔), Oxford Spires, iPhone/drone. 실외 | inter-agent LC 를 빼면 ATE +48.5% (Barn), +41.8% (Truck) (Tab. IV) |

### 2-3. 방(room)·실내 다중 공간에 대한 원문 서술 (확인한 문장만)

- **MERG3R App.** (Zip-NeRF 장시퀀스, 본문 L1188 부근): "$\pi^{3}$ incorrectly merges two distinct rooms, resulting in severe overlapping artifacts."
  - MERG3R 자신이 아니라 **π³ 단독 실행**을 기술한 문장이다.
- **MERG3R §13 Limitations**:
  - "This issue is particularly pronounced in large-scale indoor scenes with wide baselines or severe occlusions. MERG3R typically performs better on outdoor scenes."
  - "When scenes contain large texture[-less] regions or overly similar images from different places, DINO embeddings may become less discriminative. This can result in suboptimal clustering, where geometrically related images are split across different groups or unrelated images are merged together."
- **SiLVR §IV-D2**: "images that are co-visible are grouped together, and image pairs that have less visual overlap are identified as the submap boundary."
- **VGGT-SLAM 2.0 §IV-B**: Clio apartment·cubicle·office 장면의 예시가 있다. SALAD 가 "similarly looking office cubicles" 를 잘못 매칭한 사례에서 layer-22 match score 는 0.550 이었다 (Fig. 5).
- S-VGGT, DA-VGGT, Graph3R, G3AR, SwiftVGGT, VGGT-Long, HiP3R, VGGT-Motion, Light3R-SfM, MASt3R-SfM, CoMo3R-SLAM 에서는 room 분리나 open-space 를 다룬 서술을 찾지 못했다(grep 기준). Co-VisiON 본문에는 "room" 이라는 단어가 나오지 않는다.

---

## 3. 논문별 "가장 가까운 기여 / 같은 점 / 다른 점" (사실만)

**S-VGGT (2603.17625)**
- 가장 가까운 기여: C2 (분할 단계). C1 과는 신호 종류가 다르다.
- 같은 점: training-free 이다. frozen VGGT 안의 feature 로 frame 쌍 cosine 을 계산해 K-way 로 분할한다. ScanNet 을 쓴다.
- 다른 점:
  - 신호가 DINOv2 patch token 평균이며, aggregator layer 의 Key·attention 이 아니다.
  - 목적 함수가 크기 균형(L_bal)과 전역 평균 유사성(L_coh)이다.
  - keep 선택지(gate)가 없다.
  - stitching 없이 Frame 0 를 공유한다.
  - 본문에 room 분리나 multi-room 평가에 대한 서술이 없다.

**MERG3R (2603.02351)**
- 가장 가까운 기여: C2.
- 같은 점: training-free 이고 π³ 를 지원한다. overlap frame 3D 점으로 Sim(3) 를 추정한다.
- 다른 점:
  - DINO 유사도로 순서를 만든 뒤 고정 window 로 자르며, gate·spectral 이 없다.
  - 정합은 순차 chain + Huber·IRLS + 전역 BA 다(MST 아님).
  - 실내 대규모 장면이 약점이라고 스스로 적었다(§13).

**DA-VGGT (2607.01885)**
- 가장 가까운 기여: C2 (분할).
- 같은 점: training-free 이고 frozen encoder cosine 으로 VGGT/π³ 입력을 그래프 분할한다.
- 다른 점:
  - chunk 안의 **비유사도(다양성)를 최대화**하는 balanced partition 이다.
  - 비슷한 frame 을 묶는 K-means 가 더 나빴다고 보고했다(Tab. 7–8).
  - SE(3) anchor 정렬만 하고 MST·bridge 가 없다.

**Graph3R (2610.16272)**
- 가장 가까운 기여: C1 (π³ 기반 pairwise covisibility), C2 (그룹 분할).
- 같은 점: π³ feature 에서 pairwise covisibility 를 얻어 view graph 로 그룹을 나누고 그룹별로 decode 한다.
- 다른 점:
  - head + full-layer LoRA 를 학습한다.
  - 고정 threshold + connected components 를 쓴다.
  - 대상이 서로 다른 장면(disjoint scenes)이다.
  - stitching 이 없고 실외 데이터다.

**G3AR (2609.16603)**
- 가장 가까운 기여: C2 (MST stitching).
- 같은 점:
  - training-free 이다.
  - chunk graph 의 maximum spanning tree 를 따라 pairwise Sim(3) 를 합성하고, 전역 LM·BA 를 쓰지 않는다.
  - MERG3R+Pi3 를 baseline 으로 쓴다.
- 다른 점:
  - edge 신호가 외부 VPR(UltraVPR) + ALIKED/LightGlue 기하 검증 inlier 수다.
  - 크기 예산 기반 유지 조건은 있으나, 내부 Key contrast·attention ratio 기반 약한 경계 게이트와 재귀 spectral 분할은 사용하지 않는다.
  - Sim(3) 를 IRLS 로 추정한다.
  - 데이터가 항공·실외다.

**SwiftVGGT (2511.18290)**
- 가장 가까운 기여: C3 (외부 VPR 없는 loop), C2 의 Umeyama Sim(3).
- 같은 점:
  - training-free 이다.
  - VGGT 가 이미 계산한 표현(DINO patch token)으로 loop 를 검출해 외부 VPR 을 대체한다.
  - Umeyama 로 Sim(3) 를 추정한다.
- 다른 점:
  - descriptor 가 DINO patch token 평균(+whitening)이며 per-head Key·attention mass 가 아니다.
  - 분할이 시간 고정 window 다.
  - 실외 주행만 다룬다.

**VGGT-Long (2507.16443)**
- 가장 가까운 기여: C2 (stitching).
- 같은 점: 재학습 없이 overlap 기반 weighted Umeyama 계열 Sim(3) 를 쓴다.
- 다른 점:
  - 고정 window 이고 외부 SALAD 를 쓴다.
  - 전역 Sim(3) LM 을 쓴다.
  - 실외 km 규모다.

**VGGT-SLAM 1.0 (2505.12549)**
- 가장 가까운 기여: C2 (submap 정렬), C3 (KF 선택과 대조).
- 같은 점: training-free 이고 실내(TUM, 7-Scenes)를 다루며, submap 추론 후 전역 정렬한다.
- 다른 점:
  - KF 는 LK disparity, submap 은 고정 w 다.
  - 정렬은 SL(4) factor graph 다.
  - 외부 SALAD 를 쓴다.

**VGGT-SLAM++ (2604.06830)**
- 가장 가까운 기여: C2 (submap covisibility graph).
- 같은 점: submap 을 노드로 하는 covisibility graph 와 Sim(3) 를 쓴다.
- 다른 점:
  - covisibility 를 DEM + DINOv2 + AnyLoc 외부 파이프라인으로 계산한다.
  - graph 는 loop 검색용이며 분할에 쓰지 않는다.

**HiP3R (2610.31635)**
- 가장 가까운 기여: C2 (stitching).
- 같은 점: frozen 모델에 학습 없이 chunk Sim(3) 를 붙이고 Umeyama(IRLS)를 쓴다.
- 다른 점:
  - 고정 chunk 와 외부 SALAD 를 쓴다.
  - 전체 pose graph + frame SE(3) 2단계로 푼다.
  - 다중 방 실내 데이터가 없다.

**Scale Anchoring (2611.06308)**
- 가장 가까운 기여: C3 (VGGT attention 기반 loop 검증 계보), C2 (Sim(3)).
- 같은 점: 실내 데이터(Clio 등)를 쓰고, VGGT-SLAM 2.0 의 attention 검증을 이어받는다.
- 다른 점:
  - 고정 16 keyframe submap 이다.
  - loop 후보 검색은 외부 SALAD 다.
  - spectral·gate·MST 가 없다.

**VGGT-Motion (2602.05508)**
- 가장 가까운 기여: C2 (적응형 분할 + Sim(3)).
- 같은 점: 고정 크기 대신 적응형으로 submap 경계를 정하고, Sim(3) pose graph 를 쓴다.
- 다른 점:
  - 분할 신호가 optical flow 운동 상태이고 시간축 구간 분할이다.
  - 외부 SALAD 를 쓴다(본문은 "Koo et al., 2023" 으로 인용하는데, 참고문헌의 그 항목 제목은 "Salad: part-level latent diffusion for 3d shape generation and manipulation" 이다).
  - 실외 주행이다.

**Light3R-SfM (2501.14914)**
- 가장 가까운 기여: C2 (tree 기반 정합).
- 같은 점: 모델 내부 feature 의 pairwise similarity 로 spanning tree 를 만들어 tree 를 따라 정합하고, MST 와 비교했다.
- 다른 점:
  - 학습 기반이다.
  - SPT 를 채택했다(MST 44.4/39.5 < SPT 52.4/53.1, Tab. 5b).
  - rigid Procrustes 이고 submap 분할이 없다.

**MASt3R-SfM (2409.19152)**
- 가장 가까운 기여: C1 (frozen 3D 모델 내부 feature 로 co-visibility graph 구성).
- 같은 점: frozen 모델 내부 feature 로 학습 없이 co-visibility graph 를 만들고 외부 retrieval 과 비교했다(Table 6).
- 다른 점:
  - encoder token + ASMK codebook 을 쓴다.
  - 2-view 모델이다.
  - 분할·gate 가 없고 BA 를 쓴다.

**SiLVR (2502.02657)**
- 가장 가까운 기여: C2 (co-visibility graph 의 spectral 분할).
- 같은 점: co-visibility 가중 이미지 그래프를 Normalised Cuts 로 잘라, overlap 이 적은 쌍이 submap 경계가 되게 한다.
- 다른 점:
  - co-visibility 가 COLMAP feature 공유 수다.
  - feed-forward 3D 모델을 쓰지 않는다.
  - K 결정 규칙·gate·재귀 여부가 미확인이다.
  - 전역 궤적을 공유해 Sim(3) stitching 이 없다.
  - lidar 를 쓰고 실외 대규모다.

**Co-VisiON (2506.16805)**
- 가장 가까운 기여: C1 (실내 pairwise covisibility 예측).
- 같은 점: 실내 장면의 pairwise co-visibility 를 그래프로 평가하고 DUSt3R 계열을 판정에 쓴다.
- 다른 점: 학습 head, 희소 view(평균 14장) benchmark 이며 분할·stitching 이 없다.

**CoMo3R-SLAM (2605.30488)**
- 가장 가까운 기여: C2 (조각 간 Umeyama Sim(3)).
- 같은 점: 독립 좌표계의 map 조각을 matched 3D point Umeyama Sim(3) 로 잇는다.
- 다른 점:
  - multi-agent 실외 SLAM 이다.
  - 분할 단계가 없다.
  - ASMK retrieval + dense match 검증을 쓴다.
  - 전역 pose graph 를 쓴다.
  - trimmed 2단 Umeyama 기술은 미확인이다.

---

## 4. 기여별 최근접 (사실 기준 목록)

**C1** — frozen 3D 모델 내부 신호로 pairwise covisibility 와 방 분리를 판정
- **VGGT-SLAM 2.0 (2601.19887)**:
  - VGGT **layer 22** 의 attention 을 읽는다. Q·K 를 **head 평균**해 softmax ratio γ_t 를 만들고, 그 상위 25% 평균 α_match 로 두 이미지 overlap 을 판정한다(Eq. 5–6, §IV-B). 임계는 0.85 이다.
  - 논문은 "analysis holds for an arbitrary number of frames passed to VGGT" 라고 적고, retrieval 검증을 위해 두 이미지(query, retrieved) 경우에 집중한다(§IV-B).
  - 용도는 SALAD 후보의 loop 검증이며 분할에는 쓰지 않는다.
  - layer 22 가 frame attention 인지 global attention 인지는 본문에 적혀 있지 않아 미확인이다.
- **MASt3R-SfM**: frozen MASt3R encoder token + ASMK 로 co-visibility graph 를 만든다.
- **Graph3R**: π³ 위에 학습한 covisibility head 를 쓴다.
- **Co-VisiON**: 실내 covisibility benchmark 이며 학습 head 를 쓴다.
- **S-VGGT·DA-VGGT·SwiftVGGT**: VGGT 내부 DINO/encoder token 평균 cosine 을 쓴다.

**C2-a** — 분할 (gate / 재귀 spectral)
- **SiLVR**: co-visibility graph 에 Normalised Cuts 를 쓴다(비 feed-forward).
- **S-VGGT**: DINO cosine 기반 balanced K-way 분할.
- **DA-VGGT**: diversity 를 최대화하는 KL-swap 분할.
- **G3AR**: 크기 예산 이내 연결 성분은 유지하고, 초과 시 METIS로 분할한다(§3.2).
- **Graph3R**: threshold 후 CC.
- **MERG3R**: Hamiltonian ordering 후 window.
- **VGGT-Motion**: flow 상태로 시간 구간 분할.
- G3AR의 크기 기반 유지 조건이 존재한다. 이 그룹 18편의 본문 grep 범위에서 찾지 못한 것은 내부 Key contrast와 attention ratio를 결합한 약한 경계 Split-or-Keep 조건이며, 일반적인 keep gate가 없다는 뜻은 아니다.

**C2-b** — stitching (MST + Sim(3))
- **G3AR**: chunk graph maximum spanning tree + IRLS Sim(3), 전역 LM·BA 없음.
- **Light3R-SfM**: SPT vs MST 비교.
- **MASt3R-SfM**: kinematic tree 로 star, MST, hierarchical 을 비교.
- **MERG3R**: 순차 IRLS Sim(3) + BA.
- **VGGT-Long·HiP3R**: weighted Umeyama/IRLS + pose graph.
- **SwiftVGGT**: Umeyama 1회.
- **CoMo3R-SLAM**: Umeyama.
- **VGGT-SLAM 1.0/2.0**: SL(4).

**C3** — VPR 없는 재방문·검증, KF·KV
- **SwiftVGGT**: VGGT 의 DINO patch token descriptor 로 외부 VPR 을 대체한다.
- **VGGT-SLAM 2.0**: 외부 SALAD 후보를 layer-22 attention 으로 검증한다. 후보 검색 자체는 SALAD 다.
- **Scale Anchoring**: VGGT-SLAM 2.0 의 검증을 이어받는다.
- **KF 선택**: VGGT-SLAM 1.0 은 LK disparity 25 px, VGGT-SLAM 2.0 은 50 px, VGGT-Motion 은 flow parallax 를 쓴다.
- **RetrieveVGGT (2605.09644)**: 범위 밖. 아래 §5 참조.

---

## 5. 이번 검색으로 추가한 논문 (검증됨)

| 약칭 | ID / 서지 | 확인 범위 | 사실 요약 | 가장 가까운 기여 |
|---|---|---|---|---|
| VGGT-SLAM 2.0 | arXiv 2601.19887v2, "VGGT-SLAM 2.0: Real-time Dense Feed-forward Scene Reconstruction", Dominic Maggio, Luca Carlone (MIT). 게재처 미확인 | 본문 HTML §III–IV 를 직접 읽음 | 아래 목록 참조 | C1, C3 (분할에는 쓰지 않음) |
| From images to rooms | Z. Zivkovic, O. Booij, B. Kröse, *Robotics and Autonomous Systems*, 2007, DOI 10.1016/j.robot.2006.12.005 (Crossref·Semantic Scholar 서지 확인) | **본문·초록 미확인** (closed access, 초록 비공개) | 제목과 서지만 확인했다. 방법(appearance graph 의 spectral clustering 으로 방 단위 분할)은 원문 대조 전이라 미확인 | C2-a (고전 계보 후보) |
| Hierarchical map building and planning based on graph partitioning | Z. Zivkovic, B. Bakker, B. Kröse, ICRA 2006, DOI 10.1109/ROBOT.2006.1641808 | **본문 미확인** (closed access) | 제목·서지만 확인 | C2-a (고전 계보 후보) |

VGGT-SLAM 2.0 확인 사항:
- **attention 신호**: VGGT **layer 22** attention 을 쓴다. 근처 layer 21·23 에서는 "spotlight" 가 뚜렷하지 않다고 적었다(Fig. 4). Q·K 는 **head 평균**이다.
- **점수**: α_match = 상위 25% γ_t 의 평균이다(Eq. 5–6). SALAD 임계 0.95 로 후보를 넓게 잡은 뒤, α_match 임계 0.85 로 검증한다(§V).
- **loop 처리**: loop 마다 2-frame submap 을 만든다(§IV-C).
- **정렬**: 전역 최적화는 SL(4) GTSAM 이다.
- **submap 구성**: keyframe 은 disparity 50 px 로 고르고 submap 크기는 고정이다.
- **결과**: TUM 평균 4.1 cm, VGGT-SLAM 대비 약 23% 감소. Clio apartment·cubicle·office 예시가 있다.

### 범위 밖 — 다른 그룹 확인 필요 (전수 추출하지 않음)
- **RetrieveVGGT** (arXiv 2605.09644v1)
  - 제목: "RetrieveVGGT: Training-Free Long Context Streaming 3D Reconstruction via Query-Key Similarity Retrieval".
  - StreamVGGT 기반이다. 첫 global attention layer 의 mean-pooled query 를 history frame descriptor 와 비교해 frame 을 고르고, 고른 index 의 KV history 를 전 layer 에서 재사용한다(§3).
  - C1·C3(KV-cache) 와 관련된다.
- **RobustVGGT** = arXiv **2512.04012**, "Emergent Outlier View Rejection in Visual Geometry Grounded Transformers", 1저자 Jisang Han. project page 이름이 RobustVGGT 다. 게재처 미확인.
  - 초록: VGGT 의 특정 layer 가 distractor(overlap 없는) 이미지를 억제하는 성질을 보인다고 하고, 이를 fine-tuning 없이 outlier-view rejection 에 쓴다.
  - Graph3R §2.2 의 소개: "selects views using VGGT's latent features and reruns the feed forward model on the selected views".
  - C1 과 관련된다. 본문은 읽지 않았으며, 어느 layer·어떤 통계를 쓰는지는 미확인이다.
- arXiv API 가 이 세션 후반에 HTTP 429 로 막혔다. 그래서 VGGT-SLAM 2.0·RetrieveVGGT·RobustVGGT 서지는 arxiv.org/abs 페이지의 citation meta 로 확인했다.
- 추가 키워드 검색(covisibility 기반 feed-forward 분할, spectral room segmentation)은 API 대신 arxiv.org/search(abstract) 로 4건을 돌렸다.
  - 결과는 VGGT-SLAM++·VGGT-Motion(이미 목록에 있음)뿐이었다.
  - 새로 찾은 논문은 위의 VGGT-SLAM 2.0, RetrieveVGGT, RobustVGGT, 고전 2편(Crossref) 이 전부다.

---

## 6. 미확인 목록

- **게재처 미확인**: Graph3R, SwiftVGGT, MERG3R, VGGT-SLAM 1.0, HiP3R(Technical Report), Light3R-SfM, MASt3R-SfM, Co-VisiON, CoMo3R-SLAM, VGGT-Motion(ICML 2026 근거 없음). Scale Anchoring 은 ICRA 2027 투고 상태다.
- **CoMo3R-SLAM**: 제목이 API("Multi-Agent Systems")와 v3 HTML 본문("Multi-Robot Systems")에서 다르다.
- **표 수치**: MERG3R, DA-VGGT, G3AR(ATE), Co-VisiON 의 표 셀 수치는 HTML 변환에서 확인하지 못했다. 인용하려면 PDF 로 대조해야 한다.
- **S-VGGT**: density threshold 값.
- **Graph3R**: verification head 입력 feature 가 π³ 의 어느 layer 인지.
- **SwiftVGGT**: loop descriptor 를 뽑는 정확한 layer. 본문 표기는 "DINO patch tokens" 뿐이다.
- **SiLVR**: Normalised Cuts 의 submap 수 K 결정 규칙, 재귀 여부, threshold.
- **VGGT-Motion**: flow 추정기 이름.
- **CoMo3R-SLAM**: "training-free" 명시 문구, trimmed 2단 Umeyama 여부.
- **Scale Anchoring**: 데이터가 다중 방을 포함하는지.
- **VGGT-SLAM 1.0**: 다중 방 분리 평가.
- **VGGT-SLAM 2.0**: layer 22 가 frame attention 인지 global attention 인지.
- **Graph3R**: τ_s 값. fork 가 0.5 라고 보고했지만 본문 grep 에서 찾지 못했다.
- **Zivkovic 계열 고전 논문 두 편**: 본문 방법 전체(closed access).


> 2026-12-11 정의 보완: S^(A)는 전체 패치 질량의 프레임 쌍 신호이며, top-k는 bridge 선택 시 상대 클러스터 프레임 점수에 적용되는 별도 집계다.
