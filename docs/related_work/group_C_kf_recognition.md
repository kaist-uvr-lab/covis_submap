# 관련연구 감사 — Group C: KF/view selection · 3D FM 기반 place recognition · failure/OOD detection · low-covis failure 근거

- 작성일: 2026-12-10
- 범위: 사용자 지정 11편 + 추가 검증 5편 (총 16편)
- 원칙: 사실만 기록한다. 신규성 판정은 하지 않는다. 확인 못 한 항목은 "미확인"으로 적는다.
- 검증 방법
  - 지정 11편: `export.arxiv.org/api/query?id_list=` 로 제목·제1저자·버전·comment 를 대조했다.
  - 추가 5편: export API 가 HTTP 429(rate limit)를 반복 반환했다. 그래서 `arxiv.org/abs/<ID>` 의 `citation_title`/`citation_author` meta, HTML 본문 헤더(`arXiv:<ID>vN`), SceneBound 는 PDF 첫 쪽으로 대신 대조했다.
  - 본문: 전부 `arxiv.org/html/<ID>` 전문을 받아 읽었다. HTML 이 없는 SceneBound 는 PDF 를 PyMuPDF 로 추출했다. 원본 파일은 `D:/AI_Workspace/temp/claude/s/589298738616/scratchpad/rw_C/` 에 있다.
- 게재처: arXiv comment 에 적힌 것만 "게재처"로 쓴다. 그 밖의 출처는 출처를 붙여 따로 적는다.
- 레이어 번호: 각 논문이 쓰는 번호 체계를 그대로 옮겼다. VGGT 는 24 AA layer 또는 48 aggregator block, π³ 는 36 decoder block 등으로 논문마다 체계가 다르다. 우리 L31(π³)/L22(VGGT)와 대응시키지 않았다(→ "미확인" 절).

---

## 0. ID 검증 결과 및 정정

| # | arXiv ID (버전) | 정확한 제목 | 제1저자 | arXiv comment / 게재처 | 비고 |
|---|---|---|---|---|---|
| 1 | 2605.23892 (v2) | Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers | Shuhong Zheng | NeurIPS 2026 | ID 일치 |
| 2 | 2603.05097 (v3) | AIM-SLAM: Dense Monocular SLAM via Adaptive and Informative Multi-View Keyframe Prioritization with Foundation Model | Jinwoo Jeon | "8 pages" → 게재처 미확인 | ID 일치 |
| 3 | 2410.05576 (v2) | Submodular Optimization for Keyframe Selection & Usage in SLAM | David Thorne | ICRA 2025 | ID 일치 |
| 4 | **2512.22581** (v1) | KV-Tracker: Real-Time Pose Tracking with Transformers | Marwan Taher | comment 에 venue 없음(프로젝트 페이지 링크만). **프로젝트 페이지(marwan99.github.io/kv_tracker)에 "CVPR 2026" 표기** | **ID 미지정 → 찾음** |
| 5 | 2512.21078 (v3) | UniPR-3D: Towards Universal Visual Place Recognition with Visual Geometry Grounded Transformer | Tianchen Deng | ECCV 2026 | ID 일치 |
| 6 | 2610.35806 (v1) | Does VGGT Know What It Does Not Know? | Adityan Thirumani Srinivasan | "9 pages, 6 figures, 7 tables" → 게재처 미확인 | ID 일치 |
| 7 | 2605.18754 (v1) | Can These Views Be One Scene? Evaluating Multiview 3D Consistency when 3D Foundation Models Hallucinate | Soumava Paul | 프로젝트 페이지만 → 게재처 미확인 | ID 일치 |
| 8 | 2609.18465 (v2) | GeoCond: A Conditioning-Aware Reliability Adapter for Feed-Forward 3D Reconstruction | David Ahmedt-Aristizabal | WACV 2027 | ID 일치 |
| 9 | 2511.22686 (v2) | Emergent Extreme-View Geometry in 3D Foundation Models | Yiwen Zhang | 프로젝트 페이지만 → 게재처 미확인 (2610.35806 참고문헌에는 CVPR 2026 으로 인용됨, 2차 출처) | ID 일치 |
| 10 | 2412.06974 (v1) | MV-DUSt3R+: Single-Stage Scene Reconstruction from Sparse Views In 2 Seconds | Zhenggang Tang | comment 없음 → 게재처 미확인 | ID 일치 |
| 11 | 2412.05826 (v2) | Doppelgangers++: Improved Visual Disambiguation with Geometric 3D Features | Yuanbo Xiangli | 프로젝트 페이지만 → 게재처 미확인 | ID 일치 |
| A1 | 2512.04012 (v1) | Emergent Outlier View Rejection in Visual Geometry Grounded Transformers (RobustVGGT) | Jisang Han | 프로젝트 페이지만 → 게재처 미확인 | 추가 |
| A2 | 2607.09503 (v1) | What VGGT Knows About Overlap: Probing Geometric Foundation Models for Co-Visibility (Co-VGGT) | Filippo Ziliotto | comment 없음 → 게재처 미확인 | 추가 |
| A3 | 2605.09644 (v1) | (Attention Itself Could Retrieve.) RetrieveVGGT: Training-Free Long Context Streaming 3D Reconstruction via Query-Key Similarity Retrieval | Zichen Zou (abs meta) | comment 없음 → 게재처 미확인 | 추가 |
| A4 | 2610.33656 (v1) | FreeView: Robust 3D Reconstruction from Uncurated Views | Junho Kim | comment 없음 → 게재처 미확인 | 추가 |
| A5 | 2611.00756 (v1) | SceneBound: How Much Should a Streaming 3D Reconstruction Model Remember? | Ziming Wang | "34 pages, 8 figures, 27 tables" → 게재처 미확인 | 추가 |

- 정정 사항: 지정 ID 10개는 모두 제목과 일치했다. KV-Tracker 는 ID 가 없어서 2512.22581 로 확정했다. "CVPR 2026"은 arXiv comment 가 아니라 프로젝트 페이지에 적힌 것이다.
- MV-DUSt3R+ 는 API 기준 v1 만 확인했다(코멘트 비어 있음).

---

## 1. 논문별 사실표 (방법·신호·목적함수·데이터·수치)

### 1-A. KF / view / token selection

| 논문 | Backbone | Training-free? | 선택 신호와 출처 | 목적함수 | Task / 데이터셋 | C3·R1 관련 수치 (위치) |
|---|---|---|---|---|---|---|
| **Good Token Hunting (GoToHunt)** 2605.23892 | VGGT, π³ (부록: DA3-Large, Tab L) | 예 (§1, §4.1. FastVGGT·SparseVGGT 와 함께 training-free 로 분류) | inter-frame: **외부 VPR 모델 MegaLoc** 의 image feature cosine distance (§3.2 Eq.1, App. A). intra-frame: global attention 의 normalized entropy·top-1 weight 를 layer 별로 분석해 layer-adaptive downsampling (§3.3, Fig.4) | **K-center**(최근접 선택 frame 까지 최대 거리 최소화, Eq.2) → greedy FPS (Alg. A) | global attention 가속(모든 frame 은 한 pass 로 처리, K/V 만 제한) / 7-Scenes, NRGBD, TUM-Dynamics, Bonn | Tab.1 (7-Scenes, K=25 frame 예산): (2a) High co-visibility 선택 ATE **0.3813**, (2b) Low co-vis 0.1840, attention max/mean 0.3879/0.3627, VGGT-SLAM 식 0.0741, diversity(ours) **0.0676**, base VGGT 0.0698. Tab.4: 500-frame 에서 VGGT 288.0s→44.6s(σ=2). §4.3/Tab.8: 예산 K 를 40–60(≈10%)으로 늘리면 더 좋아지고, 성능이 K 에 단조 증가하지 않음. 한계(§5): VPR feature 는 object-centric·대칭 장면에서 덜 신뢰됨 |
| **AIM-SLAM** 2603.05097 | VGGT | 예 (released pretrained VGGT 그대로, §IV-B) | (i) **voxel-indexed keyframe map 의 voxel overlap 점수** Eq.1 → top-N 후보 (§III-C1). (ii) EKF covariance 감소 기반 **information gain** Γ 로 재정렬 Eq.2–3 (§III-C2). (iii) reduced χ² 안정성 판정으로 창 크기를 적응적으로 결정 Eq.4 (§III-C3). loop closure 는 **VGGT 첫 layer token**(DINOv2 patch embedding) cosine 으로 top-2 후보 (§III-D) | overlap + information gain(entropy 감소) + χ² 안정성 | dense monocular SLAM / TUM RGB-D(9 seq), EuRoC | 최대 입력 subset 크기 5 (§IV-B). Table I TUM 평균 ATE **0.031 m** (VGGT-SLAM 0.053 m). Fig.7: view 4–5개 이상에서 포화, EuRoC 에서 SIGMA 가 recency 기반보다 우세. 약 3 Hz (§V) |
| **Submodular KF Selection** 2410.05576 | LiDAR, 학습된 range-image NetVLAD descriptor(3D Jaccard 지도학습, §IV) | 아니오 (descriptor 네트워크를 학습, §VI "trained ... 30 epochs") | descriptor 공간의 최근접 keyframe 거리(§V-A Eq.6) + degeneracy(Hessian λ_min) 조건 | (1) online KF: Σ min-distance 단조 submodular (Prop.1, α/2 bound Prop.2). (2) submap: λ_min(H_tt) 근사 submodular, greedy+Weyl pruning (Eq.8, Prop.3). (3) map summary: k-medoid → sieve-streaming (Eq.10) | LiDAR SLAM / UCLA, ARL Graces Quarters(2.3 km, 6.2 km) | KF 80% 감소, 메모리 64% 감소(§VI). submap 평균 10.4→2.3 KF, λ_min 377→407, 67→45 ms (Fig.4). summary 300 KF 1.65 s |
| **KV-Tracker** 2512.22581 | **π³** (§3.2, 다른 multi-view 네트워크에도 적용 가능하다고 기술) | 예 (§3.1, §5) | scene: **50 frame 마다 자동 keyframing** (§4.1). object: azimuth/elevation **각도 임계값 τ**(10°) (§3.6 Keyframing). 낮은 confidence 로 예측된 keyframe 은 버리고 이전 KV cache 로 복귀(§3.6) | 없음(휴리스틱 규칙) | 실시간 6-DoF tracking: 모든 **global self-attention 블록의 K/V 를 cache** 하고, 질의 frame 은 frame-attn 만 단독 수행한 뒤 Attention(Q_t,[K̃,K_t],[Ṽ,V_t]) (§3.4 Eq.3). KV-cache 를 scene representation 으로 해석(§3.5) / TUM RGB-D(360, desk, desk2, plant, room, rpy, teddy, xyz), 7-Scenes, ARCTIC, OnePose(-LowTexture) | Tab.1 TUM 평균 ATE **0.108 m** (desk2 0.083, room 0.366). Tab.2 7-Scenes 평균 0.080 m. ~27 FPS @350×266 (Tab.3). Fig.6: cache 50 frame 까지 30 FPS, 110 frame 까지 >20 FPS (24 GB 한계). **longoffice 는 평가에 없음**. out-of-map·tracking-failure 검출 실험 없음. 한계: 작은 공간/객체로 제한(§5) |
| **RetrieveVGGT** (A3) 2605.09644 | StreamVGGT checkpoint (causal VGGT) | 예 (§4.1 "without fine-tuning") | 현재 frame **Query** 의 patch-mean descriptor q̄_t 와 history frame **Key** 의 patch-mean k̄_i 의 **raw dot product, head 평균**. **첫 global attention layer(layer 0)** 에서 계산하고 선택 결과를 전 layer 에 재사용 (§3.2 Eq.) | 예산 N 고정(첫 frame 은 항상 포함) + **Segment Sampling**(μ+0.3σ 초과 구간을 segment 로 나눠 peak 비례로 배분, §3.3) + pose-aware spatial memory(K³×D grid, 과밀 region thinning, §3.4) | 장기 streaming 재구성 / 7-Scenes, NRGBD, Bonn, TUM-dynamics | Fig.3a: 150 frame 의 key descriptor cosine 평균 ≈ **0.98**(높은 중복). Fig.4 (7-Scenes office seq-07, 500 frame, K=47): naive top-K 는 한 peak 에 몰림, Segment Sampling 으로 Acc 오차 **0.281→0.036 m**. Tab.3b: top-K 0.0530 vs Segment 0.0312. Tab.3a: DINOv2 L8/12/20 descriptor(0.074–0.087)보다 first-layer QK(0.0312)가 우수. Tab.4: raw dot 0.0314 < cosine 0.0330 < −L2 0.0576. N=48 |
| **SceneBound** (A5) 2611.00756 | CUT3R, ZipMap, StreamVGGT, STream3R (frozen) | 예 | 모델 자신의 pose head 가 예측한 pose 와 저장된 **모든** keyframe 사이의 거리 d(회전각 + 중심거리/median depth). 반경 M 이상이면 write (§3.3) | covering number 로 keyframe 수 상한·하한 (Theorem 2). update budget 이 drift 를 묶는다 (Theorem 1). drift 가 생기면 submap 을 닫음(첫 frame 재복호 검사) | streaming 메모리(recurrent state / fast weight / KV cache) 쓰기 규칙 / 7-Scenes, NRGBD, Replica, KITTI, TUM RGB-D 등 61 seq | §3.2/Fig.2b: 신호 없는 budget-matched 균일 스케줄이 9개 공개 gate 와 평균 ATE 비 0.99(기하평균). Fig.1: StreamVGGT KV cache 9-pass 에서 18.1 GB, ATE 0.065 m (50-frame 고정 간격 54.1 GB/0.072 m, InfiniteVGGT 18.4 GB/0.452 m). 반복 pass 에서 keyframe 증가 3–6% |

### 1-B. 3D FM 기반 place recognition / relocalization

| 논문 | Backbone | Training-free? | 인식 신호 | Task / 데이터셋 | 관련 수치 |
|---|---|---|---|---|---|
| **UniPR-3D** 2512.21078 | VGGT (24 AA layer) + DINOv2 | **아니오.** aggregator(GeM+MLP, Sinkhorn OT) 학습, backbone 은 LoRA fine-tune (§3.4, §4.1) | 2D(CLS·register·patch) + 3D(register·patch) token 을 concat 한 global descriptor. camera token 은 제외(§3.1). sequence 는 anchor+support frame 다중 aggregation (§3.3) | outdoor VPR(single/sequence) / 학습 GSV-Cities, MSLS. 평가 MSLS, Pitts250k, Nordland, SPED, Tokyo24/7, SF-XL, Oxford | Tab.1–3: single·sequence 모두 baseline 대비 우세(논문 주장). Oxford 2 m threshold 에서 이전 SOTA 대비 >10% (§4.2). latency 는 기존보다 높음. **indoor room 인식·out-of-map 실험 없음** |
| **AIM-SLAM** (재기재) | VGGT | 예 | loop 후보: VGGT **첫 layer token** cosine top-2 (§III-D) | loop closure / TUM, EuRoC | 인식 단독 정확도 수치는 보고하지 않음 |

### 1-C. Failure / OOD / distractor detection, 내부 신호 probing

| 논문 | Backbone | Training-free? | 검출 신호와 위치 | Task / 데이터셋 | 관련 수치 |
|---|---|---|---|---|---|
| **Does VGGT Know What It Does Not Know?** 2610.35806 | VGGT-1B, π³ (frozen) | **probe 는 지도학습**(ℓ2 logistic regression, PCA128, category-grouped CV, §3.2). 비교용 **training-free 지표**: 두 view pooled feature 의 cosine (§4.2 Fig.3) | mean-pooled token(각 block 출력). 기본은 VGGT last global-attn block. π³ 는 encoder 6/12/23, decoder 36 block 전부 hook (§3) | 2-view pose failure 예측 / HardMatch(903 pair), PhotoTourism(1,262), ScanNet-1500 | Tab.2: probe AUC **93.5%** vs point-conf 79.7%, all-outputs 77.7%. Fig.3a: VGGT probe 는 block 10까지 63–66%이고 11–15에서 93%로 급등한다. **training-free cosine** 은 VGGT 마지막 block 에서 83.7%. **π³ 의 training-free cosine 은 어느 block 에서도 ≤69%** (Tab.4, Fig.3b, 출력 feature 기준이며 Key 는 아님). π³ probe 는 decoder ≤21 block 에서 ≤67%, block 33 에서 92%. Tab.5(PhotoTourism, e_R>10°/15°): GT co-visibility 자체의 AUC 87.0/89.8% < probe 94.6/97.5%. co-vis<0.02 pair 만 놓고도 probe 86.9/89.5%. §4.4: ScanNet 의 짧은 baseline translation failure 로는 transfer 안 됨(44–48%). Tab.6: view 수 4–16 에서 failure 가 희소해짐 |
| **GeoCond** 2609.18465 | VGGT-1B (+π³, DUSt3R, Fast3R, CUT3R, MapAnything) | **아니오.** 19.6k-param MLP head 를 학습(backbone frozen, §3.5) | 7개 scalar: parallax, **예측 co-visibility**, baseline, relative rotation, camera-head 회전/이동 보정량, native confidence (§3.3). teacher: permutation orbit variance / GT error / cycle residual (§3.4) | pose-level uncertainty + BA gate / 7-Scenes, MegaUnScene, MegaDepth-1500, ScanNet-1500 | §4.1/Tab.2: 7-Scenes office 에서 overlap<0.01 이면 median 오차 **42.2°**, catastrophic(>30°) 54%. 회전 ≥90° 에서 85.5°/63%. MegaUnScene catastrophic 32%/40%. OOD AUSE 0.20 vs native conf 0.32 (Tab.3). §3.4: **π³ 는 permutation-equivariant 라 orbit variance 가 사라짐** → cycle distillation 사용. Tab.4: attention statistics 입력은 indoor 개선, OOD 악화 |
| **Emergent Extreme-View Geometry** 2511.22686 | VGGT, WorldMirror, π³ | **아니오.** 선택 layer 의 bias 만 fine-tune(~80k param, §3.2) | 분석: **마지막 global layer cross-view attention map** 을 head 합산(§3.1 Fig.2). 인접 layer 표현 변화량으로 layer 선택(§3.1, App. B.1) | 비중첩 pair relative rotation / sELP, MegaUnScene(UnScenePairs 3,883 pair 중 비중첩 778, UnScenePairs-t 2,432 중 763), RE10K, ETH3D | §5.1: pretrained VGGT 비중첩 MRE 31.64°/46.65°(UnScene/-t) vs **92.92°(sELP)**. 기여 요약: in-the-wild 42.4°→13.1°, 28.4°→11.7°. π³ 는 fine-tune 후 dense 재구성이 일부 저하(§5.3) |
| **Can These Views Be One Scene?** 2605.18754 | VGGT, MASt3R, DUSt3R, Fast3R | 지표 family 는 학습 없음(backbone+residual+aggregation, §3.1). COLMAP 기반 지표(§3.2) | 재구성 결과에서 계산한 DINOv2/FeatUp warp residual 의 분포 aggregation(MMD/IMQ/Energy). VGGT/W-Robust 는 RobustVGGT 를 이식(App. I) | multiview 3D consistency 지표 강건성 / SysCON3D(Mip-NeRF360 기반 L1–L3 cross-scene 혼합, 반복 이미지, Gaussian noise), DL3DV, 인간 평가 | §5/Tab.4–6: VGGT·MASt3R·DUSt3R·Fast3R 가 무관 장면 혼합·동일 이미지·noise 에서도 dense geometry 와 cross-view 지지를 만들어 냄("hallucinate"). Tab.1: MEt3R(MASt3R W-Base) win rate 23% → W-IMQ 71%. VGGT W-Base 49%, VGGT/W-Robust 51%(L2/L3 100%, noise 0%) |
| **MV-DUSt3R+** 2412.06974 | DUSt3R 초기화, multi-view decoder + Cross-Reference-View block | **아니오** (학습 180 h, §4.2) | — (검출 아님). reference view 와의 viewpoint 변화가 클수록 pointmap 품질이 떨어지는 것을 관찰(§3.2 Fig.4) | sparse-view multi-room 재구성 / HM3D, ScanNet, MP3D (학습 trajectory 는 overlap 30–70% 또는 30–100% 로 샘플) | Tab.2: 4–24 view 에서 DUSt3R 대비 CD 감소(기여 요약: 24-view 에서 3.2×/1.9×/2.1×). DUSt3R 가 비슷한 외관의 여러 물체(의자·문)를 한 곳으로 합치는 실패(Fig.2, Fig.6) |
| **Doppelgangers++** 2412.05826 | MASt3R (frozen) + Transformer classifier head | **아니오** (head 학습, §3.2) | MASt3R encoder + 다층 decoder feature → doppelganger score | pairwise disambiguation → SfM 그래프 필터 / Doppelgangers, VisymScenes(geotag) | §3.2: MASt3R pointmap 이 doppelganger pair 를 합쳐 잘못된 pose 를 냄(Fig.7). Tab.1–2 수치는 이번에 옮기지 않음(미확인) |
| **RobustVGGT** (A1) 2512.04012 | VGGT (부록: π³) | 예 (§3.5, 단일 전역 임계값) | query view 가 각 context view 에 주는 **최종 layer attention mass**(head 평균, token 평균) r^att, 또는 **최종 layer feature 의 dense cosine 평균** r^feat (§3.5). 분석은 전 layer(Fig.3). π³ 는 **layer 17** 사용(App. B, Fig.11). 걸러낸 뒤 두 번째 pass 로 재구성 | distractor view 제거 / Phototourism, On-the-Go, RobustNeRF, ETH3D (clean 30 + distractor 10/30/50) | Fig.3: clean/distractor 간격이 깊을수록 커지고 최종 layer 에서 최대. Tab.8(VGGT) 거절 성공률 평균 Phototourism A 0.890, F 0.841, A+F 0.978. **Tab.7(π³)** Phototourism A 0.525, F 0.433, On-the-Go Large A 0.755 → VGGT 보다 낮음(App. B). τ^att=0.05, τ^feat=0.65 (Tab.3). MegaLoc/DINOv3 pre-filter 대비 우세(Tab.1, Tab.4) |
| **FreeView** (A4) 2610.33656 | VGGT, π³ | 예 | DINOv2 pairwise similarity 로 collection consensus reference 를 고르고, visual cue 와 backbone geometric cue(RobustVGGT 식)를 **Otsu 적응 임계값**으로 OR 결합(§III) | reference 없는 distractor 제거 / Phototourism, On-the-Go, ETH3D | Tab.I: distractor reference 를 쓰면 RobustVGGT/RobustPi3 성능이 저하되고 FreeView 는 이를 회복(수치는 옮기지 않음, 미확인). 가정: target 장면이 distractor 보다 응집도가 높음 |
| **Co-VGGT** (A2) 2607.09503 | VGGT (frozen) | **MoE head ~7.5M param 학습**. **zero-shot 변형은 training-free**: layer 별 pooled embedding cosine 의 layer 평균 c_ij (§3.1) | 전 layer patch token → learned-query 요약 → pair feature [e_i,e_j,|e_i−e_j|,e_i⊙e_j] → layer-wise MoE (§3) | 2-view/multiview co-visibility 분류 / Co-VisiON(Gibson, HM3D, 실내 Habitat) | Tab.1: pairwise IoU*/AUC Gibson 0.85/0.78. **zero-shot 0.50 IoU***(Gibson pairwise). Tab.6: zero-shot 은 마지막 5 layer 가 가장 좋음. §4.4/Fig.6: layer 0–12 gate 질량 ≈0, **L17 이 음성(비공가시) pair 의 "negative anchor"**, 양성은 L15(multiview)/L18–23(pairwise). Tab.3: overlap<10% pair 에서 IoU 0.84 |

---

## 2. 논문별 "가장 가까운 기여 / 같은 점 / 다른 점" (사실만)

**GoToHunt (2605.23892)** — 가장 가까운 기여: C3(a)
- 같은 점: 예산 제약 아래 frame 을 고른다. 고공가시성(similarity 최대) 선택이 무너지고 다양성/커버리지 선택이 낫다는 결과를 보고한다(Tab.1: 0.3813 vs 0.0676). π³ 와 VGGT 를 모두 쓰고 training-free 이다.
- 다른 점:
  - 선택 신호가 외부 VPR(MegaLoc) feature 이다. 3D FM 내부 Key/attention 이 아니다. 기본 attention 기반 선택(3a/3b)은 오히려 성능이 나빴다.
  - 목적함수가 K-center(FPS)이다. bridge·connectivity 하한 항이 없다.
  - 모든 frame 을 한 pass 로 처리하고 K/V 만 제한한다. non-KF frame 을 KV cache 로 추적하지 않는다.
  - 평가는 7-Scenes, NRGBD, TUM-Dynamics, Bonn 이며 multi-room 이나 실패 검출은 없다.

**AIM-SLAM (2603.05097)** — 가장 가까운 기여: C3(a), C3(b)(loop 후보)
- 같은 점: VGGT 기반 SLAM 에서 temporal adjacency 대신 overlap·information 으로 keyframe subset 을 고른다. training-free 이다. loop 후보를 VGGT 내부(첫 layer) token cosine 으로 찾는다.
- 다른 점:
  - overlap 은 voxel map(예측 3D) 기반이다. attention/Key 신호가 아니다.
  - subset 크기 ≤5, 3-view 기본의 local window 이다. 전역 KF 예산 선택이 아니다.
  - 인식 정확도·out-of-map 평가가 없다. TUM/EuRoC 만 사용한다.

**Submodular KF (2410.05576)** — 가장 가까운 기여: C3(a)(목적함수 형식)
- 같은 점: keyframe 선택을 (근사) submodular 최대화로 정식화한다. greedy 보장(1−1/e, submodularity ratio)과 coverage 형 k-medoid 요약을 쓴다.
- 다른 점:
  - LiDAR 이며, 학습된 descriptor 와 ICP Hessian λ_min 을 쓴다. 3D FM 이 아니다.
  - 연결성 하한·bridge 항이 없다. 실내 multi-room 평가가 없다.

**KV-Tracker (2512.22581)** — 가장 가까운 기여: C3(a)의 "non-KF frame 을 π³ KV cache 로 추적" 부분
- 같은 점: π³ global-attention KV 를 keyframe 에서 cache 하고 질의 frame 을 단독 통과시켜 pose 를 얻는다(§3.4). training-free 이다. TUM RGB-D 에서 평가했다.
- 다른 점:
  - keyframe 선택이 고정 간격(50 frame)이나 각도 임계값이다. 공가시성·예산 최적화가 아니다.
  - KV cache 를 room 인식·out-of-map 판정·pose-jump 검출에 쓰지 않는다.
  - TUM 평가에 longoffice 가 없다. 공간을 작은 workspace/객체로 한정한다(§5).

**RetrieveVGGT (2605.09644, 추가)** — 가장 가까운 기여: C1 신호 형태 + C3(a)
- 같은 점: 3D FM 내부의 patch-mean Key(와 Query) 유사도로 관련 frame 을 고른다. training-free 이다. similarity 최대 top-K 가 한 peak 에 몰려 성능이 떨어진다고 보고한다(Fig.4, Tab.3b). 외부 VPR(DINOv2) descriptor 보다 내부 QK 가 낫다(Tab.3a).
- 다른 점:
  - 신호가 Q·K raw dot(질의-역사 비대칭)이다. 계산 위치는 StreamVGGT 의 **첫** global layer 이다. Key-Key cosine 이나 후반 layer 가 아니다.
  - 목적은 streaming 재구성의 context 검색이다. room 분리·submap 분할·인식·out-of-map 은 다루지 않는다.
  - backbone 이 causal StreamVGGT 이다(π³ 아님).

**SceneBound (2611.00756, 추가)** — 가장 가까운 기여: C3(a)
- 같은 점: frozen streaming 모델의 KV cache 에 어떤 frame 을 쓸지 정하는 training-free keyframe 규칙이다. cache 에 없는 frame 은 그대로 복호한다. 예산·커버리지(covering number) 관점을 쓴다.
- 다른 점:
  - 기준이 예측 pose 거리이다. 내부 Key/attention 이 아니다.
  - 대상이 CUT3R, ZipMap, StreamVGGT, STream3R 이다(π³ 미포함).
  - 인식·OOD 검출은 없다.

**UniPR-3D (2512.21078)** — 가장 가까운 기여: C3(b)
- 같은 점: VGGT 내부 token(3D register·patch)으로 place 를 인식한다.
- 다른 점:
  - aggregator 학습과 LoRA fine-tune 이 필요하다.
  - outdoor 도시·도로 VPR(GSV-Cities, MSLS 학습)이다. 실내 room 인식, KV cache, out-of-map AUC 는 없다.

**Does VGGT Know… (2610.35806)** — 가장 가까운 기여: C3(b) pose-jump/실패 검출, R1
- 같은 점: frozen VGGT·π³ 내부 feature 로 자기 pose 실패를 예측한다. training-free 변형(두 view pooled feature cosine)도 보고한다. 신호가 중후반 layer 에서 생긴다고 보고한다.
- 다른 점:
  - 주 결과는 지도학습 linear probe 이다.
  - 2-view(최대 16-view) relative pose 가 대상이다. KV cache 질의나 지도 밖 판정이 아니다.
  - π³ 의 training-free cosine 은 ≤69%로 거의 오르지 않았다. 이것은 output feature cosine 이고 Key 신호는 시험하지 않았다(Tab.4).
  - ScanNet 의 짧은 baseline 실패로는 transfer 되지 않았다.

**GeoCond (2609.18465)** — 가장 가까운 기여: R1, C3(b)
- 같은 점: low overlap 에서 frozen VGGT pose 가 조용히 실패한다고 정량 보고한다(overlap<0.01 → median 42.2°, 54% catastrophic). 예측 co-visibility 를 신뢰도 특징으로 쓴다.
- 다른 점:
  - MLP head 를 학습한다.
  - 입력은 출력 기반 scalar 이다(attention 통계는 OOD 에서 악화돼 기본에서 제외).
  - pair 단위 uncertainty 와 BA gate 이다. KV cache 나 room 인식은 없다.

**Emergent Extreme-View Geometry (2511.22686)** — 가장 가까운 기여: R1(low-covis 거동)
- 같은 점: 비중첩 pair 에서 frozen 3D FM(VGGT, π³)의 거동을 cross-view attention 으로 분석한다. 비중첩에서 오차가 크다는 수치를 제시한다(sELP 92.92°).
- 다른 점:
  - 해결책으로 bias fine-tune 을 쓴다.
  - 2-view rotation 이 대상이고 outdoor 인터넷 사진이다. submap·인식은 없다.

**Can These Views Be One Scene? (2605.18754)** — 가장 가까운 기여: R1, C3(b)(OOD)
- 같은 점: 무관한 장면을 섞으면 3D FM 이 그럴듯한 geometry 를 만든다고 보고한다(hallucinated support). 이는 low-covis 입력에서 joint 처리가 위험하다는 사실 근거이다.
- 다른 점:
  - 목적이 NVS/재구성 결과의 consistency 지표이다. 내부 신호 기반 검출기를 제안하지 않는다(RobustVGGT 이식만 비교).
  - 데이터는 Mip-NeRF360/DL3DV 객체·장면이다.

**MV-DUSt3R+ (2412.06974)** — 가장 가까운 기여: R1(실내 multi-room)
- 같은 점: 실내 multi-room(HM3D, MP3D)을 sparse view 로 재구성한다. reference 와 viewpoint 차이가 클수록 품질이 떨어진다고 관찰한다.
- 다른 점:
  - 학습 기반 아키텍처이다(cross-reference-view block).
  - 문제를 분할·stitching 이 아니라 단일 pass 다중 reference 로 푼다. 선택·검출은 없다.

**Doppelgangers++ (2412.05826)** — 가장 가까운 기여: C3(b)(잘못된 매칭 판정)
- 같은 점: frozen 3D FM(MASt3R) 내부 feature 에 실패(외관 유사, 다른 장소) 정보가 있다고 보고하고, 이를 그래프 edge 필터에 쓴다.
- 다른 점:
  - classifier head 를 학습한다.
  - 2-view MASt3R 이다. outdoor landmark/거리이다.

**RobustVGGT (2512.04012, 추가)** — 가장 가까운 기여: C1(S^(A) 형태), C3(b)
- 같은 점: query→context **attention mass(최종 layer, head 평균)** 와 feature cosine 으로 view 관련성을 점수화한다. training-free 이다. 신호가 후반 layer 에서 커진다. π³ 에도 적용했다.
- 다른 점:
  - 전 token 평균 attention을 사용한다. 우리 S^(A)도 패치 top-k가 아니라 전체 patch-to-patch 질량을 head·query patch에 대해 평균한다. 우리 top-k는 bridge 선택 시 상대 클러스터 프레임 축에서 적용된다.
  - 목적은 distractor 제거 후 재구성이다. room 분리, KF 선택, KV cache 질의, out-of-map AUC 는 없다.
  - π³ 에서 거절 성공률이 VGGT 보다 낮다고 스스로 보고한다(Tab.7).

**FreeView (2610.33656, 추가)** — 가장 가까운 기여: C3(b)(무관 view 판정)
- 같은 점: VGGT/π³ 내부 신호(RobustVGGT 식)를 써서 training-free 로 무관 view 를 거른다.
- 다른 점:
  - DINOv2 외부 feature 로 reference 를 고른다.
  - Otsu 적응 임계값을 쓴다.
  - 인식이나 streaming 이 아니다.

**Co-VGGT (2607.09503, 추가)** — 가장 가까운 기여: C1, R1
- 같은 점: frozen VGGT 후반 layer 가 co-visibility 를 담는다고 보고한다(L17 negative anchor). zero-shot pooled-embedding cosine 도 신호가 있다(0.50 IoU*).
- 다른 점:
  - 주 결과는 학습된 MoE head 이다.
  - Key/attention 이 아니라 pooled activation 을 쓴다.
  - 데이터는 Habitat 렌더 실내 pair/소집합 분류이다. submap·KF·인식은 없다.
  - π³ 는 다루지 않는다.

---

## 3. 기여별 최근접 (사실 요약)

### C1 — frozen π³/VGGT 내부 Key cosine S^(K)·패치 attention 질량 S^(A)
아래는 신호 정의를 논문 그대로 옮긴 것이다. 우리 정의(per-head patch-mean Key cosine, 전체 패치 간 attention 질량, π³ L31 / VGGT L22)와 형태가 다른 지점을 함께 적었다.

| 논문 | 신호 정의(원문 기준) | 학습 | backbone/layer | 용도 |
|---|---|---|---|---|
| RetrieveVGGT | patch-mean **Q · patch-mean K** raw dot, head 평균 | 없음 | StreamVGGT 첫 global layer | streaming context 검색 |
| RobustVGGT | query→context **attention mass**(전 token 평균, head 평균) / dense feature cosine 평균 | 없음 | VGGT 최종 layer, π³ layer 17 | distractor 제거 |
| Does VGGT Know | 두 view **pooled block output cosine** | 없음(비교 지표) / probe 는 학습 | VGGT 전 block(최고 83.7% @last), π³ ≤69% | pose failure |
| Co-VGGT (zero-shot) | layer 별 **pooled embedding cosine** 의 layer 평균 | 없음 / 주 모델은 MoE 학습 | VGGT, 마지막 5 layer 가 최선 | co-visibility |
| Extreme-View | 최종 global layer cross-view attention map(head 합산), 정성 분석 | 분석은 없음 / 방법은 bias tuning | VGGT 외 | 비중첩 pose |
| AIM-SLAM | 첫 layer token(DINOv2 patch embedding) cosine | 없음 | VGGT 첫 layer | loop 후보 |

### C2 — Split-or-Keep, recursive spectral split, bridges, MST Sim(3), multi-room
- 이 그룹의 논문 중 공가시성 그래프를 spectral 분할하고 MST Sim(3) 로 잇는 방법은 없다.
- 관련 사실:
  - MV-DUSt3R+ 는 multi-room 을 단일 pass 로 처리한다.
  - AIM-SLAM 은 Sim(3) multi-view 최적화와 pose-graph loop 를 쓴다.
  - SceneBound 는 drift 가 감지되면 submap 을 닫는다.
  - (C2 본격 비교는 다른 그룹 담당으로 보고 여기서 상세 조사하지 않음.)

### C3(a) — 예산 제약 KF 선택 + non-KF 는 π³ KV cache 로 추적
- **KV-Tracker**: π³ KV cache 추적 메커니즘이 같다. KF 규칙은 고정 간격/각도이다.
- **GoToHunt**: 예산 K, 다양성(K-center) 선택이 similarity 최대 선택보다 낫다(0.0676 vs 0.3813). 신호는 외부 VPR 이다.
- **RetrieveVGGT**: 내부 QK 신호, 예산 N, top-K 집중 실패를 Segment Sampling 으로 해소했다(0.281→0.036 m).
- **SceneBound**: pose-거리 covering 규칙. KV cache 에 쓰는 frame 수를 제한한다.
- **AIM-SLAM**: overlap + information gain 기반 subset(≤5).
- **Submodular KF**: submodular coverage(LiDAR)와 greedy 보장.

### C3(b) — KV-cache 기반 unseen query room 인식, Out-of-Map, pose-jump 검출 (외부 VPR 없음)
- 3D FM 내부 신호로 room/place 인식:
  - UniPR-3D: 학습, outdoor.
  - AIM-SLAM: 첫 layer token 으로 loop 후보를 찾는다. 인식 정확도는 보고하지 않는다.
- 내부 신호 기반 실패·무관 판정:
  - Does VGGT Know: probe 학습. training-free cosine 변형 있음.
  - RobustVGGT / FreeView: training-free distractor 제거.
  - GeoCond: 학습 head.
  - Doppelgangers++: 학습 head.
- **KV cache 를 질의해 지도 밖(unmapped) 영역을 판정하는 논문: 검색 범위 내 미발견.** 사용한 검색어(arxiv.org 검색):
  - "KV cache relocalization VGGT", "KV cache tracking 3D reconstruction", "out-of-map detection localization", "tracking failure detection foundation model SLAM"
  - "VGGT relocalization", "VGGT place recognition", "outlier view rejection VGGT", "StreamVGGT KV cache", "covisibility VGGT attention", "view selection VGGT training-free", "keyframe selection feed-forward reconstruction", "VGGT loop closure attention"
- KV-Tracker 는 같은 KV cache 를 쓰지만 out-of-map/failure 판정 실험이 없다.

### R1 — low covisibility 에서 frozen 모델 붕괴 근거
- GeoCond Tab.2: 7-Scenes office overlap<0.01 → median 42.2°, 54% catastrophic. MegaUnScene 32%.
- Does VGGT Know Tab.5: PhotoTourism 에서 VGGT 회전 실패가 co-visibility<0.02 에 집중된다(6.6% vs ≤0.3%).
- Emergent Extreme-View §5.1: 비중첩 pair 에서 pretrained VGGT MRE 31.6°–92.9°.
- Can These Views: 무관 장면을 섞어도 VGGT 등이 dense geometry 를 hallucinate 한다.
- MV-DUSt3R+ §3.2: reference 와 viewpoint 차이가 커지면 pointmap 품질이 저하된다(multi-room).
- Co-VGGT §1: 저공가시성에서 "fail silently" 서술(정성).

---

## 4. 미확인 / 미열람

- **레이어 번호 대응 미확인**: RetrieveVGGT 의 "첫 global layer", RobustVGGT 의 VGGT "final layer"(L23/L24 언급)와 π³ "layer 17", Does VGGT Know 의 block 번호(48 aggregator block / π³ 36 decoder block), Co-VGGT 의 L15/L17 이 우리 π³ L31 / VGGT L22 와 같은 체계인지 확인하지 않았다.
- 추가 5편의 export API 대조: 429 로 실패했다. abs 페이지 meta, HTML/PDF 헤더로 대체했다.
- KV-Tracker 게재처: arXiv comment 에 없다. 프로젝트 페이지 표기(CVPR 2026)만 확인했다.
- Emergent Extreme-View 게재처: arXiv comment 에 없다. 2610.35806 참고문헌에 CVPR 2026 으로 인용된 것만 확인했다.
- 옮기지 않은 표 수치: Doppelgangers++ Tab.1–2, MV-DUSt3R+ Tab.3(MVPE), FreeView Tab.I 개별 값, UniPR-3D Tab.1–3 개별 값, Can These Views Tab.1 VGGT 행 세부, SceneBound 결과 표(27개) 세부, GeoCond App. D(streaming frame reduction, Tab.10).
- GoToHunt Tab.8(예산 K별 수치)은 본문 서술(40–60 frame 에서 개선, 비단조)만 옮겼다.
- **미열람 후보**(검색에서 나왔으나 전문을 읽지 않음):
  - Reloc-VGGT 2512.21883 (VGGT 기반 relocalization, pose tokenizer)
  - VGGT-Bridge 2610.06594 (ACCV 2026, coarse-stride skip edge)
  - Keyframe-Based Feed-Forward Visual Odometry 2601.16020 (RL 기반 KF 선택)
  - InfiniteVGGT (RetrieveVGGT·SceneBound 가 인용, ID 미확인)
  - ASAP-3R 2612.14391, Glob3R 2607.09225, VGGT-SLAM 2.0 2601.19887


> 신호 정의 정정(2026-12-11): 우리 S^(A)는 전체 patch-to-patch attention 질량을 head와 query patch에 대해 평균한 프레임 쌍 신호다. Bridge의 top-4는 이 행렬에서 상대 클러스터의 프레임 점수 상위 4개를 평균한다. 패치 top-k 연산이 아니다. 구현 근거: src/pi3_probe/probe_core.py, src/interventions/auto_partition.py.
