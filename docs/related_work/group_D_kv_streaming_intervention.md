# 관련연구 감사 — 그룹 D: KV-cache 압축·eviction·streaming memory / attention 수정·masking·skip / §II-B 효율 논문

> 2026-12-11 보완: **Eco3R는 C3의 캐시 기반 비-KF 포즈 추론 및 재지역화에도 관련된다.** [§3.4·부록 S9](https://arxiv.org/html/2611.18099v3#Sx9)의 Scene Cache는 31 pinned frame의 global-block hidden token을 저장하고 attach 시 K/V를 생성한다. 알려진 장면 내 미관측 이미지의 개별 포즈 추정은 원고 3-b와 겹친다. 원고는 공가시성 기반 예산 KF 선택 및 방 식별·Out-of-Map·포즈 튐 판정을 평가한다. Eco3R의 training-free 추론과 Alignment Refocusing 학습 구성을 분리한다. 아래 C1/C3 실패 검출 중심 행은 이 보완과 함께 읽어야 한다.

- 작성일: 2026-12-10
- 원칙: 사실만 적는다. 신규성 판정은 하지 않는다. 본문에서 확인하지 못한 항목은 "미확인"으로 둔다.
- 검증 방법:
  - 메타데이터는 arXiv abs 페이지의 citation_title/author/date, 최신 버전, Comments 를 기준으로 했다. export API 는 작업 도중 429(rate limit)로 막혔다. 처음 8개 ID 는 API 로 확인했고, 나머지는 abs 페이지로 확인했다.
  - 본문은 `arxiv.org/html/<ID>` 전문을 텍스트로 바꿔 절·표 번호로 대조했다.
  - 원본 파일 위치: `D:/AI_Workspace/temp/claude/s/589298738616/scratchpad/rw_D/` (h_*.html, t_*.txt, a_*.html)
- 게재처: arXiv Comments 에 적혀 있을 때만 기재했다. 그 밖에는 "게재처 미확인"이다. 다른 논문의 참고문헌이나 검색 결과에서 본 venue 는 아래 "미확인" 절에 출처와 함께 따로 적었다.
- **레이어 번호 주의**: 논문마다 번호를 매기는 방식이 다르다.
  - Eco3R: global block 0–23
  - SAF3R: G0–G23. π³ 는 global block 18개라고 명시한다.
  - Zebra3D: "stage"
  - LoopVGGT: pair window
  - VGGT4D/Ground4D: "layers 1–5"
  - 우리 원고의 π³ L31 / VGGT L22 와 어떻게 대응되는지는 원고의 번호 규약이 정의되기 전까지 **미확인**이다. 아래 표의 레이어 번호는 모두 각 논문이 쓴 번호 그대로다.

---

## 0. 원고 인용 정정 사항

| # | 항목 | 확인 결과 |
|---|---|---|
| 1 | VGGT-Prime 을 2609.16526 으로 인용 | **오류.** 2609.16526 은 "Symbolic Ensemble Learning Enables Discovery of Fast Accurate Physics-Based Interatomic Potentials"(Varughese et al.)로, 무관한 논문이다. 정답은 **2609.23733v2**(Arab et al., Comments: "AAAI 2027")다. VGGT-Prime 은 **training-free 가 아니다.** router·surrogate 를 distillation 과 fine-tuning 으로 학습한다(§"Router Optimization", L410). |
| 2 | StreamVGGT ID | 정답은 **2507.11539v2**("Streaming 4D Visual Geometry Transformer", Zhuo et al.)다. 다른 논문 참고문헌에서 보인 2507.11116 은 해파리 CNN 분류 논문이라 쓰면 안 된다. StreamVGGT 는 VGGT 를 teacher 로 둔 **distillation 학습** 모델이다(§3.3). |
| 3 | Ground4D | **같은 이름의 논문이 2편이다.** ① 2605.04435(Wang et al., off-road feedforward 4D): frozen VGGT 위에 Gaussian head 등을 학습하고, attention masking 은 없다. ② 2606.28828(Zhao et al., "Consistency-Aware 4D Reconstruction from Monocular Video"): training-free 로 global layer 1–5 에서 dynamic token 의 K/V 를 제외한다. **원고가 어느 쪽을 인용하는지 확인해야 한다.** "attention masking" 맥락이라면 ②다. |
| 4 | XStreamVGGT | **제목이 같은 별개 arXiv 제출이 2건이다**(버전 관계가 아니다). 2601.01204v1 은 Comments 가 없다. 2602.21780v1 은 Comments 가 "Submission to the Journal of the Society for Information Display"다. 두 본문의 절 제목이 일부 다르다(3.2 "Multi-View" vs "Multi-Frame" 등). |
| 5 | Eco3R / EcoVGGT | 2611.18099v3 이다. v2 에서 이름이 EcoVGGT 에서 Eco3R 로 바뀌었다(Comments). inference framework(Pinned Key Set·Scene Cache·Online Stream·Alignment Score)는 training-free 다. **Alignment Refocusing 은 band 76M 파라미터를 fine-tune 한다**(§3.5). |
| 6 | IncVGGT (ICLR 2026 주장) | **ICLR 2026 게재는 존재한다**(iclr.cc poster 10010837, mlanthology `fang2026iclr-incvggt`, OpenReview forum id CezA1eLa1Y). **arXiv ID 는 찾지 못했다.** OpenReview PDF 다운로드가 차단돼 전문을 읽지 못했다. 그래서 방법·레이어·수치는 모두 미확인이다. 검색 요약에 나온 "9× memory, 4.9× faster" 같은 수치는 원문으로 대조하지 못했으므로 쓰지 않는다. |
| 7 | 나머지 ID | 2610.12727 Zebra3D, 2611.38227 LoopVGGT, 2605.15195 VGGT-Ω, 2603.27222 HD-VGGT, 2610.25517 ReDT 는 모두 존재하고, 제목도 원고 표기와 맞는다. |

---

## 1. 메타데이터 (abs 페이지 기준)

| 논문 | arXiv ID (최신 버전) | 정확한 제목 | 1저자 | 최초 제출 | 게재처 (Comments) |
|---|---|---|---|---|---|
| STAC | 2603.20284v2 | STAC: Plug-and-Play Spatio-Temporal Aware Cache Compression for Streaming 3D Reconstruction | Runze Wang | 2026-03-18 | CVPR 2026 ("Accepted by CVPR 2026") |
| XStreamVGGT (a) | 2601.01204v1 | XStreamVGGT: Extremely Memory-Efficient Streaming Vision Geometry Grounded Transformer with KV Cache Compression | Zunhai Su | 2026-01-03 | 게재처 미확인 |
| XStreamVGGT (b) | 2602.21780v1 | (동일 제목) | Zunhai Su | 2026-02-25 | "Submission to the Journal of the SID" (투고 상태, 게재 미확인) |
| OVGGT | 2603.05959v3 | OVGGT: O(1) Constant-Cost Streaming Visual Geometry Transformer | Si-Yu Lu | 2026-03-06 | 게재처 미확인 |
| Evict3R | 2509.17650v2 | Evict3R: Training-Free Token Eviction for Memory-Bounded Streaming Visual Geometry Transformers | Soroush Mahdi | 2025-09-22 | 게재처 미확인 |
| InfiniteVGGT | 2601.02281v1 | InfiniteVGGT: Visual Geometry Grounded Transformer for Endless Streams | Shuai Yuan | 2026-01-05 | 게재처 미확인 |
| StreamVGGT | 2507.11539v2 | Streaming 4D Visual Geometry Transformer | Dong Zhuo | 2025-07-15 | 게재처 미확인 (Comments 는 코드 링크뿐) |
| IncVGGT | arXiv 없음 (미확인) | IncVGGT: Incremental VGGT for Memory-Bounded Long-Range 3D Reconstruction | Keyu Fang | — | ICLR 2026 (iclr.cc·mlanthology 기준. arXiv Comments 아님) |
| VGGT4D | 2511.19971v1 | VGGT4D: Mining Motion Cues in Visual Geometry Transformers for 4D Scene Reconstruction | Yu Hu | 2025-11-25 | 게재처 미확인 |
| Ground4D ① | 2605.04435v1 | Ground4D: Spatially-Grounded Feedforward 4D Reconstruction for Unstructured Off-Road Scenes | Shuo Wang | 2026-05-06 | 게재처 미확인 |
| Ground4D ② | 2606.28828v2 | Ground4D: Consistency-Aware 4D Reconstruction from Monocular Video | Qing Zhao | 2026-06-27 | 게재처 미확인 |
| SAF3R | 2607.03612v2 | SAF3R: Dynamic Sparse Attention for Feed-Forward 3D Reconstruction Transformers | Jianing Deng | 2026-07-03 | ECCV 2026 |
| Zebra3D | 2610.12727v1 | Zebra3D: Efficient Hybrid Foundation Models For Scalable 3D Reconstruction | Utkarsh Saxena | 2026-10-08 | 게재처 미확인 |
| LoopVGGT | 2611.38227v1 | LoopVGGT: Training-Free Looped Vision Geometry Transformers | Yifei Liu | 2026-11-27 | 게재처 미확인 |
| VGGT-Prime | 2609.23733v2 | VGGT-Prime: Compute-Adaptive Mixture-of-Heads for Efficient Visual Geometry Transformers | Abteen Arab | 2026-09-20 | AAAI 2027 |
| VGGT-Ω | 2605.15195v2 | VGGT-Ω | Jianyuan Wang | 2026-05-14 | CVPR 2026 (Oral) |
| HD-VGGT | 2603.27222v2 | HD-VGGT: High-Resolution Visual Geometry Transformer | Tianrun Chen | 2026-03-28 | 게재처 미확인 |
| Eco3R (구 EcoVGGT) | 2611.18099v3 | Eco3R: Pinned-Key Inference for Efficient and Streamable Feed-Forward 3D Reconstruction from Long Videos | Hongsen Cao | 2026-11-13 | 게재처 미확인 |
| ReDT | 2610.25517v1 | ReDT: Resolution-Decoupled Visual Geometry Transformer | Abteen Arab | 2026-10-18 | "Technical report" |
| **[추가] RetrieveVGGT** | 2605.09644v1 | Attention Itself Could Retrieve. RetrieveVGGT: Training-Free Long Context Streaming 3D Reconstruction via Query-Key Similarity Retrieval | Zichen Zou | 2026-05-10 | 게재처 미확인 |
| **[추가] FrameVGGT** | 2603.07690v3 | FrameVGGT: Coherence-Preserving Memory for Bounded Streaming Geometry | Zhisong Xu | 2026-03-08 | 게재처 미확인 |
| **[추가] OVGGT++** | 2612.08657v1 | OVGGT++: Stable KV-Cache Retention for Constant-Cost Streaming Visual Geometry | Si-Yu Lu | 2026-12-05 | 게재처 미확인 |
| **[추가] Good Token Hunting (GoToHunt)** | 2605.23892v2 | Good Token Hunting: A Hitchhiker's Guide to Token Selection for Visual Geometry Transformers | Shuhong Zheng | 2026-05-22 | NeurIPS 2026 |
| **[추가] KV-Tracker** | 2512.22581v1 | KV-Tracker: Real-Time Pose Tracking with Transformers | Marwan Taher | 2025-12-27 | 게재처 미확인 (Comments 는 Project Page 뿐) |

---

## 2. 논문별 본문 감사

### 2-A. KV-cache 압축·eviction·streaming memory

| 논문 | backbone | training-free? | 사용하는 KV/attention 신호와 레이어 | 무엇을 mask·evict·merge 하나 | budget 축소·레이어 제거 시 보고된 저하 (표 #) | 데이터셋 (multi-room?) |
|---|---|---|---|---|---|---|
| STAC 2603.20284 | StreamVGGT, STream3R ("Causal-VGGT") | 예 (§5, "training-free") | ① decayed cumulative attention score(γ=0.9)로 anchor token Top-K 선택(§5.1). ② evicted token 을 3D voxel 에 배정한 뒤 **key cosine** 이 λ=0.8 을 넘으면 merge(§5.2). App. A.3 은 모든 레이어에서 intra-voxel 유사도가 높다는 근거로 "layer/head 별 휴리스틱 없이 전 레이어 동일 정책"을 쓴다. | token 단위 evict 후 voxel 단위 merge. 첫 frame KV 는 전부 보존한다. budget 은 frame token 의 8배(window 50%/anchor 25%/merged 25%)다(§6.1). | Tab. 3 (NRGBD, STream3R-W8 기반): Full Acc 0.0648 / Comp 0.0142. w/o AC 0.0725, w/o SC 0.0713, w/o CB 0.0666, w/o CO 0.0673. Tab. 6 에 attention-guided 대 random selection 비교가 있다(방향은 본문 서술, 수치 미추출). | NRGBD, 7-Scenes(stride 5, 200–300 frame), Sintel, TUM-dyn, ScanNet(Tab. 2). multi-room 명시 없음. |
| (후속) STAC++ 2611.28793 | STream3R, StreamVGGT, InfiniteVGGT, LingBot-Map | 예 | octree 공간 KV(레이어별 독립 merge). merge 수용 여부는 attention output 변화로 판정한다(RACC). 재계산 suffix 는 layers 18–24 다. | spatial KV 를 octree cell 단위로 merge한다. | Tab. 4 (Oxford Spires): w/o ASKC(=STAC) Acc 3.4888·Mem 35.47 GiB 대 Full 2.7828·15.65 GiB. TCR 2/14/21/24-layer 는 Acc 2.80–2.81, 8-layer 는 2.7828 이다. | 7-Scenes, NRGBD, ETH3D, Long3D, Oxford Spires. 참고용, 전문 감사는 부분적이다. |
| XStreamVGGT 2601.01204 / 2602.21780 | StreamVGGT | 예 ("tuning-free") | 레이어별로 **head-평균 key**(K̄_prunable)와 **group-평균 pooled query** 의 내적을 query 축으로 평균해 token importance 를 만든다(§3.2, Eq. S^(ℓ)). FlashAttention 과 호환된다. | 첫 frame 과 현재 frame 을 뺀 중간 KV 를 Top-k 로 pruning(L_max)한 뒤 KIVI INT4 로 양자화한다(Key per-channel, Value per-token)(§3.3). | cache 2K + INT4 조건에서 7-Scenes mean NC 0.734 대 StreamVGGT 0.749(약 2% 저하, Tab. 1·§4 본문). 레이어 제거 실험은 없다. | 7-Scenes, NRGBD, TUM-dyn·ScanNet(90 frame 절단), 비디오 깊이. multi-room 명시 없음. |
| OVGGT 2603.05959 | StreamVGGT | 예 | 현재 frame token 은 **FFN residual 크기**로 점수화한다(attention 미사용, §3.2). 과거 token 은 **key-vector diversity**로 점수화한다(hybrid). 레이어별 budget 은 token diversity 에 비례한다. | token 을 evict 한다. 첫 frame 전체(Global Initial Anchor)와 coverage ρ<0.2 일 때 등록되는 historical anchor 의 confidence 상위 5% 는 보호한다(DAP §3.3). | Tab. 4 (7-Scenes, 300 frame): budget 100K Acc mean 0.059 대 200K 0.026. Tab. S2 (7-Scenes, B=200K, DAP off): attention weight / Q·K / FFN residual 의 Acc 는 100 frame 에서 0.024/0.026/0.023, 300 frame 에서 0.023/0.032/0.026 이다. | 7-Scenes, NRGBD, ETH3D, Long3D, Bonn, KITTI. Long3D 의 multi-room 여부는 미확인. |
| Evict3R 2509.17650 | StreamVGGT | 예 | 레이어별 **누적 attention received**를 exposure 와 row-length 로 정규화한다(§IV-B). 레이어 budget 은 attention sparsity(temperature τ)로 배분한다(§IV-A). Fig. 3 기준으로 첫·마지막 global layer 는 균일하고 중간 layer 는 sparse 하다고 관찰한다. | token 을 evict 한다. 고정 중요 token 은 보존한다. | Tab. VII (7-Scenes, 2× frames), Acc/Comp: B=0.10 일 때 Ours 0.106/0.081, Uniform budget 0.144/0.077, Random 0.239/0.230. B=0.50 에서는 세 방식이 거의 같다(0.057–0.058). | 7-Scenes, NRGBD, Sintel, KITTI, TUM-dyn. multi-room 명시 없음. |
| InfiniteVGGT 2601.02281 | StreamVGGT | 예 (§5) | 레이어·head 별로 **mean key 와의 negative cosine**(key diversity)을 쓴다. query 와 무관하다(§3.3). 레이어 budget 은 diversity 에 비례한다(§3.4). | 첫 frame 은 anchor 로 보존하고, 나머지 token 은 TopK 로 유지한다("rolling memory"). | Tab. 4 (7-Scenes): attention weight CD 0.036·0.288 s·17.30 GB 대 cosine 0.032·0.168 s·14.49 GB. Tab. 5: B^(l,h)=10000 일 때 CD 0.062(300 frame)/0.075(500 frame), 25000 일 때 0.032/0.033. Tab. 6: layer-wise allocation 을 빼면 Acc 0.098 대 0.093. | 7-Scenes, NRGBD, Long3D(자체 제작, Classroom 등 ~2k–10k frame). multi-room 여부는 미확인. |
| StreamVGGT 2507.11539 | VGGT → causal | **아니오** (VGGT teacher distillation, §3.3) | global attention 을 temporal causal attention 으로 바꾸고 과거 KV 를 cached memory token 으로 쓴다. | 없음 (cache 가 계속 커진다) | 해당 없음 | 7-Scenes, NRGBD 등. 세부는 이 감사에서 확인하지 않았다. |
| IncVGGT (ICLR 2026) | 미확인 | 미확인 | 미확인 (전문 미열람) | 미확인 | 미확인 | 미확인 |
| **[추가] RetrieveVGGT 2605.09644** | StreamVGGT | 예 | **첫 global attention block(layer 0)** 의 patch token Q/K 를 **patch-mean 해 head 별 frame descriptor**(q̄_t, k̄_i)를 만든다. relevance r(t,i)=head 평균 ⟨q̄,k̄⟩ 다(§3.2, Eq. 2–3). 선택한 frame 의 KV 를 모든 L 레이어에서 재사용한다. | frame 단위로 선택한다(첫 frame 과 N−1 개, Segment Sampling). pose-aware spatial memory 로 중복 keyframe 을 압축한다(§3.4). | Tab. 3 (7-Scenes, 500 frame), Acc: (a) DINOv2 L8/L12/L20 descriptor 0.0740/0.0760/0.0865, first-layer 0.0312, every-layer selection 0.0325. (b) Top-K 0.0530, Segment Sampling(τ=μ+0.3σ) 0.0312. (c) budget N=12/24/48 에서 0.0488/0.0360/0.0312. (d) random deletion 0.0376, pose-aware 0.0327. | 7-Scenes, NRGBD, Bonn 등. multi-room 명시 없음. |
| **[추가] FrameVGGT 2603.07690** | StreamVGGT | 예 ("inference-time") | 레이어별로 frame segment 의 **mean key** 를 만들고 segment 간 **cosine distance** 를 계산한다(§3, L200–210). 저자는 이를 "lightweight retrieval-space proxy"라고 부른다. | frame 단위 KV segment 를 유지한다. mid-term pool 은 distance 기반 greedy 로 고르고, anchor pool 은 gap·geometry 임계로 관리한다. 레이어마다 독립적으로 선택한다. | Tab. 3 은 anchor 구성(24+0 대 20+4), Tab. 4 는 Recent 비율 ablation 이다. 구체 수치는 미추출(미확인). | 7-Scenes, NRGBD, Long3D, Bonn. |
| **[추가] OVGGT++ 2612.08657** | StreamVGGT | 예 | token 단위는 FFN residual 과 key diversity(SSTC)다. frame 단위는 **모든 head·token 의 post-RoPE key 평균을 정규화한 frame signature s_t** 다(§4.3, Eq. 9). anchor 는 s 에 대한 farthest-first(cosine distance)로 고른다(Eq. 10). | anchor frame 을 통째로 보존한다(앞 K 개 pin, 동적 slot D≈4). 밀려난 anchor 는 cache 에서 제거한다. | §6.5.1 component table (600K, Acc mean, 7S-500/7S-1000/NR-150/NR-300): full 0.019/0.022/0.021/0.027, random anchor 0.104/0.121/0.047/0.096, w/o SSTC 0.040/0.044/0.018/0.023, w/o recent deferral 0.032/0.039/0.017/0.023. LHOB 는 chunk 를 similarity alignment, loop closure, seam smoothing 으로 stitching 한다(§4.4). | 7-Scenes, NRGBD, ETH3D, TUM-dyn, ScanNet, BLS-20K(자체 제작, 5 indoor/5 outdoor/5 object, 각 20k frame 이상, "bounded"). multi-room 여부는 미확인. |
| **[추가] KV-Tracker 2512.22581** | **π³** | 예 ("training-free", Conclusion) | π³ global self-attention block 의 KV(patch 와 register token)를 keyframe 단위로 cache 해 scene representation 으로 쓴다(§3.5). | 새 frame 은 cache 된 keyframe KV 에 cross-attention 하고 자기 token 에는 self-attention 한다(§3.4, Fig. 3). keyframe 은 azimuth/elevation 각도 임계로 추가하고, confidence 가 낮으면 거부해 이전 KV-cache 로 복귀한다(§3.6). | Fig. 6: KV-cache 쿼리는 50 frame 까지 30 FPS, 110 frame 까지 20 FPS 이상이다(24 GB). 레이어 masking 실험은 없다. | TUM RGB-D, 7-Scenes(seq-01), Arctic, OnePose. multi-room 없음. |
| IncVGGT | — | — | (위와 같음, 미확인) | | | |

### 2-B. attention 수정·masking·skip·sparse/linear 치환

| 논문 | backbone | training-free? | 신호와 레이어 | 무엇을 mask·skip·치환하나 | 레이어 masking·skip·치환 시 보고된 저하 (표 #) | 데이터셋 |
|---|---|---|---|---|---|---|
| VGGT4D 2511.19971 | VGGT | 예 | 얕은·중간·깊은 레이어 묶음의 QQᵀ/KKᵀ/QKᵀ **Gram similarity** 를 temporal window 위에서 모은다(§3.3). | **dynamic token 의 Key 를 layers 1–5 에서만 억제**한다(§3.5, Supp. §7.4). | **Tab. 6 (DyCheck)** ATE/RTE/RRE: Full Mask(전 레이어) 0.0302/0.0213/1.0660, VGGT(mask 없음) 0.0131/0.0082/0.4185, Ours(1–5) 0.0106/0.0072/0.3746. 저자는 전 레이어 masking 이 "OOD 상태"를 만든다고 서술한다. | DAVIS, TUM-dyn, VKITTI, Point Odyssey, DyCheck 등 6개. 정적 multi-room 없음. |
| Ground4D ② 2606.28828 | VGGT | 예 (초기화 단계. 이후 4D 표현 최적화는 10k step) | SAM dynamic mask 를 쓴다. global attention layer l ≤ L_s=5 에서 K·V 집합을 static token 으로 제한한다(Eq. 1). Query 는 그대로 둔다. | dynamic token 의 K/V 를 제외한다. | **Tab. IV (DyCheck)** ATE/RTE/RRE, CD mean: No mask 0.012/0.016/0.705, 0.262. L1–4 0.011/0.014/0.619, 0.256. **L1–5 0.010/0.013/0.610, 0.254**. L1–6 0.010/0.014/0.614, 0.255. **Full(L1–24) 0.040/0.031/2.719, 0.414**. | DyCheck, TUM-dyn |
| Ground4D ① 2605.04435 | frozen VGGT 와 학습 head | 아니오 (head·fusion 모듈 학습, §4) | VGGT 내부 attention 은 수정하지 않는다. voxel 안에서 query-conditioned temporal attention MLP 를 학습한다. | 없음 | 해당 없음 | ORAD-3D, RELLIS-3D, nuScenes (off-road/urban) |
| HD-VGGT 2603.27222 | VGGT 계열 dual-branch | 아니오 (Ascend 910C 16장으로 2주 학습, §4) | 이웃 view Gram 의 통계로 불안정 token mask 를 만든다(§3.3). | **shallow layers 에서 anomalous token 의 Key 를 0** 으로 만든다(Eq. 15). 저자는 "full-depth suppression 은 OOD"라고 서술한다. | 레이어 범위 ablation 수치는 본문에서 찾지 못했다(미확인). | RealEstate10K, Sintel, TUM-dyn, CO3Dv2, 7-Scenes, NRGBD, DTU, ScanNet·NYUv2(depth) |
| SAF3R 2607.03612 | VGGT, π³, DA3-Giant (global block 24/18/14개) | 예 (오프라인 head profiling 은 ETH3D 10 시퀀스) | head 별로 4가지 패턴(position, vertical-line, correspondence, scanning)으로 분류한다. 얕은 층은 local·소수 salient, 중간 층은 cross-view 대응(content-dependent), 후반 층은 diffuse 다(Obs. #1). DINO 마지막 블록 patch cosine Top-K 로 대응을 찾는다. | head 마다 sparse kernel 을 배정한다(progressive local substitution 탐색, σ=0.85 기준). | Tab. 5: kernel·profiling ablation (VGGT Uniform 0.85: 7Scenes AUC@30 83.8 등). 나머지 구성 수치는 미추출. Tab. 4: ScanNet dense 설정에서 "slight drop, 특히 rotation". | 7Scenes, ETH3D, ScanNet++, HiRoom, DTU, ScanNet-50. HiRoom 의 multi-room 여부는 미확인. |
| Zebra3D 2610.12727 | VGGT, HunyuanWorld-Mirror, π³ | 둘 다 있다: training-free 변환(closed-form fit, 13 calibration scene)과 선택적 KD refine(3,000 step) | global attention "stage" 별 linear 치환 민감도와 attention 집중도를 본다. 중간 stage 가 민감하고 집중돼 있다(§1). | 민감한 stage 는 tile-sparse+landmark, 덜 민감한 stage 는 linear-centered attention 으로 치환한다. | **Tab. 3(d)** (0.5L/0.8S, Re10K AUC@30, VGGT/HYWM/π³): sensitivity-guided 0.730/0.850/0.866, back-sparse 0.590/0.609/0.864, **front-sparse 0.208/0.200/0.033**, uniform 0.115/0.142/0.148, reverse 0.114/0.137/0.033, random 0.318/0.216/0.063. | Re10K, 7Scenes, NRGBD, ScanNet-50(1,000 view), T&T, ETH3D, DTU |
| VGGT-Prime 2609.23733 | VGGT (24 global layer × 16 head = 384 head) | **아니오** (router 와 surrogate 를 distillation 과 fine-tuning) | head saliency 를 MIG 와 MaxAttn 으로 잰다(Spearman ρ=0.741). router 는 QK 공간 attention pooling 이다. | head 마다 mean-pool, surrogate, full softmax 중 하나로 routing 한다. | Fig. 2(b): saliency 낮은 순으로 head 를 pruning 하면 처음엔 저하가 적고 이후 급락한다(그림 값만 있어 수치는 미확인). ScanNet 1,000 frame CD/시간: VGGT 0.44/360 s 대 Prime 0.46/45 s. | ScanNet(100/500/1000), 7-Scenes, ETH3D, CO3Dv2 |
| VGGT-Ω 2605.15195 | 신규 학습 모델 | 아니오 | register attention: 일부 global layer 에서 frame 간 교환을 register 로만 제한한다(§3.1.2). | global attention 의 25% 를 register attention 으로 치환한다. | §4.3: 전부 global 일 때 point error 0.071, 25% 치환 시 0.073. register attention 만 쓰면 "원래 VGGT 수준으로 하락"(§5, 수치 없음). | 다수 (Tab. 1–2). 세부는 미확인. |
| LoopVGGT 2611.38227 | VGGT, π³, DA3, MapAnything, VGGT-Ω | 예 | 연속된 block window 를 damped update 로 K 회 반복한다. intra-window feature 유사도와 downstream feature-direction deviation 을 진단한다. | 레이어를 **반복**한다(masking 은 하지 않는다). | Tab. 1: VGGT [5,8]/4, π³ [4,8]/3 (ΔF1 +2.283/+0.334). HiRoom 에서 VGGT F1 53.79→60.43. §5.2: [12,15], [13,16] window 는 "harmful"이고 step 1 cosine jump 가 0.23–0.25 다. Tab. 7: held-out 개선/저하 셀이 VGGT 22/12, π³ 25/10. | HiRoom, ScanNet++, ETH3D, 7Scenes, DTU, NRGBD, 동적 3종 등 9개. HiRoom 의 multi-room 여부는 미확인. |
| Eco3R 2611.18099 | VGGT, π³, VGGT-Ω, DA3 | 프레임워크는 예. **Alignment Refocusing 은 아니오**(band 76M fine-tune) | §3.2: global block 별 attention divergence 와 **(먼 frame 쌍의) attention share 대 surface co-visibility rank correlation** 을 본다. VGGT 는 block 0–9 에서 ≤0.16, **block 13–15 에서 0.66–0.68** 이다(Fig. 4b). π³ 도 divergence 추세가 같다. block 10–15 를 "alignment band"로 지정한다. Alignment Score 는 block 13 divergence 의 90th percentile 이다(500장 full VGGT 장면 단위 실패 판별 AUROC 0.91; frozen VGGT 31-key pin pass 0.84, Eco3R offline 0.78; §4.2, S8). | **key/value 를 균등 샘플링한 31개 pinned frame 으로 제한**한다(Eq. 4). 나머지 frame 은 attach pass 에서 pinned KV 만 읽는다. | §3.3: π³ 에 batch 당 4/8/16개 근접 key 를 추가하면 상대 translation error +14%/+70%/+230%, 16개일 때 성공률 94%→78%. VGGT 에 근접 key 8개를 넣으면 +80%, 전역 샘플 8개를 넣으면 +4%(VGGT)/+13%(π³). S7/L1260·L3439: MegaLoc FPS 로 내용 기반 선택을 하면 π³ ATE +9.3%, 성공률 −2pt. §3.5: frozen VGGT 실패는 "large rooms"에서 나고, 카메라 경로 범위로 성공·실패를 가르면 AUROC 0.86. Tab. 5: refocusing 이 없으면 성공률 −10pt, AbsRel +29.0%. | ScanNet(50 scenes, 500–4,000 frame), 7-Scenes, NRGBD(whiteroom 1,676 frame), TUM RGB-D, Replica, KITTI. Replica 의 multi-room 여부는 미확인. |
| **[추가] Good Token Hunting 2605.23892** | VGGT, π³ | 예 | inter-frame 선택은 **MegaLoc place-recognition feature 에 대한 FPS**(K-center)다. intra-frame 선택은 global attention entropy 로 레이어를 나눈다(Fig. 4: VGGT global 0–23 중 초반은 균일, 중·후반은 spiking). | 각 query 가 볼 수 있는 K/V 를 K 개 frame 으로 제한하고, frame 안 token 을 downsample 한다. | **Tab. 1** (7-Scenes, K=25) ATE: temporal nearest 0.7588, **co-visibility 높은 순 0.3813, 낮은 순 0.1840, attention max-pool 0.3879**. (diversity FPS 결과는 Fig. 3) **Tab. 3** (VGGT, σ=3) ATE: Standard L0–8 0.0679, **L9–16 0.1234**, L17–23 0.0743, Activation L9–16 0.0711. Base 0.0698. | 7-Scenes, ScanNet 등. Replica 언급 있음. 세부는 미확인. |
| ReDT 2610.25517 | 신규 학습 모델 | 아니오 | frame 마다 고정 크기 basis token 을 쓰고, TTT 로 view 간 대응을 계산한다. | attention 구조 자체를 바꾼다. | 해당 없음 | ETH3D(2K, 100 view), HD 벤치 |

---

## 3. 논문별 "가장 가까운 기여 / 같은 점 / 다른 점" (사실만)

| 논문 | 가장 가까운 기여 | 같은 점 (사실) | 다른 점 (사실) |
|---|---|---|---|
| Eco3R | C1(신호), C3(실패 검출) | frozen VGGT/π³ 의 global block 별 attention 과 co-visibility 의 상관을 레이어마다 측정한다. 상관이 중간 block(VGGT 13–15)에서 정점을 찍는다고 보고한다. attention 기반 실패 점수(Alignment Score)를 training-free 로 정의한다. | 신호는 attention share(쌍 단위, 먼 frame)와 divergence 이고, Key cosine 은 쓰지 않는다. room 분리는 다루지 않는다. 분할 대신 균등 pinned key 로 전역 단일 추론을 한다. 실패 보정은 band fine-tune(학습)이다. "large rooms"는 실패 원인 분석에 등장하지만 방 단위 분할은 없다. |
| RetrieveVGGT | C1(Key 기반 frame relevance), C3(budget frame 선택) | per-head patch-mean Key(와 Query) descriptor 로 frame 간 relevance 를 계산한다. 이 relevance 로 어떤 frame 의 KV 를 쓸지 고른다. budget N 이 고정돼 있다. | layer 0(첫 global block)을 쓰고, Q·K 내적이다(cosine 아님). backbone 은 StreamVGGT 다. covisibility·room 분리의 예측력은 검증하지 않고 재구성 정확도로만 평가한다. room 인식·OOM·pose-jump 검출은 없다. |
| OVGGT++ | C1(mean-key signature), C2(chunk stitching), C3(KF 선택) | frame 의 post-RoPE key 평균(정규화)을 frame signature 로 쓰고 cosine distance 로 anchor frame 을 고른다. chunk 를 similarity alignment 와 loop closure 로 stitching 하는 backend 가 있다. | 레이어마다 독립 계산하고 모든 temporal-causal layer 에 적용한다(특정 레이어 선택 없음). 목적은 viewpoint coverage 이고 room 분리 판정은 없다. split gate 가 없다. backbone 은 StreamVGGT 다. |
| FrameVGGT | C1, C3 | frame segment 의 mean key 와 cosine distance 로 유지할 frame 을 고른다. 레이어마다 따로 고른다. | 저자는 mean key 를 "retrieval-space proxy"로만 규정하고 공간 topology 모델링은 하지 않는다고 명시한다. backbone 은 StreamVGGT 다. room·covisibility 예측은 평가하지 않는다. |
| KV-Tracker | C3 | **π³** keyframe 의 global attention KV 를 cache 해 scene representation 으로 쓰고, 새 frame 은 이 cache 에 attention 해 pose 를 추적한다. 학습이 없다. 저신뢰 keyframe 은 거부한다. | keyframe 은 각도 임계로 고르고 budget 기반 선택은 아니다. room 인식·Out-of-Map·pose-jump 검출은 본문에 없다. 단일 workspace·object 규모다(Fig. 6, 24 GB 에서 ~110 frame). |
| VGGT4D | C1(레이어별 masking 개입) | training-free 로 VGGT 내부 attention 에 레이어 선택적 masking(Key 억제)을 한다. 전 레이어 masking 이 masking 없음보다 나쁘다고 보고한다(Tab. 6). | masking 대상은 dynamic object token 이고 room 간 frame 쌍이 아니다. 얕은 layers 1–5 를 쓴다. 데이터는 동적 장면이다. |
| Ground4D ② | C1(레이어별 masking 개입) | training-free 로 global layer 범위별 K/V masking 을 ablation 했다. 전 레이어(1–24) masking 의 저하를 보고한다(Tab. IV). | masking 대상은 dynamic token(SAM mask)이고 room 쌍이 아니다. 최적 범위는 얕은 1–5 다. |
| HD-VGGT | C1(masking) | 얕은 레이어에서 Key 를 0 으로 만드는 개입이다. | 학습 모델이다. 대상은 불안정 token 이다. 레이어 범위 ablation 수치는 미확인이다. |
| Zebra3D | C1(레이어 민감도) | π³·VGGT global stage 별로 개입(치환)했을 때 민감도가 깊이에 따라 다르다고 보고한다. 중간 stage 의 attention 이 집중돼 있다. | 개입은 sparse/linear 치환(효율 목적)이고 frame 쌍 차단은 없다. covisibility·room 과의 연결은 없다. |
| Good Token Hunting | C1(쌍 차단), C3(frame 선택) | 각 query 가 볼 K/V frame 을 제한하는 training-free 개입이다. co-visibility 높은 순·낮은 순 선택과 attention max/mean 선택을 비교했고, 이들이 diversity(FPS)보다 나쁘다고 보고한다(Tab. 1, 7-Scenes). 중간 레이어(9–16) downsampling 이 가장 해롭다(Tab. 3). | frame 선택 신호는 외부 MegaLoc feature 이고 내부 Key 가 아니다. 목적은 가속이다. room 분리는 다루지 않는다. |
| SAF3R | C1(레이어/head 구조) | VGGT/π³ global attention 의 레이어·head 별 기능을 분류한다(중간 레이어는 cross-view correspondence). training-free 다. | head 마다 sparse kernel 을 쓰는 효율 목적이다. covisibility 예측이나 room 분리는 없다. |
| LoopVGGT | C1(training-free 내부 개입) | frozen VGGT/π³ 내부를 training-free 로 개입한다. 개입 위치(window)에 따라 이득과 손해가 갈리고, 후반 window 가 해롭다고 보고한다. | 개입 종류는 레이어 반복이고 masking·KV 주입은 아니다. |
| Evict3R / InfiniteVGGT / XStreamVGGT / OVGGT / STAC | C3(KV budget) | streaming VGGT 의 KV 를 training-free 로 고정 budget 아래 줄인다. attention score(Evict3R·STAC), key cosine/diversity(InfiniteVGGT·OVGGT·STAC merge), pooled Q·K(XStreamVGGT)를 쓴다. 첫 frame 을 보존한다. | 선택 단위는 token 이다(frame·room 아님). backbone 은 StreamVGGT/STream3R 이다(π³ 아님). room 인식·OOM 검출은 없다. 평가는 7-Scenes·NRGBD 같은 단일 방 위주다. |
| VGGT-Prime / VGGT-Ω / ReDT / StreamVGGT | §II-B 효율 배경 | global attention 비용을 줄이는 구조 변경 또는 head 치환이다. | 모두 학습·fine-tune 을 쓴다. training-free 가 아니다. |
| Ground4D ① | 없음 (낮음) | VGGT 를 쓴다. | attention 개입이 없고 학습 모델이다. |
| IncVGGT | 미확인 | 미확인 | 미확인 |

---

## 4. 기여별 최근접 (사실 요약)

**C1 — 내부 신호(S^(K), S^(A))로 covisibility와 room 분리 예측**
- Eco3R §3.2·Fig. 4b: VGGT global block 별 "attention share 대 surface co-visibility" rank correlation 은 block 0–9 에서 ≤0.16, block 13–15 에서 0.66–0.68 이다(ScanNet 50 scene, 31 pinned frame). π³ 도 divergence 추세가 비슷하다고 보고한다. room 단위 분리 분석은 없다.
- RetrieveVGGT §3.2: layer 0 의 per-head patch-mean Q·K 를 frame relevance 로 쓴다. Tab. 3(a)에서 DINOv2 descriptor 보다 낫고(0.0312 대 0.074–0.087), every-layer 선택은 이득이 없다(0.0325).
- OVGGT++ §4.3(post-RoPE mean key, cosine)과 FrameVGGT(segment mean key, cosine)는 mean-key 를 frame 표현으로 쓴다. 목적은 coverage·중복 제거이고 covisibility 예측 검증은 없다.
- InfiniteVGGT Tab. 4 와 OVGGT Tab. S2 는 eviction 신호로 attention weight 대 key cosine/FFN residual 을 비교했다.
- Good Token Hunting Tab. 1 은 co-visibility 기반·attention 기반 frame 선택이 diversity 선택보다 낮다고 보고한다(7-Scenes, K=25).
- 레이어 대응: Eco3R 은 "block 13–15"(0-index, 24 global block), SAF3R 은 π³ global block 18개라고 적는다. 우리 원고의 L31/L22 와의 대응은 미확인이다.

**C1 — training-free 내부 개입(레이어별 masking, KV 주입)이 일관되지 않은 결과**
- 레이어 범위 masking 의 손해를 보고한 논문: VGGT4D Tab. 6(전 레이어 mask ATE 0.0302 대 mask 없음 0.0131), Ground4D② Tab. IV(L1–24 ATE 0.040 대 L1–5 0.010 대 없음 0.012). 두 논문의 masking 대상은 모두 dynamic token 이다.
- key 를 늘리거나 바꾸는 개입의 손해를 보고한 논문: Eco3R §3.3(근접 key 를 추가하면 RTE +14/70/230%), Good Token Hunting Tab. 3(L9–16 downsampling ATE 0.1234 대 base 0.0698), Zebra3D Tab. 3(d)(front-sparse 배치 시 π³ AUC@30 0.033).
- 이 감사에서 읽은 논문 중 room(장소) 간 frame 쌍을 차단하는 masking 이나 multi-frame bridge KV 주입을 실험한 논문은 확인되지 않았다.

**C2 — Split-or-Keep, K-way split, Sim(3) stitching**
- OVGGT++ §4.4 LHOB: chunk 예측을 similarity alignment, loop closure, seam smoothing 으로 stitching 한다(분할 기준은 고정 chunk).
- Eco3R §3.5: frozen VGGT(31 key)의 실패가 "large rooms"에서 발생하고 카메라 경로 범위로 성공·실패를 가르면 AUROC 0.86 이다. 대응책은 분할이 아니라 band fine-tune 이다.

**C3 — Budget KF 선택, Pi3 KV-cache 추적, KV-cache room 인식·OOM·pose-jump**
- KV-Tracker: π³ keyframe KV-cache 기반 실시간 추적(27 FPS, training-free)이다. keyframe 은 각도 임계로 추가하고 저신뢰 keyframe 은 거부한다. room 인식·OOM·pose-jump 검출은 없다.
- Eco3R: 균등 31 pinned frame 이 내용 기반(MegaLoc FPS) 선택보다 낫다(π³ ATE +9.3%, 성공률 −2pt). Alignment Score(block 13 divergence p90)로 500장 full VGGT에서 장면 단위 실패를 검출한다(AUROC 0.91). frozen VGGT 31-key pin pass는 0.84, Eco3R offline은 0.78이다(§4.2, S8).
- RetrieveVGGT(Q·K budget N), OVGGT++(mean-key anchor), FrameVGGT(mean-key segment)는 frame 단위 budget 선택이다. 모두 StreamVGGT 기반이다.

---

## 5. 미확인

- **IncVGGT**: arXiv ID 를 찾지 못했다. ICLR 2026 게재는 iclr.cc poster 10010837, mlanthology, OpenReview forum CezA1eLa1Y 로 확인했다. 전문(방법·신호·레이어·수치)은 읽지 못했다(OpenReview PDF 차단).
- **Ground4D**: 원고가 2605.04435 와 2606.28828 중 어느 쪽을 인용하는지 확인해야 한다.
- **레이어 번호 대응**: 우리 원고의 π³ L31 / VGGT L22 와 각 논문의 레이어 번호가 어떻게 대응되는지 미확인이다.
- **multi-room 여부**: Replica(Eco3R 등), HiRoom(LoopVGGT·SAF3R), Long3D(InfiniteVGGT·OVGGT 등), BLS-20K(OVGGT++)의 scene 목록은 확인하지 않았다. multi-room 여부는 미확인이다.
- **그림에서만 본 값**: VGGT-Prime Fig. 2(b) head pruning 곡선, Eco3R Fig. 4 의 π³ correlation 값, Good Token Hunting Fig. 3 diversity 선택 수치, FrameVGGT Tab. 3–4 수치, STAC Tab. 6 수치, SAF3R Tab. 5 의 비-Uniform 행. 모두 미확인이다.
- **HD-VGGT**: shallow layer 범위(L_shallow)의 구체 번호와 레이어 ablation 은 미확인이다.
- **VGGT-Ω**: "register attention only" 의 정확한 수치는 없다(본문 서술만 있다).
- **arXiv Comments 가 아닌 출처의 venue** (확정 아님):
  - StreamVGGT: ICLR 2026 (검색 결과의 proceedings.iclr.cc 항목, 제목 "Streaming Visual Geometry Transformer")
  - KV-Tracker: CVPR 2026 (Eco3R 참고문헌 [46], CVF open access 검색 결과)
  - RetrieveVGGT: NeurIPS 2026 (STAC++·Eco3R 참고문헌, 검색 결과)
  - GHOST: NeurIPS 2026 (STAC++ 참고문헌)
  - SAIL-Recon: 3DV 2026 (Eco3R 참고문헌)
  - RegVGGT: ECCV 2026 (STAC++ 참고문헌)
- **발견했지만 감사하지 않은 관련 논문** (전문 미감사):
  - GHOST 2605.15852: training-free StreamVGGT eviction, frame/token 2단 중요도, cosine 기반 layer budget. 일부 grep 만 했다.
  - STAC++ 2611.28793: 위 STAC 행에 부분 기재했다.
  - RegVGGT: ID 미확인.
  - Slot3R 2610.12282
  - Spark3R 2605.06270
  - SAIL-Recon: ID 미확인
  - StreamCacheVGGT 2604.15237
  - SceneBound 2611.00756
  - LASER
  - LingBot-Map
- **XStreamVGGT**: 2건 중 어느 쪽을 정본으로 인용할지는 원고 판단이 필요하다. 본문 수치(Tab. 1–4)는 2601.01204 기준이다.
