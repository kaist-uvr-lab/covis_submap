# 관련연구 그룹 A — 동결 모델 내부 신호로 공가시성·대응·뷰 선택 읽기 (사실 대조)

- 작성일: 2026-12-10
- 방법: arXiv ID 는 `export.arxiv.org/api/query?id_list=` 로 제목·제1저자·판·comments/journal_ref 직접 조회. 본문은 `arxiv.org/html/<ID>` 전문을 받아 텍스트로 바꾼 뒤 방법·표 절을 grep 해서 읽음 (초록·요약에 의존하지 않음). HTML 수식이 텍스트에서 빠진 곳은 원본 HTML 의 `alttext` 로 복원.
- 게재처: arXiv comments·journal_ref 는 10편 모두 비어 있음. 게재처는 공식 출처(CVF open access 목록, 저자 저장소 README/설명)에서 확인된 것만 적고 출처를 붙임. 나머지는 "게재처 미확인".
- 원칙: 사실만 적음. 신규성·우열 판정은 하지 않음. 확인 못 한 것은 "미확인".
- 다운로드 사본: `D:/AI_Workspace/temp/claude/s/589298738616/scratchpad/rw_A/` (임시)

## 0. 비교 기준 (우리 원고)

- C1: 동결 π³(36층 decoder, 홀수 층이 global) L31 과 VGGT global L22 에서 head별 patch-mean Key cosine $S^{(K)}$, 전체 패치 간 attention 질량 $S^{(A)}$ 를 forward(KV cache 생성) 중에 읽어 쌍별 공가시성(GT z-buffer 대비 ROC AUC 0.96/0.90)과 방 분리(AUC ~1.0). XFeat/SALAD 와 비교. Oracle 층 attention masking, 다중 프레임 KV 주입은 일관된 개선 없음. 학습 없음.
- C2: $S^{(K)}/S^{(A)}$ 기반 Wide-Margin Split-or-Keep 게이트, 재귀 K-way spectral 분할, top-k bridge 프레임, Kruskal MST + 2단 trimmed Umeyama Sim(3). 실내 다중 방(Multiagent Replica Apart-1/2, ScanNet, TUM).
- C3: 같은 내부 신호로 예산 KF 선택(포화 커버리지 + 연결 하한), 비-KF 는 Pi3 KV cache(use_cache)로 추적. KV cache 기반 온라인 방 인식·Out-of-Map·포즈 튐 탐지 (L31 Key, 외부 VPR 없음).

### 층 번호 대응 주의 (사실 + 가정)

- 우리 π³ L31: 36층 decoder 에서 홀수 층이 global 이면 global 층만 0부터 세었을 때 index 15 (= (31−1)/2). 이 대응은 "0-based, 홀수=global" 가정에서만 성립.
- 다른 논문의 π³ 층 표기: LMSA 는 "18 global layers" 로 셈, AVGGT 는 global attention index 0–17 로 셈, RobustVGGT 부록은 "layer 17" 이라고만 적고 기준(전체/global, 0/1-based)은 밝히지 않음 → 같은 층인지 미확인.
- VGGT 층 표기: Co-VGGT 는 층 범위를 [1,24] 로 적음 (1-based). VGGT-SLAM 2.0 의 "layer 22" 는 0/1-based 여부 미확인 (본문·공개 코드에서 확인 못 함). 우리 VGGT L22 와 같은 블록인지 미확인.

---

## 1. 논문별 정리

### A1. Co-VGGT — What VGGT Knows About Overlap: Probing Geometric Foundation Models for Co-Visibility

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2607.09503v1, Filippo Ziliotto 외 4인(저자 수 API 기준 4), 2026-07-10. comments 없음. 게재처: ECCV 2026 — 제1저자 GitHub 저장소(filippoziliotto/covisibility-probing) 설명문에만 있음, 공식 학회 페이지로는 미확인 |
| backbone | VGGT (동결) |
| 학습 여부 | 본 방법은 학습함: projector·learned-query summarizer·layer별 expert MLP·gate 로 된 MoE head(~7.5M, abstract) 를 BCE 로 학습 (§3, Eq.5). 별도로 학습 없는 zero-shot 기준선 있음 (§3.1) |
| 신호·층 | 층별 patch-token feature(hidden state) $T^{(\ell)}$ (§3 "Backbone and Summarization"). Key·attention 아님. Zero-shot: 층별 pooled embedding 의 cosine 을 여러 층 평균 (Eq.6), pooling 연산 종류 미기재 → 미확인. Zero-shot 최고는 층 [19,24] (Tab.6, 부록 A.1). MoE gate 분석: 층 0–12 가중치 ≈0, 음성 쌍은 L17(peak 0.37–0.41), 양성은 multiview L15 / pairwise L18–L23 (§4.4, Fig.6) |
| 입력 설정 | 같은 장면의 sparse 실내 뷰 집합 (§3 "Problem Setup"). Co-VisiON 의 Gibson·HM3D (Habitat 렌더) |
| 출력·과제 | 쌍별 이진 공가시성 → 공가시성 그래프 |
| 데이터 | Co-VisiON (Gibson 85 scenes, HM3D 755 scenes) (§4.1) |
| 수치 (C1 관련) | 지표는 best-threshold Graph IoU(IoU*) 와 "AUC = IoU-threshold 곡선 아래 면적" (§4.1) — ROC AUC 아님. 학습 head pairwise Gibson 0.85/0.78, HM3D 0.84/0.78 (Tab.1). Zero-shot pairwise Gibson IoU* 0.50 / AUC 0.31, 층 [19,24] 에서 0.52/0.36 (Tab.6). 런타임 VGGT 50/150 ms (2/10장, H100) (§4.6) |
| 가장 가까운 기여 | C1 |
| 같은 점 | 동결 VGGT 내부 표현에서 공가시성을 읽음. 깊은 층에 신호가 몰린다고 보고 |
| 다른 점 | 신호가 hidden-state feature (우리는 Key cosine·attention 질량). 주 방법은 학습 head (우리는 학습 없음). 지표가 Graph IoU·IoU-threshold AUC 라 우리 ROC AUC 0.96/0.90 과 수치 비교 불가. 데이터가 Habitat 렌더 sparse 뷰 (우리는 Replica/ScanNet/TUM 연속 영상, 다중 방). π³ 없음. 서브맵 분할·KF 선택 없음 |

### A2. VGGT-SLAM 2.0: Real-time Dense Feed-forward Scene Reconstruction

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2601.19887v2, Dominic Maggio 외 1인, 2026-01-27. comments 없음. 게재처: RSS 2026 — MIT-SPARK/VGGT-SLAM README("May 2026: VGGT-SLAM 2.0 Accepted to RSS 2026") |
| backbone | VGGT (동결) |
| 학습 여부 | 검증 신호는 학습 없음 ("without any fine-tuning", §I contribution 3) |
| 신호·층 | VGGT layer 22 의 attention. 두 이미지(query, retrieved)를 넣고 $\gamma_t=\max_{q\in Q^{(2)}}\frac{\mathrm{Softmax}(Q^{(2)}K^{(1)\top})}{\max_{q\in Q^{(1)}}\mathrm{Softmax}(Q^{(1)}K^{(1)\top})}$, $\alpha_{match}$ = 상위 25% 평균 (Eq.5–6). Q·K 는 head 평균. 21·23층에서는 spotlight 패턴이 뚜렷하지 않다고 서술 (§IV-B, Fig.4) |
| 입력 설정 | 2-frame 루프 후보 쌍. SALAD 가 낸 후보를 검증 (외부 VPR 사용 유지) |
| 출력·과제 | 루프 폐합 후보 수락/거부 (임계 0.85, SALAD 임계 0.95 로 완화) (§V) |
| 기타 구조 | 키프레임 노드 + submap 내부/사이 edge 의 factor graph, 15-DoF→ 키프레임별 homography 보정, GTSAM 전역 최적화 (§IV-A, IV-C). submap 크기 16 프레임 타이밍 (Fig. 캡션) |
| 데이터 | TUM RGB-D (ATE, Tab.I), Clio (cubicle/apartment/office), LaMAR HGE |
| 수치 | 루프 수 검증 없음/있음: Cubicle 2→5, Apartment 0→9, Office X(오검출)→4 (Tab.II). LaMAR Recall@1: SALAD 88.45→90.13, NetVLAD 85.92→89.08 (Tab.III). TUM 평균 ATE 4.1 cm (§V) |
| 가장 가까운 기여 | C1 (층 22 attention 으로 쌍 겹침 판정), C3 (루프/재방문 판정) |
| 같은 점 | 동결 VGGT 깊은 global 층의 Q/K attention 으로 두 프레임 겹침을 판정, 학습 없음. submap 기반 SLAM |
| 다른 점 | 신호가 2장 입력 attention 비율의 top-25% 평균 (우리는 head별 patch-mean Key cosine, 전체 패치 간 attention 질량). 외부 VPR(SALAD) 후보를 검증하는 역할 (우리 C3 는 외부 VPR 없이 KV cache 로 인식). submap 은 고정 크기 연속 분할, 공가시성 기반 분할·MST 정합 없음. π³ 없음. 층 22 가 우리 L22 와 같은 블록인지 미확인(색인 기준) |

### A3. RobustVGGT — Emergent Outlier View Rejection in Visual Geometry Grounded Transformers

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2512.04012v1, Jisang Han 외 7인, 2025-12-03. comments: 프로젝트 페이지만. 게재처: CVPR 2026 — CVF open access CVPR2026 목록에 동일 제목 있음, 프로젝트 페이지에도 표기. (작업 지시의 "RobustVGGT" 는 이 논문의 프로젝트명; arXiv 제목은 위와 같음) |
| backbone | VGGT (본문), π³ (부록 B "Analysis on Pi3") |
| 학습 여부 | 학습 없음 ("without retraining or architectural changes", Fig.5) |
| 신호·층 | 최종 층 $\ell^\star$ 의 (i) head 평균 attention 에서 query 이미지→context 이미지 토큰 평균 $r^{att}$ (Eq.1), (ii) L2 정규화 feature 의 pixel-wise 상관 평균 = 평균 cosine $r^{feat}$ (Eq.2–3). 층별 clean–distractor gap 이 마지막 층에서 최대 (§3.4, Fig.3). π³ 는 "layer 17" 사용 (색인 기준 미기재) |
| 입력 설정 | 같은 장면 clean 뷰 + 다른 장면에서 균일 추출한 distractor 를 섞은 집합 (§4.1 Evaluation protocol). 사용자가 query(anchor) 이미지를 지정 |
| 출력·과제 | 단일 전역 임계 τ 로 view 거부 → 남은 뷰로 VGGT 재실행 (Eq.4). 포즈·다중뷰 깊이 |
| 데이터 | Phototourism, On-the-Go, RobustNeRF, ETH3D |
| 수치 | distractor 거부 성공률 평균: Phototourism att 0.890 / feat 0.841, On-the-Go att 0.884 / feat 0.936 (Tab.4). MegaLoc 0.521/0.425, DINOv3 0.000/0.261 (Tab.4). π³ 에서는 거부 성공률이 상대적으로 낮다고 서술 (부록 Tab.7) |
| 가장 가까운 기여 | C1 (방/장면 분리), C3 (Out-of-Map 류 판정) |
| 같은 점 | 동결 VGGT·π³ 깊은 층의 attention 과 feature cosine 으로 관련 없는 뷰를 가름, 학습 없음. VPR(MegaLoc)·DINO 와 비교 |
| 다른 점 | distractor 가 다른 장면/다른 데이터 (우리는 같은 건물 안 다른 방). 최종 층 사용 (우리는 π³ L31, VGGT L22). 기준 이미지 대비 1-vs-나머지 점수 + 거부 (우리는 쌍별 행렬 → 분할·MST). 신호가 attention 평균·hidden feature cosine (우리는 Key cosine·전체 패치 간 attention 질량). 온라인 KV cache·KF 선택 없음 |

### A4. RetrieveVGGT — Attention Itself Could Retrieve. RetrieveVGGT: Training-Free Long Context Streaming 3D Reconstruction via Query-Key Similarity Retrieval

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2605.09644v1, Zichen Zou 외 3인, 2026-05-10. comments 없음. 게재처 미확인 |
| backbone | StreamVGGT (causal VGGT, 공개 체크포인트, fine-tuning 없음) (§5 설정) |
| 학습 여부 | 학습 없음 (abstract, §3) |
| 신호·층 | 첫 global attention 층(layer 0)의 Q, K 를 patch 토큰만(special 토큰 제외) head별 mean-pool → $\bar q_t,\bar k_i\in\mathbb{R}^{H\times d_h}$ (Eq.2), 관련도 $r(t,i)=\frac1H\sum_h\langle\bar q_t[h],\bar k_i[h]\rangle$ raw dot product (Eq.3). 선택은 layer 0 에서만 하고 모든 층에 재사용 (§3.2) |
| 입력 설정 | 단일 장면 연속 영상 스트리밍 (7-Scenes, NRGBD 등 200–500 프레임) |
| 출력·과제 | 프레임마다 과거 KV cache 에서 고정 예산 B(=48) 프레임 검색 → 메모리 상한 스트리밍 복원. Segment Sampling, pose-aware spatial memory (grid + 방향 bin, 과밀 영역 절반 삭제) (§3.3–3.4) |
| 데이터 | 7-Scenes, NRGBD (복원), Bonn (깊이), TUM-dynamics (포즈), Sintel·KITTI (단기) |
| 수치 | 디스크립터 비교 Acc: DINOv2 L8/L12/L20 0.0740/0.0760/0.0865 vs 첫 층 선택 0.0312, 모든 층 선택 0.0325 (Tab.3a). Top-k 0.0530 vs Segment Sampling 0.0312 (Tab.3b). 점수 함수 Acc: −L2 0.0576, cosine 0.0330, raw dot 0.0314 (Tab.4). full cache 0.0312 vs pose-aware 압축 0.0327 (Tab.3d) |
| 가장 가까운 기여 | C3 (KV cache 기반 프레임 선택·검색), C1 (patch-mean Q/K 유사도) |
| 같은 점 | 동결 모델 global attention 의 patch-mean Key(와 Query) 를 head별로 써서 프레임 관련도를 계산, KV cache 위에서 동작, 학습 없음 |
| 다른 점 | 첫 global 층(우리는 π³ L31 / VGGT L22 깊은 층). 현재 Query–과거 Key dot product (우리는 Key–Key cosine). 목적이 복원용 context 선택 (우리는 공가시성 판정·방 분리·KF 예산·Out-of-Map). 단일 방/장면 시퀀스, 다중 방 분할·Sim(3) 정합 없음. backbone StreamVGGT (π³ 없음) |

### A5. BlazeVGGT: 13× Faster VGGT at 2,000 Frames via Camera Token without Training

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2610.29454v1, Shujun Yao 외 5인, 2026-10-21. comments 없음. 게재처 미확인 |
| backbone | VGGT (VRAM 효율 구현); StreamVGGT·PAGE-4D 로 전이 |
| 학습 여부 | 학습 없음 |
| 신호·층 | 각 global attention 블록의 camera token. 시퀀스 평균을 빼고 정규화 → cosine distance → RBF 커널 (Eq.4–6) → greedy DPP 로 K/V 뷰 선택, Query 는 전 프레임 유지. 분석: 얕은 층 camera token 은 이웃 뷰(Near AUC, Recall@10)를, 중간 이후는 전역 뷰 기하(특히 회전)를 더 잘 반영 (§I, Fig.2) |
| 입력 설정 | 단일 장면 긴 시퀀스 (최대 2,000 프레임) |
| 출력·과제 | 프레임 단위 KV sparsification 으로 가속 + 복원 |
| 데이터 | ScanNet-50, 7 Scenes, NRGBD, Tanks & Temples |
| 수치 | 2,000 프레임에서 VGGT 대비 약 13× 빠르고 CD 0.41→0.32 (abstract). 층 범위 ablation: 깊은 층만 적용 시 기준선과 비슷, 앞쪽 층까지 넓히면 CD 개선 (§IV ablation) |
| 가장 가까운 기여 | C3 (뷰 선택), C1 (내부 토큰 유사도로 뷰 관계) |
| 같은 점 | 동결 VGGT 내부 토큰의 cosine 유사도로 뷰 간 관계를 읽고 K/V 프레임을 고름, 학습 없음 |
| 다른 점 | 신호가 camera token (우리는 patch Key 평균·patch attention 질량). 목적이 가속·중복 제거 (우리는 공가시성·분할·KF 예산). 모든 global 블록에서 블록별 선택 (우리는 단일 층). 다중 방 분리 실험 없음 |

### A6. LMSA — Layer-Matched Sparse Attention for Low-Redundancy 3D Reconstruction

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2611.23554v2, Sammam Mahdi 외 3인, 2026-11-17. comments 없음. 게재처 미확인 |
| backbone | VGGT-1B (가중치 불변); π³ 로 예비 전이 (§4.5) |
| 학습 여부 | 학습 없음. 층 분류 통계는 개발 장면에서 1회 dense pass 로 offline 계산 |
| 신호·층 | 층별 mean-token deficit $\bar\Gamma_\ell$ (logit 분산 근사, Eq.3–4). VGGT: 1.5 nats 초과인 matching 층 = 11–16 (정확 attention 유지), 나머지 diffuse 층은 importance-sampled hub key (§3.3–3.4). π³: 18 global 층 중 11–15 와 경계값 7 이 matching (§4.5) |
| 입력 설정 | 단일 장면 32/100 뷰. redundancy ρ = 한 패치 점이 보이는 다른 뷰 수 +1, dense 모델 자체 depth·camera 로 계산해 장면을 low/high redundancy 로만 분류 (§4.1) |
| 출력·과제 | sparse attention 가속 + 포즈(AUC@5)·깊이 |
| 데이터 | ETH3D, Tanks and Temples, TUM, 7-Scenes, DTU (unseen 21 장면 + dev 5) |
| 수치 | unseen low-ρ 13 장면 32뷰: dense 대비 손실 1.4 AUC@5 (AVGGT 10.3, SAF3R 4.5) (abstract, Tab.2). matching 층(10–16)에서 query별 고-lift key 제거 시 AUC@5 0.05/0.13/0.59 로 붕괴 (§3.5). oracle 대응 key lattice 는 dense 와 같음 (§3.5). π³ 전이 손실 4.87 AUC@5 (§4.5) |
| 가장 가까운 기여 | C1 (층별 attention 성질, masking/sparsification 결과) |
| 같은 점 | 동결 VGGT·π³ global 층마다 attention 성질이 다르다는 측정, 학습 없음. 저중첩 장면을 별도로 다룸 |
| 다른 점 | 목적이 가속; 공가시성 점수·방 분리 출력 없음. 층 분류용 통계(logit 분산) 이며 쌍별 유사도 아님. 우리 C1 의 "oracle masking 일관 개선 없음" 과 대응되는 사실: LMSA 는 matching 층을 sparse 화하면 정확도 손실, oracle 대응 key 만 남기면 dense 수준 (§3.5) |

### A7. AVGGT: Rethinking Global Attention for Accelerating VGGT

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2512.02541v2, Xianbing Sun 외 7인, 2025-12-02. comments 없음. 게재처: CVPR 2026 — CVF open access CVPR2026 목록에 동일 제목 |
| backbone | VGGT, π³ |
| 학습 여부 | 학습 없음 |
| 신호·층 | head 평균 patch attention 의 top-k 항목 분석. VGGT 대표 층 1·5·12·22: 초기 global 층은 위치 임베딩/고정 hub 위주, 중간 층(예: 12)은 같은 패치·cross-view 대응 위치에 집중, 마지막 층(예: 22)은 다시 균일에 가까움 (§3.1). π³: index 0–9 초기, 10–16 중간(대응 형성), 17 은 3D 구조가 남아 있다고 서술 (부록 8.1). 90° 회전 시험 (부록 8.2) |
| 입력 설정 | 단일 장면 sparse/dense 뷰 |
| 출력·과제 | 초기 global 층을 frame attention 으로 바꾸고, K/V 를 patch subsampling(대각 보존 + mean-fill) 하는 가속 |
| 데이터 | RealEstate10K, TUM-dynamics, DTU (sparse), 7-Scenes 333/800 프레임 (dense), ETH3D·ScanNet·NRGBD (부록) |
| 수치 | 초기 층 K/V 를 mean token 으로 바꾸거나 frame attention 으로 바꿔도 정확도 유지, 마지막 global 층 교체 시 약간 저하 (§3.1, §5.4) |
| 가장 가까운 기여 | C1 (층 선택 근거, masking 결과) |
| 같은 점 | 동결 VGGT·π³ global attention 을 층별로 읽어 cross-view 대응이 중간 층에서 형성된다고 보고 |
| 다른 점 | 공가시성 점수·방 분리 출력 없음, 목적은 가속. VGGT 22층을 "균일, 미세 보정" 층으로 서술 (우리는 VGGT L22 에서 공가시성 신호를 읽음; 색인 기준 동일 여부 미확인). π³ index 15 는 AVGGT 기준 "중간(10–16)" 에 속함 (우리 L31→15 대응은 0-based 가정) |

### A8. On Geometric Understanding and Learned Priors in Feed-forward 3D Reconstruction Models

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2512.11508v2, Jelena Bratulić 외 3인, 2025-12-12. comments 없음. 게재처 미확인 |
| backbone | DUSt3R, VGGT, Depth Anything 3 |
| 학습 여부 | 분석용 2층 MLP probe 를 층별로 학습 (F 행렬 회귀, Sampson loss) (§4.1). attention 대응 분석과 knockout 은 학습 없음 |
| 신호·층 | VGGT·DA3 는 층별 camera token 에 probe, DUSt3R 는 decoder 블록 평균 feature (§4.1). QK attention 에서 source 패치의 최대 attention target 패치가 정답 대응인지 정확도 측정 (§4.2): VGGT 는 층 10–16 의 여러 head 에서 대응, F 복원 급개선은 13–14층. knockout: 중간 층 대응 head 제거 시 Sampson 오차 급증, 초기·후기 무작위 층은 영향 적음 (§4.3, Fig.3) |
| 입력 설정 | 2-view(및 triplet), 같은 장면 |
| 출력·과제 | 해석 분석 (공가시성 판정 과제 아님) |
| 데이터 | ShapeNet 합성(Blender), ETH3D, DTU, MipNeRF360 |
| 가장 가까운 기여 | C1 (층별 attention 의미, masking 결과) |
| 같은 점 | 동결 VGGT 의 global attention QK 공간을 층별로 읽어 cross-view 대응을 측정. attention 개입(knockout) 실험 |
| 다른 점 | 공가시성/방 분리 점수 없음, 대응 정확도·F 행렬 분석. 주 probe 는 학습. π³ 없음. 실내 다중 방·서브맵 없음 |

### A9. FreeView: Robust 3D Reconstruction from Uncurated Views

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2610.33656v1, Junho Kim 외 2인, 2026-10-24. comments 없음. 게재처 미확인 |
| backbone | VGGT, π³ + DINOv2 |
| 학습 여부 | 학습 없음 |
| 신호·층 | (i) DINOv2 CLS cosine 으로 consensus reference 선택 (§III-C), (ii) 재구성 backbone 의 "multi-view aggregation 이후" spatial feature 를 L2 정규화·평균·재정규화한 이미지 디스크립터의 유사도 (Eq.8–9). 정확한 층 번호는 본문에서 확인 못 함 → 미확인. 두 단서별 임계는 Otsu 로 집합마다 결정, 둘 다 낮을 때만 거부 (Eq.10–11) |
| 입력 설정 | 같은 장면 clean 뷰 + 다른 장면 distractor 혼합 (RobustVGGT 프로토콜 계열) |
| 출력·과제 | 기준 뷰 자동 선택 + distractor 거부 → 복원 |
| 데이터 | Phototourism, On-the-Go, ETH3D |
| 가장 가까운 기여 | C1 (장면 분리), C3 (Out-of-Map 류) |
| 같은 점 | 동결 VGGT/π³ 내부 feature 의 cosine 을 뷰 관련도로 사용, 학습 없음, 집합별 적응 임계 |
| 다른 점 | 외부 DINOv2 디스크립터를 함께 씀 (우리 C3 는 외부 VPR 없음). 신호가 aggregation 후 hidden feature (우리는 Key·attention). distractor 가 다른 장면 (우리는 같은 건물 다른 방). 분할·정합·KF 선택 없음 |

### A10. Block-Sparse Global Attention for Efficient Multi-View Geometry Transformers (v1 제목: Faster VGGT with Block-Sparse Global Attention)

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2509.07120v2, Chung-Shien Brian Wang 외 3인, 2025-09-08. v1 제목 "Faster VGGT with Block-Sparse Global Attention", v2 에서 변경. comments: 프로젝트 페이지만. 게재처: CVPR 2026 — CVF open access CVPR2026 목록 + 프로젝트 페이지 |
| backbone | VGGT, π³, MapAnything |
| 학습 여부 | 학습 없음 (abstract) |
| 신호·층 | head 평균 global attention (예: VGGT layer 15) 의 질량이 cross-view 대응 패치 쌍에 집중 (§3.2, Fig.3–4). 중간 층이 최대값·sparsity 가 큼. layer-drop: 중간 층 하나만 빼도 성능 급락, 초기·후기는 강건 (§3.3, CO3Dv2). 블록 마스크는 Q/K 평균 pooling 후 유사도 softmax → top-k + CDF 임계 (§4.1) |
| 입력 설정 | 단일 장면 다중 뷰 |
| 출력·과제 | block-sparse global attention 가속 |
| 데이터 | RealEstate10K, CO3Dv2, TUM, ScanNet (포즈), 7-Scenes, NRGBD, DTU, ETH3D (pointmap), Tanks & Temples |
| 가장 가까운 기여 | C1 (attention 질량의 의미, masking 결과) |
| 같은 점 | 동결 VGGT·π³ global attention 질량이 cross-view 대응에 몰린다는 관찰, 학습 없음. 블록 Q/K 평균 pooling 유사도 사용 |
| 다른 점 | 블록 Q/K 유사도는 attention 마스크 예측용 (우리는 프레임 쌍 공가시성 점수). 공가시성 판정·방 분리·분할 없음 |

---

## 2. 추가 후보 (그룹 A 범위: 학습 없이 내부 신호로 검색/겹침)

### A11. MASt3R-SfM: a Fully-Integrated Solution for Unconstrained Structure-from-Motion

| 항목 | 내용 |
| --- | --- |
| 서지 | arXiv 2409.19152v1, Bardienus Duisterhof 외, 2024-09-27 (arXiv abs 페이지로 확인; API 는 429). comments 없음. 게재처 미확인 |
| backbone | MASt3R (DUSt3R 계열, 동결) |
| 학습 여부 | 네트워크 학습 없음. ASMK 의 whitening 행렬과 k-means codebook 은 대표 feature 집합에서 1회 계산 (§4.1 "Image retrieval"). HOW 식 소형 projector 학습도 시도했으나 비슷 (§4.1) |
| 신호·층 | 동결 encoder 출력 token 을 local feature 로 보고 ASMK 로 이미지 유사도 행렬 S∈[0,1]^{N×N} → sparse scene graph(공가시성 그래프) (§4.1) |
| 입력 설정 | 비정렬 이미지 모음 (최대 >1000장) |
| 가장 가까운 기여 | C1, C2 (내부 표현으로 공가시성 그래프 구성) |
| 같은 점 | 동결 기하 모델 내부 token 으로 공가시성 그래프를 만듦, 학습된 가중치 추가 없음 |
| 다른 점 | encoder token(attention 이전, cross-view 상호작용 없음) + codebook 집계 (우리는 decoder global 층 Key·attention). 방 단위 분할·bridge 가중 정합과 목적이 다름. 카메라 파라미터화에서는 maximum spanning tree와 hierarchical tree를 비교함(부록 F, Table 11), global 최적화 SfM |

### 참고: 범위 밖으로 둔 것 (사실)

- Good Token Hunting (arXiv 2605.23892, 본문 확인): 동기 실험 Table 1 의 "co-visibility" 는 외부 place recognition 모델 feature cosine 으로 근사 (§3.2), 주 방법의 프레임 다양성 선택도 같은 외부 feature 사용 (부록 A). 같은 Table 1 에 attention 최대/평균 점수 기반 선택(3a/3b) 비교가 있음. 내부 신호로 공가시성을 읽는 방법은 아님.
- Graph3R (arXiv 2610.16272, 통합 문서 기준): LoRA + 학습 head → 학습 없는 그룹 A 범위 밖 (이번에 본문 재확인 안 함).
- arXiv 검색(export API search_query) 은 이 작성 시점에 HTTP 429 로 결과를 받지 못함 → 추가 후보 탐색 미완.

---

## 3. 기여별 최근접 (사실 차이 한 줄)

- C1 (내부 신호로 쌍 공가시성·방 분리)
  - Co-VGGT: 동결 VGGT hidden feature + 학습 MoE head, 학습 없는 cosine 은 Gibson IoU* 0.50 (지표가 Graph IoU, ROC AUC 아님).
  - VGGT-SLAM 2.0: VGGT layer 22 Q/K attention 비율 top-25% 평균으로 2장 겹침 판정, SALAD 후보 검증용.
  - RobustVGGT: 최종 층 attention·feature cosine, distractor 는 다른 장면.
  - RetrieveVGGT: 첫 global 층 patch-mean Q·K dot product (cosine 은 Acc 0.0330 vs dot 0.0314, Tab.4).
  - FreeView: aggregation 후 feature + DINOv2, Otsu 임계, distractor 는 다른 장면.
  - 음성 결과 대응 사실: LMSA(matching 층 sparse 화 시 손실, oracle 대응 key 만 남기면 dense 수준), AVGGT(초기 층 K/V mean token 대체해도 유지), Block-Sparse(중간 층 1개 drop 시 급락), 2512.11508(중간 층 대응 head knockout 시 F 복원 실패). 우리: oracle 층 masking·다중 프레임 KV 주입 일관 개선 없음.
- C2 (공가시성 기반 분할·bridge·Sim(3) 정합)
  - 그룹 A 10편 중 공가시성 점수로 서브맵을 분할하는 논문은 없음. VGGT-SLAM 2.0 은 고정 크기 submap + factor graph, MASt3R-SfM 은 내부 token 유사도로 scene graph 를 만들되 방 단위 분할 없음.
- C3 (예산 KF 선택·KV cache 인식·Out-of-Map)
  - RetrieveVGGT: KV cache 에서 patch-mean Q/K 로 과거 프레임 검색 + pose-aware 메모리 압축 (목적은 복원 context).
  - BlazeVGGT: camera token 커널 + DPP 로 K/V 뷰 선택 (목적은 가속).
  - VGGT-SLAM 2.0: 루프 검증은 내부 attention, 후보 생성은 외부 VPR(SALAD).
  - RobustVGGT/FreeView: 장면 밖 뷰 거부 (기준 뷰 대비, 오프라인 집합).

## 4. 미확인 목록

- Co-VGGT 의 zero-shot pooling 연산 종류 (본문 "a pooling operator" 만).
- Co-VGGT ECCV 2026: 저자 저장소 설명문에만 있음, 공식 학회 목록 미확인.
- VGGT-SLAM 2.0 "layer 22" 의 0/1-based 기준 → 우리 VGGT L22 와 같은 블록인지.
- RobustVGGT 부록의 π³ "layer 17" 의 색인 기준(전체 decoder / global, 0/1-based).
- 우리 π³ L31 ↔ global index 15 대응은 "홀수 층 global, 0-based" 가정.
- FreeView 가 쓰는 backbone feature 의 정확한 층 번호.
- RetrieveVGGT, BlazeVGGT, LMSA, 2512.11508, FreeView 게재처.
- MASt3R-SfM (2409.19152) 게재처.
- arXiv 검색으로 찾을 추가 후보 (API 429 로 미완).


> 신호 정의 정정(2026-12-11): 우리 S^(A)는 전체 patch-to-patch attention 질량을 head와 query patch에 대해 평균한 프레임 쌍 신호다. Bridge의 top-4는 이 행렬에서 상대 클러스터의 프레임 점수 상위 4개를 평균한다. 패치 top-k 연산이 아니다. 구현 근거: src/pi3_probe/probe_core.py, src/interventions/auto_partition.py.
