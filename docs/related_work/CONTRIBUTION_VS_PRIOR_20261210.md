# 원고 기여점 대 최근접 선행연구 비교 (2026-12-10, T-15)

> **2026-12-11 후속:** [T15_FOLLOWUP_20261211.md](T15_FOLLOWUP_20261211.md)에서 미배정 두 논문·저해상도 검색 범위를 보완했다. RetrieveVGGT head 집계는 [원문 식 (2)–(3)](https://arxiv.org/html/2605.09644v1#S3.SS2)로 확인: **patch 평균 → head별 Q·K 내적 → 점수의 head 평균**이다. 아래의 해당 미조사/상충 표시는 당시 기록이며 이 후속 확인으로 대체한다. 나머지 미확인 항목은 유지한다.

- 비교 기준: `E:\Claude\Projects\Paper2_CovisSubmap\MANUSCRIPT_RAL_DRAFT_KO.md` (12-10 16:37 판) **§I 기여 1~3 원문**. 세부 주장 단위로 쪼개 비교한다.
- 근거: 같은 폴더 `group_A_internal_signals.md`, `group_B_partition_stitching.md`, `group_C_kf_recognition.md`, `group_D_kv_streaming_intervention.md` (각 논문 HTML/PDF 원문 정독, 표·절 번호 포함).
- 서지 재확인: 아래 표의 새 ID 13개는 2026-12-10 arXiv API 로 제목을 직접 대조했다. 게재처는 arXiv comment 로 확인: DA-VGGT "Accepted to ECCV 2026", VGGT-Long "ICRA 2026", Good Token Hunting "NeurIPS 2026", G3AR "SIGGRAPH Asia 2026 Technical Communications", S-VGGT "Accepted by ICME 2026". KV-Tracker comment 에는 학회 표기 없음(CVPR 2026 은 프로젝트 페이지).
- 원문 직접 확인: VGGT-SLAM 2.0 "layer 22 … spotlight", "query and key tokens (averaged across all heads)" / Eco3R "rank correlation … 0.66–0.68 in blocks 13–15 (Fig. 4b)", Alignment Score AUROC 0.91 (500장 full VGGT의 장면 단위 실패 검출; frozen VGGT 31-key pin pass는 0.84, Eco3R offline은 0.78; §4.2, S8).
- 원칙: 사실만 적는다. 신규성·우열 판정은 하지 않는다. "찾지 못함"은 검색 범위를 함께 적는다.

## 0. 원고 기여의 세부 주장

| 번호 | 원고 §I 원문 요지 | 세부 주장 |
| --- | --- | --- |
| 1-a | 기여 1 | π³ L31 / VGGT L22 의 Key cosine $S^{(K)}$·attention $S^{(A)}$ 로 쌍 공가시성 예측 (AUC 0.961/0.978/0.902) |
| 1-b | 기여 1 | 같은 신호로 비-연결 방 분리 (0.999/1.000), 문 Bridge 검출 (6/8) |
| 1-c | 기여 1 | Oracle 마스킹·다중 프레임 KV 주입이 일관된 개선을 주지 못함 (네트워크 내부 개입의 음성 결과) |
| 2-a | 기여 2 | Wide-Margin Split-or-Keep 게이트: 열린 공간은 보존, 약한 경계만 분할 |
| 2-b | 기여 2 | 재귀 K-way 분할 |
| 2-c | 기여 2 | Kruskal 브리지 가중 MST + 2단계 trimmed Umeyama Sim(3) 정합 |
| 2-d | 기여 2 | 저해상도 1차 패스로 정확도·VRAM 동시 개선, VGGT·ScanNet 확장 |
| 3-a | 기여 3 | 포화 커버리지·연결 하한 기반 예산 KF 선택 (16/96) |
| 3-b | 기여 3 | 비-KF 를 KF KV 캐시로 추적해 96장 전체 ATE |
| 3-c | 기여 3 | 미관측 질의의 온라인 방 인식 (44/44), 외부 VPR 없음 |
| 3-d | 기여 3 | Out-of-Map 판정 (AUC 1.0, solo N=1 0.547) |
| 3-e | 기여 3 | TUM longoffice 앞면 KF → 옆/뒷면 포즈 튐 탐지 (AUC 0.99) |

## 1. 세부 주장별 최근접 선행연구

### 1-a. 내부 신호로 쌍 공가시성 예측

| 선행연구 | 그 논문이 하는 것 (원문 기준) | 원고와 같은 점 | 원고와 다른 점 | 원고 §II |
| --- | --- | --- | --- | --- |
| **Eco3R** 2611.18099 v3 | 동결 VGGT global block 별 "두 먼 프레임의 attention share 대 surface co-visibility" rank correlation. block 0–9 ≤0.16, block 13–15 0.66–0.68 (ScanNet 50 scene, 31 pinned frame, §3.2·Fig.4b). π³ 도 비슷한 추세 보고 | 동결 모델 global attention 과 GT 표면 공가시성의 층별 상관을 측정 | 신호=attention share (Key cosine 아님), 지표=rank correlation, 방 분리 없음. 대응은 분할이 아니라 band 76M fine-tune | **×** |
| **VGGT-SLAM 2.0** 2601.19887 v2 | VGGT **layer 22** attention 이 두 이미지 대응을 "spotlight" 로 보인다(Fig.4, 21·23층은 아님). Q·K head 평균 softmax 비율 상위 25% 평균 α_match, 임계 0.85 (Eq.5–6) | 같은 VGGT 층 번호 22, 학습 없음, 두 이미지 겹침 판정 | head 평균 (원고는 per-head), 2장 입력, 용도=SALAD 후보 검증. 원고 L22 와 같은 블록인지(0/1 기준, frame/global) 미확인 | ○ (서술 짧음) |
| **Co-VGGT** 2607.09503 | 동결 VGGT 층별 특징 + 학습 MoE head (~7.5M). 학습 없는 pooled hidden cosine = Gibson IoU* 0.50 | 동결 VGGT 내부 특징으로 공가시성 | 신호=hidden state (Key 아님). 지표=Graph IoU* 라서 원고 ROC AUC 와 같은 축이 아님 | ○ |
| **RetrieveVGGT** 2605.09644 v1 | StreamVGGT 첫 global 층 patch-mean Q·K 로 (head 집계 방식: 그룹 C 는 head 평균, 그룹 D 는 per-head 로 보고가 엇갈림 — 본문 수식 재대조 필요, 미확인) 과거 프레임 관련도. DINOv2 descriptor 보다 낫고(0.0312 vs 0.074–0.087), 모든 층 선택은 이득 없음 (Tab.3a) | patch-mean Key 기반 프레임 간 유사도, 학습 없음 | 층=첫 global 층 (원고는 깊은 층), Q·K dot (원고는 K·K cosine), 공가시성 GT 검증 없음 | × |
| OVGGT++ 2612.08657, FrameVGGT 2603.07690 | post-RoPE mean-key / segment mean-key cosine 으로 anchor·유지 프레임 선택 | mean-Key cosine 을 프레임 표현으로 | 목적=coverage·중복 제거, 공가시성 예측 검증 없음 | × |
| RobustVGGT 2512.04012 | 최종 층 attention mass·feature cosine 으로 무관 뷰 제거. π³ 는 layer 17, 거절 성공률 낮다고 보고 | 학습 없는 내부 신호로 "같이 넣으면 안 되는 뷰" 판정 | distractor 는 다른 장면 (같은 건물 다른 방 아님) | × |
| Does VGGT Know 2610.35806 | pooled block output cosine (VGGT 최고 83.7% @last, π³ ≤69%), probe 는 학습 | 층별 내부 신호로 실패 예측 | 과제=pose failure, 신호=block output | × |
| MASt3R-SfM 2409.19152 | 동결 encoder token + ASMK 로 co-visibility graph | 동결 내부 token 으로 공가시성 그래프 | encoder token, 방 분할 없음 | × |

### 1-b. 방 분리·Bridge 검출

- 검색 범위(그룹 A·B·C·D, 50여 편)에서 **동결 모델 내부 신호로 "같은 건물의 다른 방"을 분리하거나 문 Bridge 프레임을 고르는 논문은 찾지 못했다.**
- 관련 사실:
  - Eco3R §3.5: 동결 VGGT 실패가 "large rooms"에서 나고, 카메라 경로 범위로 성공/실패를 AUROC 0.86 으로 가른다.
  - MERG3R 본문: π³ 가 "incorrectly merges two distinct rooms" 라는 문장이 있다. §13 은 대규모 실내를 약점으로 적는다.
  - RobustVGGT·FreeView·Can These Views: 다른 장면 뷰를 섞은 설정.

### 1-c. 네트워크 내부 개입의 음성 결과

| 선행연구 | 보고 사실 | 원고와 다른 점 |
| --- | --- | --- |
| VGGT4D | 전 층 마스킹 ATE 0.0302 vs 없음 0.0131 (Tab.6), 1–5층만은 개선 | 마스킹 대상=dynamic token |
| Ground4D **2606.28828** (training-free 쪽) | L1–24 마스킹 ATE 0.040 vs L1–5 0.010 vs 없음 0.012 (Tab.IV) | 대상=dynamic token. 같은 이름 2605.04435 는 다른 논문(off-road, 학습) |
| Good Token Hunting 2605.23892 | L9–16 token downsampling ATE 0.1234 vs base 0.0698 (Tab.3) | token 축소 |
| Eco3R §3.3 | 근접 key 추가 시 RTE +14/70/230% | key 추가 |
| Block-Sparse 2509.07120, 2512.11508, LMSA, AVGGT | 중간 층 drop·head knockout·sparse 화 시 급락, 초기 층은 대체해도 유지 | 가속·해석 목적 |

- 검색 범위에서 **방(장소) 간 프레임 쌍 차단 마스킹이나 다중 프레임 bridge KV 주입을 실험한 논문은 찾지 못했다.**

### 2-a·2-b. Split-or-Keep 게이트, 재귀 K-way 분할

| 선행연구 | 분할 신호 | 분할 방식 | 원고와 다른 점 |
| --- | --- | --- | --- |
| SiLVR 2502.02657 v3 (T-RO) | COLMAP 공유 feature 수 | 공가시성 그래프 Normalised Cuts | feed-forward 모델 아님, LiDAR-visual radiance field |
| S-VGGT 2603.17625 (ICME 2026) | DINO cosine | balanced K-way + 공유 첫 프레임 | 외관 신호, 항상 분할 |
| DA-VGGT 2607.01885 (ECCV 2026) | 시각 비유사도·공간 분산 | 다양성 최대 KL-swap | 목적=chunk 내부 다양성 |
| G3AR 2609.16603 (SIGGRAPH Asia TC) | 외부 VPR + 기하 검증 | 크기 예산 이내 연결 성분은 유지, 초과 시 METIS | 항공 데이터, 크기 기반 유지 조건 |
| Graph3R 2610.16272 | π³ 특징 + **학습** covis head·LoRA | 임계 후 연결 성분 | 학습 있음, 서로 다른 장면 혼합 |
| MERG3R 2603.02351 (CVPR 2026) | DINO 유사도 | Hamiltonian 순서 후 window | 외관 신호 |
| VGGT-Motion 2602.05508 | flow 상태 | 시간 구간 | 게재처(ICML) 원문에서 미확인 |
| Zivkovic 외 (RAS 2007, ICRA 2006) | appearance graph | graph partitioning 으로 방 단위 지도 | 고전 계보. 본문 미확인 (closed access) |

- G3AR §3.2는 크기 예산 이내 연결 성분을 분할 없이 유지한다. 검색 범위(그룹 B 18편 본문 grep)에서 찾지 못한 것은 **내부 Key contrast와 attention ratio를 결합해 약한 경계만 분할하는 Split-or-Keep 조건**이며, 일반적인 KEEP 조건의 부재를 주장하지 않는다.

### 2-c. MST + Sim(3) 정합

| 선행연구 | 정합 방식 | 원고와 다른 점 |
| --- | --- | --- |
| **G3AR** | chunk graph maximum spanning tree + IRLS Sim(3), 전역 BA 없음. VGGT·π³·DA3, 학습 없음 | 그래프 가중치=외부 VPR·기하 검증, 항공 데이터 |
| Light3R-SfM 2501.14914 | SPT 대 MST 비교 (Tab.5) | token cosine 그래프 |
| MASt3R-SfM | star·MST·hierarchical kinematic tree 비교 | |
| MERG3R | 순차 IRLS Sim(3) + BA | |
| VGGT-Long 2507.16443 (ICRA 2026) | weighted Umeyama/IRLS + pose graph | 긴 시퀀스 chunk 정합 |
| HiP3R 2610.31635 | 계층적 chunk 정합 + 전역 pose graph | 실내 7-Scenes·Neural RGB-D 및 실외 평가. 방 경계 분할과 구분 |
| SwiftVGGT 2511.18290 | 신뢰도 기반 점 샘플링 + Umeyama 1회 | |
| CoMo3R-SLAM 2605.30488 | Umeyama. 제목에 "Outdoor Multi-Agent" | 실외 |
| VGGT-SLAM 1.0/2.0 | SL(4) | |

### 2-d. 저해상도 1차 패스

- 검색 범위에서 같은 구성(저해상도 프로브로 분할 → 고해상도 서브맵 복원)을 직접 다룬 논문은 그룹 보고에 없다. 별도 검색은 하지 않았다 → **미조사**.

### 3-a. 예산 KF 선택

| 선행연구 | 선택 신호·목적함수 | 보고 사실 | 원고와 다른 점 |
| --- | --- | --- | --- |
| **Good Token Hunting** (NeurIPS 2026) | 외부 VPR(MegaLoc) 유사도, K-center 다양성 | 고공가시성 선택 ATE 0.3813 vs 다양성 0.0676 (Tab.1) | 원고의 "유사도 최대화 171.52 cm 붕괴"와 같은 현상. 신호가 외부 모델 |
| **RetrieveVGGT** | 내부 Q·K, 예산 N | top-K 가 한 곳에 몰려 Acc 0.281 m → Segment Sampling 0.036 m | 내부 신호·예산. 목적=streaming context |
| SceneBound 2611.00756 | 자세 거리 covering | KV cache 프레임 수 제한 | 자세 기반 |
| AIM-SLAM 2603.05097 | voxel overlap + information gain | ≤5 프레임 subset | |
| BlazeVGGT 2610.29454 | camera token 커널 + DPP | 가속 목적 | |
| Eco3R | 균등 31 pinned 가 내용 기반(MegaLoc FPS)보다 나음 (π³ ATE +9.3%) | | |
| Submodular KF 2410.05576 | submodular coverage | LiDAR | |

### 3-b. KF KV 캐시로 비-KF 추적

- **Eco3R 2611.18099v3:** [§3.4 및 부록 S9](https://arxiv.org/html/2611.18099v3#Sx9)는 31 pinned frame의 global-block 입력 hidden token을 Scene Cache에 저장하고 attach 단계에서 K/V를 생성한다. 미관측 테스트 이미지를 개별 입력하여 알려진 장면 내 재지역화를 평가한다. training-free 구성과 Alignment Refocusing을 학습한 구성을 구분해야 한다. 캐시 문맥에 질의해 포즈를 얻는다는 점은 원고 기여 3-b와 겹친다. 원고의 공가시성 예산 KF 선택·방 식별·Out-of-Map 분류와는 선택 방식 및 평가 과제가 다르다.

- **KV-Tracker 2512.22581** (CVPR 2026 은 프로젝트 페이지 표기): π³ keyframe KV cache 로 학습 없이 실시간 추적(27 FPS). KF 는 고정 간격/각도 임계, 저신뢰 KF 거부. 원고와 추적 메커니즘이 같다. 원고는 KF 를 공가시성 예산 선택으로 고른다. KV-Tracker TUM 평가에 longoffice 는 없다.

### 3-c·3-d·3-e. 방 인식·Out-of-Map·포즈 튐 (외부 VPR 없음)

| 선행연구 | 하는 것 | 원고와 다른 점 |
| --- | --- | --- |
| **Eco3R** | Alignment Score (block 13 divergence p90) 로 500장 full VGGT의 실패 장면 검출 AUROC 0.91 (confidence 0.61); frozen VGGT 31-key pin pass 0.84, Eco3R offline 0.78 (§4.2, S8) | 장면 단위 실패 검출, KV 질의 아님 |
| SwiftVGGT | VGGT 내부 DINO patch token 정규화로 외부 VPR 대신 루프 검출, 학습 없음 | encoder token, 과제=루프 검출 |
| AIM-SLAM | 첫 층 token cosine 으로 루프 후보 | 인식 정확도 보고 없음 |
| VGGT-SLAM 2.0 | 후보는 SALAD, 검증은 layer 22 attention | 외부 VPR 사용 |
| Does VGGT Know | 실패 예측 probe (학습), training-free cosine 변형 | |
| UniPR-3D 2512.21078 | VGGT 백본 VPR | aggregator 학습, 실외 |
| RobustVGGT·FreeView·GeoCond·Doppelgangers++ | 무관 뷰 거부·실패 판정 | 오프라인 집합 또는 학습 head |

- 검색 범위에서 **KV 캐시에 질의해 지도 밖(unmapped) 영역이나 포즈 튐을 판정하는 논문은 찾지 못했다.** 검색어는 `group_C_kf_recognition.md` §3 에 있다.

## 2. 원고 §I·§II 문장과 대조해 고쳐야 할 사실

| 원고 위치 | 현재 | 확인된 사실 |
| --- | --- | --- |
| §II-A | Co-VGGT 대비 정량 우위 서술 | IoU*는 best-threshold Graph IoU, AUC는 IoU-threshold 곡선 면적이다. 둘 모두 원고 ROC-AUC와 구분한다. 표 VI는 Co-VGGT식 pooled hidden cosine을 우리 파이프라인에 넣은 비교임을 명시해야 함 |
| §II-A | VGGT-SLAM 2.0 한 줄 | layer 22·head 평균·2장 입력·임계 0.85. 원고 VGGT L22 와 같은 층 번호 → 층 index 기준(0/1, frame/global 포함 여부) 대조 필요 |
| §II 전체 | Eco3R 없음 | 1-a·1-c·3-e 모두에 닿는 사실이 있음 (층별 attention–공가시성 상관, key 추가 손해, 실패 검출 AUROC) |
| §II 전체 | RetrieveVGGT·OVGGT++·FrameVGGT 없음 | patch-mean Key 를 프레임 표현으로 쓰는 계열 |
| §II 전체 | KV-Tracker ID 없음 | 2512.22581 |
| §II-C | CoMo3R-SLAM 을 공가시성 그래프 예로 | 제목 "… for Outdoor Multi-Agent Systems", 2605.30488 |
| §II-B | VGGT-Prime 2609.16526 | 2609.23733 v2 (AAAI 2027), distillation 학습 모델 |
| §II-B | IncVGGT (ICLR 2026) | OpenReview CezA1eLa1Y 로 게재 확인, arXiv 없음, 방법 미확인 |
| §II-B | StreamVGGT | 2507.11539 v2 (distillation). 2507.11116 은 무관 논문 |
| §II-B | XStreamVGGT | 같은 제목 별개 제출 2601.01204, 2602.21780 |
| R5 인용 시 | Ground4D | 2606.28828 (training-free) 과 2605.04435 (다른 논문) 구분 |
| §II-B | VGGT-Motion (ICML 2026) | arXiv 2602.05508, comment·본문에 ICML 없음 → 게재처 미확인 |
| §II-C | SiLVR "다중 로봇 매핑" | LiDAR-visual radiance field, 분할은 COLMAP 공유 feature + Normalised Cuts |

## 3. 미확인

- 원고 π³ L31 / VGGT L22 와 각 논문 층 번호(Eco3R block 13–15, VGGT-SLAM 2.0 layer 22, RobustVGGT π³ layer 17, AVGGT 10–16)의 대응. π³ global block 은 18개(SAF3R 기술).
- IncVGGT 방법·수치 (OpenReview PDF 차단).
- Zivkovic 고전 2편 본문.
- 2-d 저해상도 1차 패스 관련 문헌 (미조사).
- **미조사:** 같은 Multiagent Replica Apt-1 을 쓴 Multi-Agent Dense SLAM 2511.19031, CGS-SLAM 2608.26868 — 이번 네 그룹에 배정되지 않음. 데이터셋 절 인용용으로 따로 확인 필요.
- RetrieveVGGT 의 head 집계 방식 (그룹 보고 상충).
- 아직 읽지 않은 후보: Reloc-VGGT 2512.21883, VGGT-Bridge 2610.06594, Keyframe-Based FF VO 2601.16020, GHOST, STAC++.
- 일부 표 셀 수치(MERG3R, DA-VGGT, G3AR ATE, Co-VisiON)는 PDF 재대조 필요 (그룹 B 보고).
- 이번 작업 중 arXiv export API 가 HTTP 429 로 막혀 일부 서지는 abs 페이지 meta 로 확인했다. 위 13개 신규 ID 는 이후 API 로 재확인 완료.
