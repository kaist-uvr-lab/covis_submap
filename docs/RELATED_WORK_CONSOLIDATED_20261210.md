# Paper 2 관련연구 통합 정리 — 원고 v2 대조 (2026-12-10)

- 대조 대상: `E:\Claude\Projects\Paper2_CovisSubmap\MANUSCRIPT_RAL_DRAFT_KO.md` §II, `RELATED_WORK_RESURVEY_20261210.md`
- 기존 정리: `covisibility_vggt_survey_20261205.md`(21+9편), `training_free_vggt_family_20261205.md`(34편), 기획서 `TVCG_RA_L_SUBMAP_RESEARCH_PLAN.md` §3.1·§7.3–7.6
- 서지 확인: 2026-12-10 arXiv API 로 번호·제목·comments 직접 조회. "미확인" 은 그대로 표기.
- 원칙: 사실만 적는다. 신규성 판정은 하지 않는다.
- 원고 반영 열: ○ = 원고 §II 에 있음, × = 없음

## 0. 원고 v2 의 실제 주장 (관련연구를 나누는 기준)

| 축 | 원고 주장 | 원고 위치 |
| --- | --- | --- |
| R1 | 동결 기하 모델은 저공가시성 다중 방 공동 복원에서 무너진다 (동기) | §I |
| R2 | 깊은 global 층의 Key 코사인 $S^{(K)}$·attention 질량 $S^{(A)}$ 가 공가시성·방 분리를 낸다 | §III-B, §IV-A |
| R3 | Split-or-Keep 게이트 + 재귀 K-way 스펙트럴 분할 | §IV-B |
| R4 | top-k Bridge 선택 + Kruskal MST + trimmed Umeyama Sim(3) 정합 | §IV-C |
| R5 | 층별 어텐션 마스킹·다중 프레임 KV 주입이 Oracle 에서도 실패 | §III-C |
| R6 | 연결 하한·포화 커버리지 기반 예산 KF 선택 + 비-KF KV 추적 | §IV-D |
| R7 | KV 캐시로 방 인식·Out-of-Map·포즈 튐 탐지 (외부 VPR 없음) | §IV-D, §V-E |
| D | 데이터셋·기준선 (Multiagent Replica, TUM, ScanNet, XFeat, SALAD) | §V-A |

## 1. 축별 관련연구

### R1. 저공가시성에서의 실패 (동기)

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| Does VGGT Know What It Does Not Know? | arXiv 2610.35806 (게재처 미확인) | GT co-vis<0.02 구간에서 e_R>15° 6.6%, 나머지 ≤0.3% (Table 5). 동결 백본 linear probe ROC-AUC 93.5 vs 자체 confidence 79.7 (Table 2–3) | × |
| GeoCond | arXiv 2609.18465, WACV 2027 | 7-Scenes office overlap<0.01 에서 catastrophic 54% (Table 2). VGGT·π³ 등 6개 모델 | × |
| Emergent Extreme-View Geometry | arXiv 2511.22686 | 무중첩 쌍 VGGT MRE 92.92° (Table 1), overlap 단계별 비교 | × |
| Can These Views Be One Scene? | arXiv 2605.18754 | 다른 장면 쌍을 overlap 있다고 판정하는 비율 VGGT FNR 30.8–41.3% (Table 6) | × |
| MV-DUSt3R+ | arXiv 2412.06974, CVPR 2025 (2차 출처) | single-room vs multi-room(HM3D) 12뷰 DAc 비교 | × |
| Co-VisiON | arXiv 2506.16805, ICCVW 2025 (2차 출처) | Gibson·HM3D 다층·여러 방 sparse view 공가시성 그래프, 그래프별 DUSt3R APE | ○ (§II-C, 서술 부정확 — §3 참조) |

### R2. 동결 모델 내부 표현으로 공가시성·대응 읽기

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| Co-VGGT ("What VGGT Knows About Overlap") | arXiv 2607.09503, ECCV 2026 (저자 공지) | 동결 VGGT 층별 특징 + 학습 head(~7.5M). 학습 없는 층 cosine 0.50 / 학습 head 0.85 | ○ |
| VGGT-SLAM 2.0 | arXiv 2601.19887, RSS 2026 | 22층 attention 대응으로 SALAD 루프 후보 검증 | ○ |
| RobustVGGT | CVPR 2026 | 마지막 층 attention·feature 로 기준 이미지 대비 무관 뷰 제거, 학습 없음. 섞은 뷰는 다른 장면 | × |
| RetrieveVGGT | arXiv (번역 있음) | 첫 global 층 query-key 유사도로 과거 프레임 검색 | × |
| BlazeVGGT | arXiv 2610.29454 | camera token 유사도 커널 + DPP 로 K/V 뷰 선택, 학습 없음 | × |
| Good Token Hunting | arXiv 2605.23892, NeurIPS 2026 | K/V 프레임 선택: high co-vis ATE 0.381 / low co-vis 0.184 / 다양성 0.068 (Table 1), 학습 없음 | × |
| LMSA | arXiv 2611.23554 | 패치 redundancy ρ(공가시성 지표), 저중첩에서 초기 층 frame-local 화 −33.1 | × |
| Faster VGGT (Block-Sparse) | arXiv 2509.07120, CVPR 2026 | global attention 질량이 cross-view 대응 패치에 집중 | ○ (가속 목적으로만 언급) |
| AVGGT | arXiv 2512.02541, CVPR 2026 | 초기 global 층은 대응을 만들지 않고 중간 층이 cross-view 정렬 | × |
| On Geometric Understanding and Learned Priors | arXiv 2512.11508 (게재처 미확인) | 중간 층 attention head 와 대응의 인과 연결(knockout) | × |
| FreeView | arXiv 2610.33656 | DINOv2+VGGT 특징으로 다른 장면 distractor 거부, 학습 없음 | × |

### R3. 공가시성 그래프 분할·서브맵 구성

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| **Graph3R** | arXiv 2610.16272 v2 (출판처 미확인) | π³ 특징 + 학습 검증 head·LoRA 로 공가시성 그래프, 연결 성분별 디코딩. §3.2: 직접 공가시성이 낮아도 경로가 이어지면 같은 성분. 데이터는 서로 다른 장면 혼합 | **×** (기획서 §3.1 에서 "가장 직접적인 비교대상") |
| SiLVR | arXiv 2502.02657 v3, T-RO 채택 | LiDAR SLAM + COLMAP 공유 3D 점으로 공가시성 그래프 spectral clustering, 지역별 NeRF. 공가시성 분할 대 거리 분할은 정성 비교 | ○ (서술 부정확 — §3) |
| S-VGGT | ICME 2026 | DINO 특징 유사도 그룹 + 모든 그룹 첫 프레임 공유. Apart-1 2.05 m(우리 실측) | ○ |
| MERG3R | arXiv 2603.02351, CVPR 2026 | 유사도 군집/시간 순/interleave 분할 비교(Table 7: 0.319/0.106/0.077), §13 에 DINO 유사도 한계 명시. Apart-1 2.60 m(우리 실측) | ○ |
| DA-VGGT | arXiv 2607.01885, ECCV 2026 | 시각 비유사도·공간 분산으로 chunk 구성. 시간 순·유사도 군집 분할 붕괴(NRGBD AUC@3 0.35 vs 0.78). Replica 없음 | **×** |
| VGGT-Motion | ICML 2026 | parallax·시간·회전 기준 서브맵 분할 비교(Table 5) | × |
| Elastic LiDAR (RAS 2022) | RAS 155:104185 | 기하 겹침 ≤0.6 이면 새 서브맵, >0.7 이면 융합 | × |
| VGGT-SLAM++ | arXiv 2604.06830, CVPR 2026 Workshop (VOCVALC) | 서브맵 DEM 패치의 DINOv2 임베딩으로 공가시성 그래프, VPR 로 이웃 검색 | ○ |
| Doppelgangers++ | arXiv 2412.05826, CVPR 2025 (2차 출처) | 같은 표면 vs 닮은 다른 표면 분류(학습) — 비슷한 방의 오연결 문제 | × |

### R4. 서브맵·chunk 정합 (MST·Sim(3))

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| **G3AR** | arXiv 2609.16603 v2, SIGGRAPH Asia 2026 | 기하 검증한 proximity graph → chunk → **MST Sim(3)**. VGGT·Pi3·DA3, 학습 없음. MERG3R+Pi3 와 같은 표에서 비교 (Table 1). 항공 데이터 | **×** |
| MASt3R-SfM | arXiv 2409.19152, 3DV 2025 (2차 출처) | encoder token retrieval 로 sparse scene graph | × |
| Light3R-SfM | arXiv 2501.14914, CVPR 2025 (2차 출처) | token cosine 으로 shortest path tree / MST 비교 (Table 5) | × |
| HiP3R | arXiv 2610.31635 (Technical Report) | 계층 pose graph 로 chunk 결과 연결 | × |
| **SwiftVGGT** | arXiv 2511.18290 v1 (2025-11, 게재처 미확인) | **학습 없음.** §3.3 "Loop Detection from VGGT Encoder Features": 외부 VPR 대신 **VGGT 내부 DINO patch token** 을 학습 없는 정규화(hubness·저주파 편향 제거)로 변환해 루프 검출. 부록 A 에서 frame/global attention 이 시점 간 특징을 안정시킨다고 설명하고, "VPR 지도 없이 VGGT 3D transformer 에 장소 신호가 이미 있다"를 기여로 적음. 이웃 chunk 는 신뢰도 기반 점 샘플링 + SVD 한 번의 Sim(3). KITTI 등 실외 | **×** (신규 확인) |
| VGGT-Long | arXiv 2507.16443, ICRA (comments) | chunk·루프·정렬로 km 규모 | × |
| Scale Anchoring for VGGT-SLAM | arXiv 2611.06308 (ICRA 2027 투고) | SALAD 로 서브맵 쌍 선택 → 공동 VGGT 추론으로 scale anchor | × (신규 확인) |
| Submap Joining (RAS 2019) | 기획서 §7.6.2 | 공유 자세 1개 + 공통 평면·점으로 SE(3) 결합 | × |
| VGGT-SLAM 1.0 | arXiv 2505.12549, NeurIPS 2025 | 서브맵 SL(4) 정렬, 평면만 있으면 퇴화 명시 | ○ |

### R5. 내부 개입(마스킹·skip·KV 조작)의 실패 보고

| 문헌 | 사실 | 원고 |
| --- | --- | --- |
| VGGT4D | 전 층 마스킹 시 DyCheck ATE 0.0131→0.0302, 1–5층만 0.0106 | × |
| Ground4D | 24층 전부 마스킹 시 ATE 0.040 (1–5층 0.010) | × |
| SAF3R | 14층 correspondence head skip 시 AUC@30 84.64→2.56 | ○ (가속 목적으로만) |
| Faster VGGT | 중간 층 2/4개 skip 시 AUC 0.253/0.014 | ○ (가속 목적으로만) |
| LMSA | matching 층 hub 근사 −27.8 | × |
| Evict3R·OVGGT·InfiniteVGGT·RetrieveVGGT | 예산 축소 시 +123% / +127% / +142% / +56% | × |

### R6. 키프레임 선택

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| Submodular Optimization for Keyframe Selection & Usage in SLAM | arXiv 2410.05576, ICRA (comments) | submodular KF 선택 | ○ |
| AIM-SLAM | arXiv 2603.05097 | voxel-overlap 점수로 VGGT KF 집합 선택, TUM desk2 0.028 m | × |
| Good Token Hunting / DA-VGGT / BlazeVGGT | 위 표 | 다양성·DPP 기반 프레임 선택, 공가시성 높은 것만 고르면 가장 나쁨(GoToHunt) | × |
| KV-Tracker | CVPR 2026 | π³ KV 캐시 KF 관리 + 추적 | ○ |

### R7. 맵 인식·Out-of-Map·추적 실패 탐지

| 문헌 | 서지 (확인) | 사실 | 원고 |
| --- | --- | --- | --- |
| SALAD | CVPR 2024 | 장소 검색만, 포즈 출력 없음 (기준선) | 기준선으로만 |
| UniPR-3D | arXiv 2512.21078, ECCV 2026 | VGGT 백본 다중 뷰 VPR, aggregator 학습·fine-tune | × (신규 확인) |
| SwiftVGGT | 위 R4 | 외부 VPR 없이 VGGT 내부 DINO patch token 으로 루프 검출(학습 없음). 원고 확장 ② 의 "외부 VPR 없는 맵 인식"과 같은 방향. 차이는 사용 위치(encoder token vs 깊은 global 층 Key)와 과제(루프 검출 vs 방 인식·OOM·포즈 튐) | × |
| Does VGGT Know What It Does Not Know? | 위 R1 | 실패 예측: probe AUC 93.5 vs confidence 79.7 — 포즈 튐 탐지와 같은 문제 | × |
| hloc | CVPR 2019 | 검색 → PnP, covisibility clustering | × |

### D. 데이터셋·기준선 인용

| 항목 | 사실 | 원고 |
| --- | --- | --- |
| Multi-Agent Dense SLAM (arXiv 2511.19031) | **Multiagent Replica Off-0·Apt-0·Apt-1 + Aria(ADT)** 사용, ATE 2.6–5.5 cm | × |
| CGS-SLAM (arXiv 2608.26868) | Multiagent Replica Apt-0/1/2 사용 | × |
| MAC-Ego3D (CVPR 2025) | Multiagent Replica 사용 (장면 확인 필요) | × |
| Multiagent Replica 원 출처 | 데이터셋 원 논문 서지 미확인 | 확인 필요 |
| XFeat, DINOv2, TUM RGB-D, ScanNet | 기준선·데이터 원 논문 | 확인 필요 |

## 2. 원고 §II 에 빠진 것 — 우선순위

1. **Graph3R** — 같은 π³, 공가시성 그래프로 나눠 복원. 기획서 §3.1 에서 가장 직접적인 비교대상으로 정했는데 원고에서 빠졌다. 연결 성분 분리와 약한 경계 분할의 차이를 사실로 적어야 한다.
2. **G3AR** — proximity graph → chunk → MST Sim(3), 학습 없음, VGGT·Pi3. §IV-C 의 Kruskal MST Sim(3) 정합과 같은 구성 요소. MERG3R 와 같은 표에서 비교했다.
3. **SwiftVGGT** — 학습 없이 VGGT 내부 DINO patch token 으로 외부 VPR 을 대체한 루프 검출 + chunk Sim(3) SVD 정합. 원고 확장 ② 의 "외부 VPR 없이" 표현과 R4 정합에 모두 닿는다.
4. **Does VGGT Know / GeoCond / Emergent Extreme-View** — R1 동기를 문헌으로 받친다. Does VGGT Know 는 R7 실패 예측과도 같은 문제.
5. **DA-VGGT · Good Token Hunting** — "비슷한 뷰끼리 묶으면 붕괴" 사실. R3·R6 에 필요.
6. **R5 근거 문헌 (VGGT4D·Ground4D·LMSA)** — 원고 §III-C 의 개입 실패를 문헌의 층별 붕괴 보고와 연결.
7. **RobustVGGT·RetrieveVGGT·BlazeVGGT·AVGGT** — 학습 없는 내부 신호 읽기 계열 (R2).
8. **Multi-Agent Dense SLAM·CGS-SLAM** — 같은 Multiagent Replica Apt-1 을 쓴 논문이라 데이터셋 절에서 인용해야 한다.
9. **AIM-SLAM** — VGGT 용 overlap 기반 KF 선택 (R6).
10. **MASt3R-SfM·Light3R-SfM** — scene graph / MST 비교 (R4).
11. 고전 공가시성·위상 지도 분할(스펙트럴 클러스터링 기반 topological mapping, room segmentation) — 서지 미확인, 찾아서 확인 필요.

## 3. 원고·재서베이의 서지·서술 오류

| 위치 | 현재 | 확인 결과 |
| --- | --- | --- |
| 재서베이 §1, 원고 §II-B | VGGT-Prime arXiv:2609.16526 | **2609.16526 은 원자간 퍼텐셜 논문.** VGGT-Prime 은 arXiv 2609.23733, AAAI 2027 |
| 재서베이 §1 | EcoVGGT (Late 2026) 별도 항목 | arXiv 2611.18099 v2 에서 **Eco3R 로 이름이 바뀐 같은 논문**. 기존 서베이의 Eco3R 와 중복 |
| 재서베이 §1, 원고 §II-B | LoopVGGT (Dec 2026), 번호 없음 | arXiv 2611.38227. VGGT·Pi3·DA3·MapAnything·VGGT-Ω 에 학습 없는 looped inference |
| 재서베이 §1 | ReDT (2026), 번호 없음 | arXiv 2610.25517, Technical report |
| 원고 §II-B | VGGT-Ω arXiv 만 표기 | arXiv 2605.15195, CVPR 2026 Oral |
| 원고 §II-B | VGGT-SLAM++ arXiv 만 표기 | CVPR 2026 Workshop (VOCVALC) |
| 원고 §II-B | IncVGGT (ICLR 2026) | arXiv 제목 검색 결과 없음 — 서지 확인 필요 |
| 원고 §II-C | "다중 로봇 매핑의 SiLVR" | SiLVR 는 LiDAR-visual radiance field 재구성(T-RO). 다중 로봇 매핑 논문 아님 |
| 원고 §II-C | "SiLVR, Co-VisiON, CoMo3R-SLAM 은 외부 매칭기나 별도 네트워크(CoViS-Net)로 공가시성 그래프" | SiLVR = COLMAP 공유 3D 점, Co-VisiON = 자체 Covis 네트워크, CoMo3R = ASMK 검색 + dense 검증. CoViS-Net 은 별도 논문(CoRL 2024) |
| 재서베이 §3 | "신규성 판정: 충분함" | 관련연구는 사실만 적는 원칙과 맞지 않음. 판정 문장은 빼는 게 맞음 |

## 4. 미확인으로 남은 것

- SwiftVGGT 게재처, 그리고 부록의 frame/global attention 특징 비교 수치(본문 HTML 일부만 확인).
- IncVGGT 서지.
- Graph3R 코드·가중치 공개 여부(12-04 에는 미공개).
- Multiagent Replica 데이터셋 원 논문, MAC-Ego3D 사용 장면.
- 고전 위상 지도 스펙트럴 분할·room segmentation 문헌 서지.
- "2차 출처" 표기 게재처(MV-DUSt3R+, Co-VisiON, MASt3R-SfM, Light3R-SfM, Doppelgangers++)는 학회 페이지로 확인하지 않음.
