# F-20 / T-20B 실제 KF 매핑 파일럿

TUM fr2/desk: 입력 96장, 별도 held-out 12뷰, 336×252. fr1/room은 KF 선택 진단만 수행했다. 물리 GPU 0 A40, seed 0, bf16. 전체 96개 포즈에 단일 전역 Sim(3)을 적용한 ATE RMSE이다. GT는 로컬 평가에만 사용했다.

**결과: 연구 목표 미달.** 고정 L31 정책은 초기 4장 이후 ADD를 한 번도 만들지 못했다. KF 4/96(4.17%)에서 매핑 forward는 빨라졌지만 두 백본 모두 ATE·PSNR 유지 기준에 실패했다. 최적 KF 수, 품질 유지 임계값, 공간 분할 성능을 입증한 결과가 아니다.

| 백본 / KF 방식 | KF 수 | ATE↓ (cm) | PSNR↑ (dB) | SSIM↑ | LPIPS↓ | 매핑 forward (s) | 렌더 커버리지 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pi3_full96 | 96 | 1.850 | 10.410 | 0.0788 | 0.8313 | 2.784914 | 98.43% |
| pi3_adaptive | 4 | 9.594 | 8.608 | 0.1292 | 0.6926 | 0.108455 | 62.99% |
| pi3_uniform | 4 | 9.594 | 8.608 | 0.1292 | 0.6926 | 0.108549 | 62.99% |
| vggt_full96 | 96 | 6.848 | 9.036 | 0.0750 | 0.7665 | 3.825907 | 97.76% |
| vggt_adaptive | 4 | 89.292 | 7.632 | 0.0871 | 0.7164 | 0.220616 | 56.26% |
| vggt_uniform | 4 | 89.292 | 7.632 | 0.0871 | 0.7164 | 0.221046 | 56.26% |

Adaptive와 uniform은 각각 실제로 실행했으나 K=4에서 동일한 bootstrap 프레임 집합이다. 따라서 동일 품질 수치는 독립적인 선택 방법의 우열을 뜻하지 않는다. 매핑은 동일 KF warmup 1회 후 CUDA 동기화 forward 3회의 중앙값이며 후처리·선택·추적 시간은 제외했다. Pi3 약 25.68배, VGGT 약 17.34배의 매핑 forward 단축이다.

## 선택 정책과 실패 진단

Pi3 L31 post-RoPE patch key, 서로 다른 map KF top-3 support를 사용했다. F18 분리 보정 자료에서 low=0.68357988, high=0.82747370을 고정했다. 신규 후보 비율≥0.10, 지원 비율≥0.15, 불확실 비율≤0.50, 최소 간격 2의 정책 기본값은 UNVALIDATED_DEFAULT이다. VGGT는 이 L31 선택 집합의 매핑 백본 비교이며 L22 선택기의 실제 검증이 아니다. 낮은 점수는 새 공간의 확정 판정이 아니다.

- desk: {'BOOTSTRAP': 4, 'SKIP_GAP': 1, 'SKIP_REDUNDANT': 12, 'SKIP_UNCERTAIN': 40, 'SKIP_DISCONNECTED': 39}; graph_connected=True, nondegenerate=False.
- room: {'BOOTSTRAP': 4, 'SKIP_GAP': 1, 'SKIP_UNCERTAIN': 20, 'SKIP_REDUNDANT': 3, 'SKIP_DISCONNECTED': 68}; graph_connected=True, nondegenerate=False.

두 씬 모두 bootstrap 연결 그래프는 유지됐으나 K=4에 머물러 실험의 4<K<96 조건을 만족하지 않았다. 특히 불확실·연결 부족 거절이 누적됐다. 앞으로 별도 보정 씬에서 임계값의 전이 가능성과 연결이 약해진 경우의 보류/새 서브맵 정책을 검토해야 한다. 본 평가 씬 결과로 임계값을 튜닝해 같은 결과를 검증 성공으로 바꾸지 않는다.

## 시간 범위

desk 선택 wall time 22.598s (원시 키 저장/전송 포함), 선택 forward/capture 5.432s, CPU support 계산 2.564s. 비-KF 92장 추적 forward 합은 Pi3 adaptive 5.140s, VGGT adaptive 22.074s. 매핑 forward 가속을 전체 SLAM 처리 가속으로 해석하지 않는다. results.json의 logical_sum_seconds는 부분 비용 합으로 end-to-end 시간이 아니다.

## 영상 평가 범위와 한계

색상 점군, 3×3 splat/nearest-z 렌더러이며 GS 최적화가 아니다. 미관측 영역은 검정으로 포함한다. PSNR은 12뷰 pooled RGB MSE, SSIM/LPIPS는 뷰 평균이다. 동일 Sim(3)으로 점군을 정렬한 후 held-out GT camera에서 평가했다. coverage가 Pi3 98.43→62.99%, VGGT 97.76→56.26%로 감소했다. SSIM/LPIPS가 개선돼도 ATE·PSNR 악화와 함께 해석해야 하며 영상 지표 하나로 맵 품질 유지나 SOTA를 주장하지 않는다. 전체 TUM 시퀀스 벤치마크가 아닌 96장 파일럿이다. 느린 PyTorch RoPE fallback을 포함한 해당 구현/해상도의 시간이다.

품질 허용 기준: 각 백본 full96 대비 ATE 증가≤max(1cm, 기준의 10%), PSNR 감소≤0.5dB, SSIM 감소≤0.01, LPIPS 증가≤0.02. 두 adaptive 조건은 ATE·PSNR FAIL, SSIM·LPIPS PASS이다. 연구 성공=False이며, 무결성 검증 완료 여부와 구분한다.

## 실행 및 검증 근거

- 선택 실행: `attempt_1796987344945305289`; 컨테이너 exit 0, 여섯 셀 완료.
- 실행 manifest SHA256: `ef6dd3d144f2550e461716b6914eb006dd5dbd02528a86436e4c65de74ed9c2b`.
- run.json SHA256: `7cd5eaa413e71a5f7d705cb2a231e2fcf08865ef7cbfc42ca6987f5ad2d9f38d`.
- 정본: `D:/AI_Workspace/paper2_f20_results/real_20261211/` (results.json, gpu/, selected_attempt.json, snapshots/).
- 원격: `/home/jeonjw/paper2_f20_real_20261211/outputs/attempt_1796987344945305289/`.
- 사전 테스트: 117 passed, frozen 29 포함. 원시 자료 재계산 및 Hybrid 통합 리뷰 상태는 원장과 해당 영수증을 기준으로 한다.
- 앞선 세 실패 실행은 보존했다: native K bf16 cast 불일치, VGGT merging=0 활성화, bf16 pose 변환의 SE3 오차. 각각 정확한 dtype, merging=None, float32 pose 후처리로 수정했으며 동결 기준은 완화하지 않았다.
- 코드/입력/가중치 해시, query·bank 키와 replay, hook/cache 일치, GPU UUID·PID 모니터, 포즈/렌더/지표를 검증한다. 이는 기록의 일관성과 재계산 검증이며 물리적 진위에 대한 독립 보증이 아니다.
- GPU 1/2 및 live KV 코드는 변경하지 않았다. 종료 점검 메모리: GPU0 62MiB, GPU1 24488MiB, GPU2 38163MiB.

검증기 보완: 이전 실행의 Codex 리뷰가 선택 ID/인덱스 연결, 비유한 증거, 마스크/커버리지 검증 누락을 지적했다. 승인된 계획 P-F20B-INTEGRITY-20261211 (PR-P-F20B-INTEGRITY-20261211-0ca12c)에 따라 성공 fixture 필수 증거를 보충하고, 기존 29개 동결 판정을 유지하며 변조 거부 테스트를 추가했다. 새로운 코드 스냅샷으로 모든 GPU 셀을 재실행했다. 이전 완료 실행은 completed_attempts/에 보존했으며 결과를 섞지 않았다.

후속 리뷰 지적도 보완했다: 각 forward 및 재순서화 쿼리의 유한성, 재순서화 후 캐시 일치, 전체 호출 순서/ID/버전, 비용·선택 진단·평가 환경/가중치 해시를 검증한다. 최종 CLI는 핵심 산출물 검증 후 보고서 필수 필드를 별도로 재계산한다. 수정 범위는 docs/adaptive_kf/REVIEW_REPAIRS.md 참조.
