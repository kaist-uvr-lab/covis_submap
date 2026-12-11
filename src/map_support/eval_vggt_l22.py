"""Frozen-calibration evaluator for VGGT L22 and L31+L22 dual-backbone comparison.

Never modifies original Pi3 L31 calibration.json or any original L31 numerical/runtime artifacts.
"""
from __future__ import annotations

from pathlib import Path
import sys
import json
import hashlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import fit_thresholds, classify
from evaluate import metrics
from extension import coarse_summary, FROZEN_HASH as L31_FROZEN_HASH
from fusion import fuse_support_scores
from provenance import write_json_hashed

ROOT = Path('D:/AI_Workspace/paper2_f18_results')


def format_metric(value):
    return f'{value:.4f}' if value is not None and np.isfinite(value) else 'N/A'


def _load_all_manifest_scenes(root: Path):
    m = json.loads((root / 'manifest.json').read_text())['scenes']
    seen = {r['scene'] for r in m}
    add_path = root / 'additional_manifest.json'
    if add_path.exists():
        for r in json.loads(add_path.read_text())['scenes']:
            if r['scene'] not in seen:
                m.append(r)
                seen.add(r['scene'])
    return m


def _evaluate_method(score: np.ndarray, labels: np.ndarray, pred: np.ndarray, row: dict, method_key: str):
    report = metrics(score.ravel(), labels.ravel(), pred.ravel())
    per = [metrics(score[i], labels[i], pred[i]) for i in range(score.shape[0])]
    mixed = [x['auc'] for x in per if x['auc'] is not None]
    sub = [per[i]['auc'] for i in range(score.shape[0]) if per[i]['auc'] is not None and (labels[i] == 1).sum() >= 20 and (labels[i] == 0).sum() >= 20]
    report.update(
        mixed_frame_macro_auc=float(np.mean(mixed)) if mixed else None,
        mixed_frame_count=len(mixed),
        mixed_frame_min20_macro_auc=float(np.mean(sub)) if sub else None,
        mixed_frame_min20_count=len(sub),
        coarse_frame=coarse_summary(score, labels),
    )
    frame_rows = [
        dict(
            scene=row['scene'],
            role=row['role'],
            query_index=i,
            canonical_frame=row['canonical_ids'][10 + i],
            method=method_key,
            **per[i],
        )
        for i in range(score.shape[0])
    ]
    return report, frame_rows


def main(root: Path = ROOT):
    # Verify original Pi3 L31 frozen calibration is untouched before starting.
    orig_cal_bytes = (root / 'calibration.json').read_bytes()
    if hashlib.sha256(orig_cal_bytes).hexdigest() != L31_FROZEN_HASH:
        raise ValueError('Original Pi3 L31 calibration.json hash mismatch!')

    scenes = _load_all_manifest_scenes(root)
    cal_scenes = [r['scene'] for r in scenes if r['role'] == 'calibration']
    if set(cal_scenes) != {'tum_cabinet', 'replica_office0'}:
        raise ValueError(f'Unexpected calibration scenes: {cal_scenes}')

    all_l22_scores = {}
    all_l31_scores = {}
    all_labels = {}
    for row in scenes:
        n = row['scene']
        all_l22_scores[n] = np.load(root / f'{n}_vggt_l22_scores.npz')
        all_l31_scores[n] = np.load(root / f'{n}_scores.npz')
        all_labels[n] = np.load(root / f'{n}_labels.npz')['labels'].reshape(24, -1)

    # 1. Fit VGGT L22 frozen thresholds strictly on calibration scenes
    l22_thresholds = {}
    for condition in ('cache', 'nocache'):
        for profile in ('post', 'pre'):
            for method in ('max', 'topk', 'frame'):
                key = f'{condition}_{profile}_{method}'
                l22_thresholds[key] = fit_thresholds(
                    np.concatenate([all_l22_scores[n][key].ravel() for n in cal_scenes]),
                    np.concatenate([all_labels[n].ravel() for n in cal_scenes]),
                )

    l22_cal_payload = json.dumps(
        dict(
            backbone='VGGT',
            layer='global_blocks[22]',
            calibration_scenes=cal_scenes,
            thresholds=l22_thresholds,
        ),
        indent=2,
    )
    l22_cal_sha = write_json_hashed(root / 'vggt_l22_calibration.json', json.loads(l22_cal_payload))

    # 2. Evaluate VGGT L22 on all scenes with frozen calibration
    l22_eval = {}
    l22_frames = []
    for row in scenes:
        n = row['scene']
        labels = all_labels[n]
        states = {}
        report = {}
        for key, thr in l22_thresholds.items():
            score = all_l22_scores[n][key]
            pred = classify(score, thr)
            states[key] = pred
            r, frows = _evaluate_method(score, labels, pred, row, key)
            report[key] = r
            l22_frames.extend(frows)
        np.savez_compressed(root / f'{n}_vggt_l22_states.npz', **states)
        l22_eval[n] = dict(
            role=row['role'],
            methods=report,
            evaluation_scope=row.get('metadata', {}).get('evaluation_scope', 'Approximate static-surface visibility'),
            quantitative_status=row.get('metadata', {}).get('quantitative_status', 'approximate_geometry'),
            frozen_calibration_sha256=l22_cal_sha,
        )

    (root / 'vggt_l22_metrics.json').write_text(json.dumps(l22_eval, indent=2, allow_nan=False))
    (root / 'vggt_l22_per_frame.json').write_text(json.dumps(l22_frames, indent=2, allow_nan=False))

    # 3. Dual-backbone L31 + L22 fusion (primary cache_post_topk) & head-to-head comparison
    l31_metrics = json.loads((root / 'metrics.json').read_text())
    fusion_thresholds = {}
    for mode in ('mean', 'min'):
        cal_fused = np.concatenate([
            fuse_support_scores(
                all_l31_scores[n]['cache_post_topk'],
                all_l22_scores[n]['cache_post_topk'],
                mode=mode,
            ).ravel()
            for n in cal_scenes
        ])
        fusion_thresholds[f'fused_{mode}_post_topk'] = fit_thresholds(
            cal_fused,
            np.concatenate([all_labels[n].ravel() for n in cal_scenes]),
        )

    comparison = dict(
        calibration_scenes=cal_scenes,
        pi3_l31_calibration_sha256=L31_FROZEN_HASH,
        vggt_l22_calibration_sha256=l22_cal_sha,
        fusion_thresholds=fusion_thresholds,
        scenes={},
    )
    for row in scenes:
        n = row['scene']
        labels = all_labels[n]
        fused_entry = {}
        fused_scores_save = {}
        fused_states_save = {}
        for mode in ('mean', 'min'):
            fkey = f'fused_{mode}_post_topk'
            fscore = fuse_support_scores(
                all_l31_scores[n]['cache_post_topk'],
                all_l22_scores[n]['cache_post_topk'],
                mode=mode,
            )
            fpred = classify(fscore, fusion_thresholds[fkey])
            fr, _ = _evaluate_method(fscore, labels, fpred, row, fkey)
            fused_entry[fkey] = fr
            fused_scores_save[fkey] = fscore
            fused_states_save[fkey] = fpred
        np.savez_compressed(root / f'{n}_l31_l22_fused.npz', **fused_scores_save, **{f'{k}_state': v for k, v in fused_states_save.items()})
        comparison['scenes'][n] = dict(
            role=row['role'],
            quantitative_status=row.get('metadata', {}).get('quantitative_status', 'approximate_geometry'),
            pi3_l31_cache_post_topk=l31_metrics[n]['methods']['cache_post_topk'],
            vggt_l22_cache_post_topk=l22_eval[n]['methods']['cache_post_topk'],
            vggt_l22_cache_pre_topk=l22_eval[n]['methods']['cache_pre_topk'],
            vggt_l22_nocache_post_topk=l22_eval[n]['methods']['nocache_post_topk'],
            **fused_entry,
        )

    (root / 'l31_l22_comparison.json').write_text(json.dumps(comparison, indent=2, allow_nan=False))

    # Re-verify Pi3 L31 frozen calibration immutability at end
    assert hashlib.sha256((root / 'calibration.json').read_bytes()).hexdigest() == L31_FROZEN_HASH

    print('=== Pi3 L31 vs VGGT L22 vs L31+L22 Fusion (cache_post_topk, evaluation scenes) ===')
    for n, entry in comparison['scenes'].items():
        if entry['role'] != 'evaluation':
            continue
        status = entry['quantitative_status']
        l31 = entry['pi3_l31_cache_post_topk']
        l22 = entry['vggt_l22_cache_post_topk']
        fm = entry['fused_mean_post_topk']
        fmin = entry['fused_min_post_topk']
        print(
            f"{n} [{status}]: "
            f"L31(wf={format_metric(l31['mixed_frame_macro_auc'])}, pool={format_metric(l31['auc'])}, ap={format_metric(l31['unseen_ap'])}) | "
            f"L22(wf={format_metric(l22['mixed_frame_macro_auc'])}, pool={format_metric(l22['auc'])}, ap={format_metric(l22['unseen_ap'])}) | "
            f"Mean(wf={format_metric(fm['mixed_frame_macro_auc'])}, pool={format_metric(fm['auc'])}, ap={format_metric(fm['unseen_ap'])}) | "
            f"Min(wf={format_metric(fmin['mixed_frame_macro_auc'])}, pool={format_metric(fmin['auc'])}, ap={format_metric(fmin['unseen_ap'])})"
        )


if __name__ == '__main__':
    main()
