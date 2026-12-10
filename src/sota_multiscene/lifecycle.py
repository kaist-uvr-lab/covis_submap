"""Run identity, content provenance and crash-safe output isolation (stdlib only)."""
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

SCENES = ['apart2', 'tum_longoffice', 'scannet_scene0025_00']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def hash_source_tree(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = {}
    for p in sorted(root.rglob('*')):
        relative = p.relative_to(root)
        if '.git' in relative.parts or '__pycache__' in relative.parts or p.suffix == '.pyc':
            continue
        if p.is_file():
            files[relative.as_posix()] = digest(p)
    return files


def require_scenes(root):
    for scene in SCENES:
        if not (Path(root) / scene).is_dir():
            raise FileNotFoundError('Required scene missing: ' + scene)


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected JSON object: ' + str(path))
    return value


def record_output(out, name, prediction):
    out = Path(out)
    context = read_json(out / 'run.json')
    records_path = out / 'outputs.json'
    records = read_json(records_path) if records_path.exists() else {}
    records[name] = dict(context, path=Path(prediction).relative_to(out).as_posix(),
                         sha256=digest(prediction))
    temp = out / ('outputs.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(records, indent=2))
    temp.replace(records_path)


def verify_output(out, name, prediction):
    out = Path(out)
    context = read_json(out / 'run.json')
    record = read_json(out / 'outputs.json')[name]
    if not isinstance(record, dict):
        raise ValueError('Invalid output record object')
    if any(record.get(k) != context.get(k) for k in ['run_id', 'provenance_fingerprint', 'manifest_sha256']):
        raise ValueError('Prediction belongs to a different run')
    if record['path'] != Path(prediction).relative_to(out).as_posix() or record['sha256'] != digest(prediction):
        raise ValueError('Prediction bytes/path do not match run evidence')
    return context


def performance_values(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('Invalid performance metadata object')
    seconds = metadata.get('seconds', metadata.get('total_sec'))
    peak = metadata.get('peak_vram_mib')
    for value in (seconds, peak):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Missing/invalid runtime or peak VRAM metadata')
    return seconds, peak


def prepare_output(out, fingerprint, manifest_hash, required_outputs=None):
    out = Path(out)
    try:
        job = read_json(out / 'job.json')
        context = read_json(out / 'run.json')
        reusable = (job.get('exit_code') == 0 and job.get('run_id') == context['run_id']
                    and context['provenance_fingerprint'] == fingerprint
                    and context['manifest_sha256'] == manifest_hash)
        records = read_json(out / 'outputs.json')
        complete = set(required_outputs or records).issubset(records)
        if reusable and records and complete:
            if digest(out / 'manifest.json') != manifest_hash:
                raise ValueError('Run manifest changed')
            metadata = read_json(out / 'inference.json')
            for name in (required_outputs or records):
                key = 'merg3r_pi3' if name == 'merg3r_colmap' else name
                performance_values(metadata[key])
            for name, record in records.items():
                verify_output(out, name, out / record['path'])
            return context, job
    except (OSError, ValueError, KeyError, TypeError):
        pass
    # Archive even if a crash occurred before job.json was written.
    if out.exists() and any(out.iterdir()):
        out.rename(out.with_name(out.name + '_previous_' + str(time.time_ns())))
    out.mkdir(parents=True, exist_ok=True)
    context = dict(run_id=uuid.uuid4().hex, provenance_fingerprint=fingerprint,
                   manifest_sha256=manifest_hash)
    (out / 'run.json').write_text(json.dumps(context, indent=2))
    return context, None
