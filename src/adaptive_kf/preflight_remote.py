"""Read-only hashes of offline model sources and weights, no GPU initialization."""
from pathlib import Path
import hashlib,json

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def tree(root):
    root=Path(root)
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py','.json','.safetensors','.pt','.bin')}

if __name__=='__main__':
    print(json.dumps(dict(pi3_source=tree('/home/jeonjw/paper2_f18_20261211/model-src/Pi3/pi3'),vggt_source=tree('/home/jeonjw/inference_hub_components/submap-baselines/S-VGGT/vggt'),pi3_weights=tree('/home/jeonjw/inference_hub/weights/kv_tracker/pi3'),vggt_weights=sha('/home/jeonjw/inference_hub/weights/vggt_slam2/model.pt')),indent=2))
