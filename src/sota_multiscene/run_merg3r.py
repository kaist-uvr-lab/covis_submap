"""Existing MERG3R algorithm with local checkpoint loading only."""
import sys
import json,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '/code/MERG3R')
import main
from algos.utils import Pi3
torch.manual_seed(33); np.random.seed(33)
original = main.load_model


def local_load(name='vggt', device=None):
    if name == 'pi3':
        return Pi3.from_pretrained('/weights/kv_tracker/pi3').to(device).eval(), device
    return original(name, device)


main.load_model = local_load
if __name__ == '__main__':
    native=Path(sys.argv[sys.argv.index('--output_dir')+1])
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    main.main()
    torch.cuda.synchronize()
    metadata=dict(seconds=time.perf_counter()-start,peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,
                  scope='Native MERG3R main: preprocessing, sequence creation, Pi3 loading/inference, alignment, tracking, BA and export; PyTorch peak allocated CUDA memory')
    (native.parent/'inference.json').write_text(json.dumps({'merg3r_pi3':metadata},indent=2))
