"""CPU-only immutable F09A frame sampler; GT stays outside inference mounts."""
from pathlib import Path
import shutil
import numpy as np
from src.kway_submap.run_kway_scannet_gpu0 import load_scannet_valid_frames


def main():
    paths,poses,keys=load_scannet_valid_frames(Path('/scannet'),96)
    dst=Path('/stage/data/scannet_scene0025_00');dst.mkdir(parents=True,exist_ok=True)
    for p,k in zip(paths,keys): shutil.copy2(p,dst/(k+'.jpg'))
    gt=Path('/stage/evaluation_gt');gt.mkdir(exist_ok=True)
    np.savez_compressed(gt/'scannet_scene0025_00.npz',keys=np.array(keys),c2w_poses=poses)
    print('Prepared F09A sampler:',len(paths),keys[0],keys[-1])


if __name__=='__main__':main()
