import os
import torch
import numpy as np
from einops import rearrange
# src/model/encoder/encoder_sparse_promptda.py line 184
# ...
if not os.path.exists("output.ply"):
    from src.scripts.depth2pcd import depth2pcd
    import open3d as o3d
    ixt = context["intrinsics"].clone()
    # denormalize ixt
    ixt[:, :, 0] *= w
    ixt[:, :, 1] *= h
    ixt = np.array(ixt.squeeze(0).squeeze(0).cpu())
    pcd = depth2pcd(
        np.array(depth.squeeze(0).squeeze(0).cpu()),
        ixt,
        color=np.array(rearrange(context["image"].squeeze(0).squeeze(0), 'c h w -> h w c').cpu()),
        ret_pcd=True
    )
    o3d.io.write_point_cloud("output.ply", pcd)

# # build  cache  checkpoints  config  data  outputs  README.md  requirements.txt  scripts  src  streetgs  submodules  tmp.py
# src
# config 
# scripts  
# streetgs  
# requirements.txt  

# tmp.py
# README.md  
# submodules


