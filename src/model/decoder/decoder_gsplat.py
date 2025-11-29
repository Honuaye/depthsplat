from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
import torchvision

from ...dataset import DatasetCfg
from ..types import Gaussians
from .decoder import Decoder, DecoderOutput
from math import sqrt 
from gsplat import rasterization

from ...misc.utils import vis_depth_map

DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]

@dataclass
class DecoderGsplatCfg:
    name: Literal["gsplat"]
    # background_color: list[float]
    # make_scale_invariant: bool


class DecoderGsplat(Decoder[DecoderGsplatCfg]):
    background_color: Float[Tensor, "3"]
    
    def __init__(
        self,
        mode: str,
        cfg: DecoderGsplatCfg,
        dataset_cfg: DatasetCfg,
    ) -> None:
        super().__init__(cfg, dataset_cfg)
        self.mode = mode
        self.register_buffer(
            "background_color",
            torch.tensor(dataset_cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def rendering_fn(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        B, V, _, _  = intrinsics.shape
        H, W = image_shape
        
        # Convert tensors to float and prepare for batch processing
        xyzs = gaussians.means.float()  # [B, N, 3]
        opacitys = gaussians.opacities.squeeze(-1).float()  # [B, N]
        rotations = gaussians.rotations.float()  # [B, N, 4]
        scales = gaussians.scales.float()  # [B, N, 3]
        features = gaussians.harmonics.permute(0, 1, 3, 2).contiguous().float()  # [B, N, K, 3] or [B, N, D]
        covariances = gaussians.covariances.float() if gaussians.covariances is not None else None
        
        # Transform extrinsics to world-to-camera matrices
        test_w2c = extrinsics.float().inverse()  # [B, V, 4, 4]
        
        # Denormalize intrinsics to standard format
        test_intr_normalized = intrinsics.float()
        test_intr = test_intr_normalized.clone()
        test_intr[:, :, 0] = test_intr_normalized[:, :, 0] * W
        test_intr[:, :, 1] = test_intr_normalized[:, :, 1] * H
        
        # Calculate spherical harmonics degree
        sh_degree = int(sqrt(features.shape[-2])) - 1
        
        # Prepare backgrounds for batch processing
        backgrounds = self.background_color.unsqueeze(0).unsqueeze(0).repeat(B, V, 1)  # [B, V, 3]
        
        # Batch rasterization
        rendering, alpha, _ = rasterization(
            xyzs, rotations, scales, opacitys, features,
            test_w2c, test_intr, W, H, 
            sh_degree=sh_degree,
            render_mode="RGB+D", 
            packed=False,
            near_plane=1e-10,
            backgrounds=backgrounds,
            radius_clip=0.1,
            covars=covariances,
            rasterize_mode='antialiased'
        )  # [B, V, H, W, 4], [B, V, H, W]
        
        # Split RGB and depth
        rendered_imgs, rendered_depths = torch.split(rendering, [3, 1], dim=-1)
        rendered_imgs = rendered_imgs.clamp(0.0, 1.0)
        
        # Rearrange dimensions: [B, V, H, W, 3] -> [B, V, 3, H, W]
        rendered_imgs = rendered_imgs.permute(0, 1, 4, 2, 3)
        # Remove last dimension: [B, V, H, W, 1] -> [B, V, H, W]
        rendered_depths = rendered_depths.squeeze(-1)
        
        return DecoderOutput(rendered_imgs, rendered_depths, alpha)

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        
        return self.rendering_fn(gaussians, extrinsics, intrinsics, near, far, image_shape, depth_mode, cam_rot_delta, cam_trans_delta)
