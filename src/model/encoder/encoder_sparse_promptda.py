from dataclasses import dataclass
from typing import Literal, Optional
import os
import torch
import numpy as np
import cv2
import imageio
from einops import rearrange
from torch import nn
from omegaconf import DictConfig, OmegaConf
from src.misc.parallel_utils import async_call
from src.misc.vis_util import visualize_depth
from src.dataset.types import BatchedExample, DataShim
from src.model.encoder import Encoder
from src.model.encoder.pdav2.sparse_promptda_wrapper import SparsePromptDA
from src.model.encoder.pdav2.dpt_head import DPTHead
from src.model.encoder.common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg
from src.model.types import Gaussians
from src.geometry.projection import sample_image_grid
from src.global_cfg import get_cfg
@dataclass
class EncoderSparsePromptDACfg:
    name: Literal["sparse_promptda"]
    dino_checkpoint: str
    sparse_promptda_checkpoint: str
    gaussian_adapter: GaussianAdapterCfg
    freeze_dino: bool = True
    freeze_pda: bool = True
    output_depth_only: bool = False
    save_vis_depth: bool = False
    # Guassian parameters
    gaussian_regressor_channels: int = 64
    init_sh_input_img: bool = True
    num_surfaces: int = 1
    # 飞点过滤相关配置
    filter_flying_points: bool = True  # 是否过滤周围没有近邻的3D点
    flying_neighbor_factor: float = 4.0  # 阈值 = 所有点最小邻域距离的中位数 * 该因子，超过则认为是飞点
    flying_adaptive_alpha: float = 1.0  # 远景保护相关参数 adaptive 模式: 局部阈值 = 基础阈值 * (depth/depth_median)^alpha

class EncoderSparsePromptDA(Encoder[EncoderSparsePromptDACfg]):
    def __init__(self, cfg: EncoderSparsePromptDACfg) -> None:
        super().__init__(cfg)
        sparse_promptda_config = OmegaConf.create({
            "dino_checkpoint": cfg.dino_checkpoint,
            "ckpt_path": cfg.sparse_promptda_checkpoint,
            "freeze_dino": cfg.freeze_dino,
            "freeze_pda": cfg.freeze_pda,
        })
        self.depth_predictor = SparsePromptDA(sparse_promptda_config)
        self._save_vis_depth = cfg.save_vis_depth
        self._concat_axis = 1
        self._save_vis_depth_and_concat_img = True
        self._save_vis_depth_and_concat_gt = True
        self._save_vis_depth_and_concat_lowres = True
        self.output_depth_only = cfg.output_depth_only
        self.num_surfaces = cfg.num_surfaces
        self.init_sh_input_img = cfg.init_sh_input_img
        # flying point filter
        self.filter_flying_points = cfg.filter_flying_points
        self.flying_neighbor_factor = cfg.flying_neighbor_factor
        self.flying_adaptive_alpha = cfg.flying_adaptive_alpha
        model_configs = {
            'vits': {'in_channels': 384, 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'in_channels': 768, 'features': 96, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'in_channels': 1024, 'features': 128, 'out_channels': [128, 256, 512, 1024]},
        }
        self.feature_upsampler = DPTHead(**model_configs['vitl'], depth_in_channels=self.depth_predictor.model_config['features'])
        feature_upsampler_channels = model_configs['vitl']["features"] # 128
        # concat(img, depth, features)
        in_channels = 3 + 1 + feature_upsampler_channels
        channels = cfg.gaussian_regressor_channels
        # conv regressor
        modules = [
                    nn.Conv2d(in_channels, channels, 3, 1, 1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, 1, 1),
                ]
        self.gaussian_regressor = nn.Sequential(*modules)
        # gaussians adapter
        self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)
        # predict gaussian parameters: scale, q, sh, offset, opacity
        num_gaussian_parameters = self.gaussian_adapter.d_in + 2 + 1
        # concat(img, features, regressor_out)
        in_channels = 3 + feature_upsampler_channels + channels
        self.gaussian_head = nn.Sequential(
                nn.Conv2d(in_channels, num_gaussian_parameters,
                          3, 1, 1, padding_mode='replicate'),
                nn.GELU(),
                nn.Conv2d(num_gaussian_parameters,
                          num_gaussian_parameters, 3, 1, 1, padding_mode='replicate')
            )

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
    ):
        device = context["image"].device
        b, v, _, h, w = context["image"].shape
        # results_dicts = []
        depths = []
        disparities = []
        features_dinos = []
        features_depths = []
        for vi in range(v):
            depth_batch = {
                "disparity": context["disparity"][:, vi],
                "disparity_mask": context["disparity_mask"][:, vi],
                "prompt_disparity": context["prompt_disparity"][:, vi],
                "prompt_mask": context["prompt_mask"][:, vi],
                "image": context["image"][:, vi],
                "image_name": [img_names[vi] for img_names in context["image_name"]],
            }
            results_dict = self.depth_predictor.forward_test(depth_batch, return_features=True)
            # results_dicts.append(results_dict)
            depth = results_dict['depth']  # [B, 1, H, W]
            # video depth
            # new_depth_path = f"outputs/pda/test/video_depth_orig_pred/002/waymo-newsingle_scene__002__images__{depth_batch['image_name'][0].split('/')[-1].replace('png', 'npz')}"
            # new_depth = torch.Tensor(np.load(new_depth_path)['data']).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, H, W]
            # depth = new_depth
            depths.append(depth)
            disparity = results_dict['disparity']  # [B, 1, H, W]
            disparities.append(disparity)
            features_dinos.append(results_dict['features_dino']) # [[1, 1024, 36, 48], [1, 1024, 36, 48], [1, 1024, 36, 48], [1, 1024, 36, 48]]
            features_depths.append(results_dict['features_depth']) # [[1, 256, 288, 384]]
            if self._save_vis_depth:
                save_names = []
                for img_name in depth_batch["image_name"]:
                    parts = img_name.split('/')
                    save_name = f"{parts[3]}_{parts[4]}_{parts[-1]}" # data/waymo/processed/training/003/images/000000_0.png
                    save_names.append(save_name)
                self.save_depth(depth, save_names, "orig_pred")
                self.save_vis_depth(
                    results_dict[f"disparity"],
                    depth_batch["image"],
                    save_names,
                    "vis_depth",
                    gt_depth=depth_batch["depth"] if "depth" in depth_batch else None, # None
                    prompt=depth_batch[f"prompt_disparity"],
                    norm_depth=results_dict["norm_depth"] if "norm_depth" in results_dict else None,
                    geometry_type="disparity",
                )
        # TODO: ONLY FOR SINGLE VIEW NOW!!!
        assert len(depths) == 1, "Currently only support single view input"
        features_dino = features_dinos[0]
        features_depth = features_depths[0]
        depth = depths[0]
        disparity = disparities[0]
        size = (depth.shape[-2], depth.shape[-1]) # (504, 756)
        # Upsample features using DPT Head
        features_upsampled = self.feature_upsampler(features_dino, features_depth, size) # [1, 128, 504, 672]
        # unet input
        concat = torch.cat((
            rearrange(context["image"], "b v c h w -> (b v) c h w"),
            rearrange(depth, "b v h w -> (b v) () h w"),
            features_upsampled,
        ), dim=1) # [1, 132, 504, 672]
        out = self.gaussian_regressor(concat) # [1, 64, 504, 672]
        out = torch.cat((
            out, 
            rearrange(context["image"], "b v c h w -> (b v) c h w"), 
            features_upsampled
        ), dim=1) # [1, 195, 504, 672]
        gaussians = self.gaussian_head(out)  # [BV, C, H, W] = [1, 37, 504, 672]
        gaussians = rearrange(gaussians, "(b v) c h w -> b v c h w", b=b, v=v) # [1, 1, 37, 504, 672]
        raw_gaussians = rearrange(gaussians, "b v c h w -> b v (h w) c") # [B, V, H*W, 84] = [1, 1, 338688, 37]
        # [B, V, H*W, 1, 1]
        opacities = raw_gaussians[..., :1].sigmoid().unsqueeze(-1) # [1, 1, 338688, 1, 1]
        raw_gaussians = raw_gaussians[..., 1:] # [1, 1, 338688, 36]
        # Convert the features and depths into Gaussians.
        xy_ray, _ = sample_image_grid((h, w), device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy") # [338688, 1, 2]
        gaussians = rearrange(
            raw_gaussians,
            "... (srf c) -> ... srf c",
            srf=self.num_surfaces,
        ) # [1, 1, 338688, 1, 36]
        offset_xy = gaussians[..., :2].sigmoid() # [1, 1, 338688, 1, 2]
        pixel_size = 1 / torch.tensor((w, h), dtype=torch.float32, device=device)
        xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size # [1, 1, 338688, 1, 2]

        sh_input_images = context["image"]

        gaussians = self.gaussian_adapter.forward(
            rearrange(context["extrinsics"], "b v i j -> b v () () () i j"),
            rearrange(context["intrinsics"], "b v i j -> b v () () () i j"),
            rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"),
            rearrange(depth, "b v h w -> b v (h w) () ()"),
            opacities,
            rearrange(gaussians[..., 2:], "b v r srf c -> b v r srf () c",),
            (h, w),
            input_images=sh_input_images if self.init_sh_input_img else None,
        )
        # ====== split 1 ==========
        # ====== split 1 ==========

        gaussians = Gaussians(
            rearrange(
                gaussians.means,
                "b v r srf spp xyz -> b (v r srf spp) xyz",
            ),
            rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(
                gaussians.opacities,
                "b v r srf spp -> b (v r srf spp)",
            ),
            rearrange(
                gaussians.scales,
                "b v r srf spp d -> b (v r srf spp) d",
            ),
            rearrange(
                gaussians.rotations,
                "b v r srf spp d -> b (v r srf spp) d",
            )
        )
        if self.output_depth_only:
            return {
                "depth": depth,
                "disparity": disparity,
            }
        else:
            # ================= flying point filter =================
            if self.filter_flying_points:
                try:
                    expected_points = v * h * w * self.num_surfaces
                    if gaussians.means.shape[1] == expected_points and v == 1 and self.num_surfaces == 1:
                        means_grid = gaussians.means.view(b, v, h, w, 3)[:, 0]  # [B,H,W,3]
                        # [B,1,H,W] -> [B,H,W]
                        depth_grid = depth.view(b, h, w)
                        # 计算与 4-邻域的距离 (L2) # 右邻
                        dist_right = (means_grid[:, :, 1:, :] - means_grid[:, :, :-1, :]).pow(2).sum(-1).sqrt()  # [B,H,W-1]
                        # 下邻
                        dist_down = (means_grid[:, 1:, :, :] - means_grid[:, :-1, :, :]).pow(2).sum(-1).sqrt()    # [B,H-1,W]
                        # 初始化最小距离为 +inf
                        min_dists = torch.full((b, h, w), float('inf'), device=means_grid.device, dtype=means_grid.dtype)
                        # 右邻距离传播到两个像素
                        min_dists[:, :, :-1] = torch.minimum(min_dists[:, :, :-1], dist_right)
                        min_dists[:, :, 1:] = torch.minimum(min_dists[:, :, 1:], dist_right)
                        # 下邻距离传播
                        min_dists[:, :-1, :] = torch.minimum(min_dists[:, :-1, :], dist_down)
                        min_dists[:, 1:, :] = torch.minimum(min_dists[:, 1:, :], dist_down)
                        # 计算全局中位数（忽略 inf 边界：边界像素仍会有来自一侧的距离）
                        valid_mask = torch.isfinite(min_dists)
                        if valid_mask.any():
                            median_dist = min_dists[valid_mask].median()
                            base_threshold = median_dist * self.flying_neighbor_factor
                            depth_median = depth_grid.median()
                            alpha = self.flying_adaptive_alpha
                            # 阈值随深度线性(或幂)放大: (d / depth_median)^alpha
                            scale = (depth_grid / (depth_median + 1e-6)).clamp(min=0.1) ** alpha
                            threshold_map = base_threshold * scale
                            near_mask = torch.ones_like(min_dists, dtype=torch.bool)  # 自适应不过滤全部，只是放宽

                            flying_mask = (min_dists > threshold_map) & near_mask  # [B,H,W]
                            if flying_mask.any():
                                flying_mask_flat = flying_mask.view(b, -1)  # [B,H*W]
                                gaussians.opacities[flying_mask_flat] = 0.0
                    # else: 点数量不匹配则跳过过滤
                except Exception as e:
                    if global_step == 0:
                        print(f"[EncoderSparsePromptDA] Flying point filter skipped due to error: {e}")
            # ==============================================
            return {
                "depth": depth,
                "gaussians": gaussians,
            }

        # ====== split 2 ==========
        # ====== split 2 ==========

    # ====== split 2 ==========
    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            # 对于单视图，确保只有一个视图
            if "image" in batch and batch["image"].shape[1] > 1:
                # 只保留第一个视图
                batch["image"] = batch["image"][:, :1]  # [B, 1, C, H, W]
            return batch
        return data_shim
    @property
    def sampler(self):
        return None
    
    @async_call
    def save_depth(self, depths, names, tag) -> None:
        if not isinstance(depths, torch.Tensor):
            depths = torch.tensor(depths).unsqueeze(0).unsqueeze(0)
        for b in range(len(depths)):
            depth_np = depths[b][0].float().detach().cpu().numpy()
            # last_split_len = len(name[b].split(".")[-1])
            # save_name = name[b][: -(last_split_len + 1)] + ".npz"
            save_name = names[b]
            img_path = os.path.join("test_output", f"{tag}/{save_name}")
            img_path = img_path.replace(".png", ".npz")
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            np.savez_compressed(img_path, data=np.round(depth_np, 3))
    
    @async_call
    def save_vis_depth(
        self, depth, rgb, name, tag, gt_depth=None, prompt=None, norm_depth=None, geometry_type="disparity"
    ) -> None:
        # import ipdb; ipdb.set_trace()
        for b in range(len(depth)):
            depth_np = depth[b][0].float().detach().cpu().numpy()
            save_name = name[b]
            save_imgs = []
            # depth_max = 0.5
            save_img, depth_min, depth_max = visualize_depth(
                depth_np,
                ret_minmax=True,
                ret_type=np.float64,
            )
            # depth_min, depth_max = 0.15, 1.5
            # save_img = visualize_depth(
            #     depth_np,
            #     depth_min=depth_min,
            #     depth_max=depth_max,
            #     ret_type=np.float64,
            # )
            save_imgs.append(save_img)

            if self._save_vis_depth_and_concat_img:
                rgb_np = rgb[b].float().detach().cpu().numpy().transpose((1, 2, 0))
                rgb_np = cv2.resize(rgb_np, (save_img.shape[1], save_img.shape[0]), interpolation=cv2.INTER_AREA)
                save_img = np.concatenate([rgb_np, save_img], axis=self._concat_axis)
                save_imgs.append(rgb_np)

            if gt_depth is not None and self._save_vis_depth_and_concat_gt:
                gt_depth_np = gt_depth[b][0].float().detach().cpu().numpy()
                if geometry_type == "disparity":
                    gt_depth_np = 1.0 / (gt_depth_np + 1e-6)
                gt_depth_vis = visualize_depth(
                    gt_depth_np,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    ret_type=np.float64,
                )
                save_img = np.concatenate([save_img, gt_depth_vis], axis=self._concat_axis)
                save_imgs.append(gt_depth_vis)
            if prompt is not None and self._save_vis_depth_and_concat_lowres:
                # raise NotImplementedError("Lowres depth visualization is not implemented")
                prompt_np = prompt[b][0].float().detach().cpu().numpy()
                tar_h, tar_w = depth_np.shape[0], depth_np.shape[1]
                if prompt_np.shape[1] != tar_w or prompt_np.shape[0] != tar_h:
                    # if (prompt_np == 0.0).sum() >= 10 and self._save_sparse_depth:
                    #     u, v = prompt_np.nonzero()
                    #     orig_u, orig_v = u, v
                    #     u, v = (u * tar_h / prompt_np.shape[0]).astype(np.int32), (
                    #         v * tar_w / prompt_np.shape[1]
                    #     ).astype(np.int32)
                    #     prompt_np_new = np.zeros_like(depth_np)
                    #     prompt_np_new[u, v] = prompt_np[orig_u, orig_v]
                    #     prompt_np = prompt_np_new
                    # else:
                    prompt_np = cv2.resize(prompt_np, (tar_w, tar_h), interpolation=cv2.INTER_LINEAR)
                prompt_np = visualize_depth(
                    prompt_np,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    ret_type=np.float64,
                )
                # prompt_np = colorize_depth_maps(
                #     prompt_np,
                #     prompt_np.min() if self._near_depth < 0.0 else self._near_depth,
                #     prompt_np.max() if self._far_depth < 0.0 else self._far_depth,
                # )[0].transpose((1, 2, 0))
                prompt_np = cv2.resize(
                    prompt_np, (depth_np.shape[1], depth_np.shape[0]), interpolation=cv2.INTER_LINEAR
                )
                save_img = np.concatenate([save_img, prompt_np], axis=self._concat_axis)
                save_imgs.append(prompt_np)
            if norm_depth is not None:
                raise NotImplementedError("Normalized depth visualization is not implemented")
                tar_h, tar_w = depth_np.shape[0], depth_np.shape[1]
                norm_depth_np = norm_depth[b][0].detach().cpu().numpy()
                # print(norm_depth_np)
                norm_depth_np = colorize_depth_maps(norm_depth_np, norm_depth_np.min(), norm_depth_np.max())[
                    0
                ].transpose((1, 2, 0))
                norm_depth_np = cv2.resize(norm_depth_np, (tar_w, tar_h), interpolation=cv2.INTER_LINEAR)
                save_img = np.concatenate([save_img, norm_depth_np], axis=self._concat_axis)
            if save_name.endswith(".h5"):
                save_name = save_name.replace(".h5", ".png")
            img_path = os.path.join("test_output", f"{tag}/{save_name}")
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            imageio.imwrite(img_path, (save_img * 255.0).astype(np.uint8))


