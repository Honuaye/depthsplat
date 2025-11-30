from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import moviepy as mpy
import torch
import wandb
from einops import pack, rearrange, repeat
from jaxtyping import Float
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.utilities import rank_zero_only
from torch import Tensor, nn, optim
import numpy as np
import json

from ..model.types import Gaussians
from ..dataset.types import BatchedExample
from ..dataset import DatasetCfg, get_data_shim
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.step_tracker import StepTracker
from ..misc.utils import vis_depth_map
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.camera_trajectory.shift import (
    generate_shift,
    generate_shift_transformation,
)
from ..visualization.camera_trajectory.spin import generate_spin
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from ..visualization import layout
from ..visualization.validation_in_3d import render_cameras, render_projections
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from .encoder.backbone.unimatch.geometry import coords_grid

from src.geometry.projection import sample_image_grid, get_world_rays
from src.misc.ply_export import export_ply
from gsplat import rasterization
@dataclass
class OptimizerCfg:
    lr: float
    T_0: int
    T_mult: int
    warm_up_steps: int
    weight_decay: float
    cosine_lr: bool = True

@dataclass
class TestCfg:
    output_path: Path
    compute_scores: bool
    crop_range_h: list | None
    crop_range_w: list | None
    save_encoder_depth: bool
    save_image: bool
    save_video: bool
    novel_view_video: bool
    novel_view_video_every_n_batches: int
    novel_view_video_with_pcd: bool
    save_gaussian: bool
    lane_shift: bool
    lane_shift_step: list[float]  # 改为数组
    lane_rotate: bool
    lane_rotate_step: list[float]  # 旋转角度数组（角度）
    eval_time_skip_steps: int
    test_cur_with_cur: bool

@dataclass
class TrainCfg:
    depth_mode: DepthRenderingMode | None
    extended_visualization: bool
    print_log_every_n_steps: int
    validate_log_imgs_every_n_batches: int
    validate_log_videos_every_n_batches: int
    validate_log_cameras: bool
    validate_log_projections: bool

@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass

class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.crop_h = test_cfg.crop_range_h
        self.crop_w = test_cfg.crop_range_w
        self.step_tracker = step_tracker
        # Set up the model.
        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)
        # This is used for testing.
        self.benchmarker = Benchmarker()
        self.prob_image = []
        self.prob_depth = []
        self.prob_encoder_depths = []
        self.prob_image_shift = []
        self.prob_depth_shift = []
        self.prob_image_shift_dict = {}
        self.prob_image_rotate = []
        self.prob_depth_rotate = []
        self.prob_image_rotate_dict = {}
        self.scene = None
        if self.test_cfg.compute_scores:
            self.test_step_outputs = {}
            self.time_skip_steps_dict = {"encoder": 0, "decoder": 0}

    def training_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape

        # Run the model.
        encoder_output = self.encoder(
            batch["context"], self.global_step, False
        )
        extrinsics = torch.cat([batch["target"]["extrinsics"], batch["context"]["extrinsics"]], dim=1)
        intrinsics = torch.cat([batch["target"]["intrinsics"], batch["context"]["intrinsics"]], dim=1)
        near = torch.cat(
            [repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v), batch["context"]["near"]],
            dim=1
        )
        far = torch.cat(
            [repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v), batch["context"]["far"]],
            dim=1
        )
        output = self.decoder.forward(
            encoder_output["gaussians"],
            extrinsics,
            intrinsics,
            near,
            far,
            (h, w),
            depth_mode=self.train_cfg.depth_mode,
        )
        context_gt = batch["context"]["image"]
        target_gt = batch["target"]["image"]

        # TODO: ONLY SUPPORT SINGLE VIEW FOR NOW
        context_id = batch["context"]["index"][0] # [B, V] -> [V] = [1]
        target_id = batch["target"]["index"][0] # [B, V] -> [V] = [1]
        
        # Get visibility mask if available (new tensor format)
        visibility_mask = None
        if 'visibility_masks' in batch:
            # visibility_masks shape: [B, num_contexts, num_targets, H, W]
            visibility_mask = batch['visibility_masks'][:, 0, 0] # [B, H, W] For single context and target view
            visibility_mask = rearrange(visibility_mask, 'b h w -> b 1 h w')  # [B, H, W] -> [B, C, H, W]

        # Compute metrics.
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color[:, :v], "b v c h w -> (b v) c h w"), # target
            visibility_mask
        )
        self.log("train/psnr_probabilistic", psnr_probabilistic.detach().cpu().numpy().mean())

        geometric_overlap = batch["geometric_overlap"]
        self.log("train/geometric_overlap_min", geometric_overlap.detach().cpu().numpy().min())
        self.log("train/geometric_overlap_max", geometric_overlap.detach().cpu().numpy().max())

        # Compute and log loss.
        total_loss = 0
        for loss_fn in self.losses:
            loss_target = loss_fn.forward(output.color[:, :v], # target
                                          target_gt, 
                                          encoder_output["gaussians"], 
                                          self.global_step, 
                                          depth=None if self.train_cfg.depth_mode is None else output.depth[:, :v], 
                                          mask=visibility_mask.unsqueeze(1) # [B, 1, H, W] -> [B, 1, 1, H, W]
                                          )
            loss_context = loss_fn.forward(output.color[:, v:], # context
                                           context_gt, 
                                           encoder_output["gaussians"], 
                                           self.global_step
                                           )
            self.log(f"loss/{loss_fn.name}", loss_target.detach().cpu() + loss_context.detach().cpu())
            self.log(f"loss/{loss_fn.name}_target", loss_target.detach().cpu())
            self.log(f"loss/{loss_fn.name}_context", loss_context.detach().cpu())
            total_loss = total_loss + loss_target * 0.3 + loss_context
        self.log("loss/total", total_loss.detach().cpu())

        # if (
        #     self.global_rank == 0
        #     and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        # ):
        #     print(
        #         f"train step {self.global_step}; "
        #         f"scene = {[x[:20] for x in batch['scene']]}; "
        #         # f"bound = [{batch['context']['near'].detach().cpu().numpy().mean()} "
        #         # f"{batch['context']['far'].detach().cpu().numpy().mean()}]; "
        #         f"loss = {total_loss:.6f}"
        #     )
        self.log("info/near", batch["context"]["near"].detach().cpu().numpy().mean())
        self.log("info/far", batch["context"]["far"].detach().cpu().numpy().mean())
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss

    def test_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1

        # Render Gaussians.
        with self.benchmarker.time("encoder"):
            encoder_output = self.encoder(
                batch["context"],
                self.global_step,
                deterministic=False,
            )
        if self.test_cfg.test_cur_with_cur:
            with self.benchmarker.time("decoder", num_calls=v):
                output = self.decoder.forward(
                    encoder_output["gaussians"],
                    batch["context"]["extrinsics"],
                    batch["context"]["intrinsics"],
                    repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                    repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                    (h, w),
                    depth_mode="depth",
                )
        else:
            with self.benchmarker.time("decoder", num_calls=v):
                output = self.decoder.forward(
                    encoder_output["gaussians"],
                    batch["target"]["extrinsics"],
                    batch["target"]["intrinsics"],
                    repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                    repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                    (h, w),
                    depth_mode="depth",
                )
        (scene,) = batch["scene"]
        self.scene = scene
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name
        
        images_prob = output.color[0].clone()
        depths_prob = output.depth[0].clone()
        rgb_gt = batch["target"]["image"][0].clone()

        if self.test_cfg.test_cur_with_cur:
            rgb_gt = batch["context"]["image"][0].clone()
        else:
            rgb_gt = batch["target"]["image"][0].clone()

        if self.test_cfg.save_encoder_depth:
            # Save encoder depth if configured
            self.prob_encoder_depths.append(encoder_output["depth"][0].clone())
            if self.test_cfg.save_image:
                for image_name, depth in zip(batch["context"]["image_name"][0], encoder_output["depth"][0]):
                    image_name = image_name.split("/")[-1].split(".")[0]

                 save_image(vis_depth_map(depth), path / scene / f"encoder_depth/{image_name}.jpg")

        
        # save single images
        for prob_i, prob_d in zip(images_prob, depths_prob):
            self.prob_image.append(prob_i)
            self.prob_depth.append(prob_d)
        
        if self.test_cfg.lane_shift:
            # Iterate through each shift step value
            for shift_step in self.test_cfg.lane_shift_step:
                tf = torch.eye(4, dtype=torch.float32, device=batch["target"]["image"].device)
                tf = tf.broadcast_to((b, v, 4, 4)).clone()
                tf[..., 0, 3] += shift_step # TODO: use intellegent shift step
                shifted_extrinsics = batch["context"]["extrinsics"].clone()
                shifted_extrinsics[..., 1, 3] += shift_step
                with self.benchmarker.time("decoder", num_calls=v):
                    output_shift = self.decoder.forward(
                        encoder_output["gaussians"],
                        shifted_extrinsics,
                        batch["context"]["intrinsics"],
                        repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                        repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                        (h, w),
                        depth_mode="depth",
                    )
                images_prob_shift = output_shift.color[0].clone()
                # depths_prob_shift = output_shift.depth[0].clone()
                
                # Save images for each shift value
                if self.test_cfg.save_image:
                    for image_name, color in zip(batch["context"]["image_name"][0], images_prob_shift):
                        image_name = image_name.split("/")[-1].split(".")[0]
                        save_image(color, path / scene / f"pred_shift_{shift_step}/{image_name}.jpg")
                
                # save single images for video
                # for prob_i, prob_d in zip(images_prob_shift, depths_prob_shift):
                for prob_i in images_prob_shift:
                    self.prob_image_shift.append(prob_i)
                    # self.prob_depth_shift.append(prob_d)

        if self.test_cfg.lane_rotate:
            # Create rotation transformation matrix around Z-axis
            for rotate_angle in self.test_cfg.lane_rotate_step:
                # Convert angle from degrees to radians
                rotate_rad = np.radians(rotate_angle)
                c, s = np.cos(rotate_rad), np.sin(rotate_rad)
                
                # Create rotation transformation matrix
                tf_rotate = torch.eye(4, dtype=torch.float32, device=batch["target"]["image"].device)
                tf_rotate = tf_rotate.broadcast_to((b, v, 4, 4)).clone()
                tf_rotate[..., 0, 0] = c
                tf_rotate[..., 0, 1] = -s
                tf_rotate[..., 1, 0] = s
                tf_rotate[..., 1, 1] = c
                
                with self.benchmarker.time("decoder", num_calls=v):
                    output_rotate = self.decoder.forward(
                        encoder_output["gaussians"],
                        batch["target"]["extrinsics"],
                        batch["target"]["intrinsics"],
                        repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                        repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                        (h, w),
                        # depth_mode="depth", # did not implement depth rotate yet
                        shift_trans=tf_rotate,
                        trans_type="rotate"
                    )
                images_prob_rotate = output_rotate.color[0].clone()
                # save single images
                for prob_i in images_prob_rotate:
                    self.prob_image_rotate.append(prob_i)

        # Save images.
        if self.test_cfg.save_image:
            for image_name, color in zip(batch["target"]["image_name"][0], images_prob):
                image_name = image_name.split("/")[-1].split(".")[0]
                save_image(color, path / scene / f"pred/{image_name}.jpg")
            for image_name, color in zip(batch["target"]["image_name"][0], rgb_gt):
                image_name = image_name.split("/")[-1].split(".")[0]
                save_image(color, path / scene / f"target/{image_name}.jpg")
            # shift images are now saved within the shift loop above
            if self.test_cfg.lane_rotate:
                for image_name, color in zip(batch["target"]["image_name"][0], images_prob_rotate):
                    image_name = image_name.split("/")[-1].split(".")[0]
                    save_image(color, path / scene / f"pred_rotate/{image_name}.jpg")
        
        # save gaussians
        if self.test_cfg.save_gaussian:
            scene = batch["scene"][0]
            image_name = batch["context"]["image_name"][0][0].split("/")[-1].split(".")[0]
            save_path = path / scene / 'gaussians' / (image_name + '.ply')
            export_ply(encoder_output["gaussians"].means[0], 
                       encoder_output["gaussians"].harmonics[0], 
                       encoder_output["gaussians"].opacities[0], 
                       save_path,
                       covariances=encoder_output["gaussians"].covariances[0],
                       )

        if self.test_cfg.novel_view_video and batch_idx % self.test_cfg.novel_view_video_every_n_batches == 0:
            self.render_video_shift(batch)
            self.render_video_context2target(batch)
            self.render_video_interpolation(batch)
            self.render_video_wobble(batch)
            if self.train_cfg.extended_visualization:
                self.render_video_interpolation_exaggerated(batch)

        # compute scores
        if self.test_cfg.compute_scores:
            if batch_idx < self.test_cfg.eval_time_skip_steps:
                self.time_skip_steps_dict["encoder"] += 1
                self.time_skip_steps_dict["decoder"] += v
            rgb = images_prob

            # Get visibility mask for test metrics if available (new tensor format)
            visibility_mask = None
            if 'visibility_masks' in batch:
                # visibility_masks shape: [B, num_contexts, num_targets, H, W]
                visibility_mask = batch['visibility_masks'][:, 0, 0] # [B, H, W] For single context and target view
                visibility_mask = rearrange(visibility_mask, 'b h w -> b 1 h w')  # [B, H, W] -> [B, C, H, W]
                
            # Add masked metrics if visibility mask is available
            if visibility_mask is not None:
                if f"psnr_masked" not in self.test_step_outputs:
                    self.test_step_outputs[f"psnr_masked"] = []
                if f"ssim_masked" not in self.test_step_outputs:
                    self.test_step_outputs[f"ssim_masked"] = []
                if f"lpips_masked" not in self.test_step_outputs:
                    self.test_step_outputs[f"lpips_masked"] = []
                
                # Apply mask
                 rgb_gt_masked = rgb_gt * visibility_mask
                rgb_masked = rgb * visibility_mask
                
                # Compute metrics on visible pixels only
                visible_pixels = visibility_mask.squeeze() > 0  # [H, W]
                if visible_pixels.sum() > 0:
                    # For PSNR: compute MSE only on visible pixels
                    self.test_step_outputs[f"psnr_masked"].append(
                        compute_psnr(rgb_gt, rgb, visibility_mask).mean().item()
                    )
                    self.test_step_outputs[f"ssim_masked"].append(
                        compute_ssim(rgb_gt_masked, rgb_masked).mean().item()
                    )
                    self.test_step_outputs[f"lpips_masked"].append(
                        compute_lpips(rgb_gt_masked, rgb_masked).mean().item()
                    )
            else:
                if f"psnr" not in self.test_step_outputs:
                    self.test_step_outputs[f"psnr"] = []
                if f"ssim" not in self.test_step_outputs:
                    self.test_step_outputs[f"ssim"] = []
                if f"lpips" not in self.test_step_outputs:
                    self.test_step_outputs[f"lpips"] = []

                # Compute standard metrics
                self.test_step_outputs[f"psnr"].append(
                    compute_psnr(rgb_gt, rgb).mean().item()
                )
                self.test_step_outputs[f"ssim"].append(
                    compute_ssim(rgb_gt, rgb).mean().item()
                )
                self.test_step_outputs[f"lpips"].append(
                    compute_lpips(rgb_gt, rgb).mean().item()
                )

    def on_test_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        out_dir = self.test_cfg.output_path / name
        saved_scores = {}
        if self.test_cfg.compute_scores:
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.dump(out_dir / "benchmark.json")

            for metric_name, metric_scores in self.test_step_outputs.items():
                avg_scores = sum(metric_scores) / len(metric_scores)
                saved_scores[metric_name] = avg_scores
                print(metric_name, avg_scores)
                with (out_dir / f"scores_{metric_name}_all.json").open("w") as f:
                    json.dump(metric_scores, f)
                metric_scores.clear()

            for tag, times in self.benchmarker.execution_times.items():
                times = times[int(self.time_skip_steps_dict[tag]) :]
                saved_scores[tag] = [len(times), np.mean(times)]
                print(
                    f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call"
                )
                self.time_skip_steps_dict[tag] = 0

            with (out_dir / f"scores_all_avg.json").open("w") as f:
                json.dump(saved_scores, f)
            self.benchmarker.clear_history()
        else:
            self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
            self.benchmarker.dump_memory(
                self.test_cfg.output_path / name / "peak_memory.json"
            )
            self.benchmarker.summarize()

        # save video
        if self.test_cfg.save_video:
            scene = self.scene
            name = get_cfg()["wandb"]["name"]
            path = self.test_cfg.output_path / name
            save_video(
                [a for a in self.prob_image],
                path / scene / "video" / f"rgb.mp4",
                is_depth=False
            )
            save_video(
                [a for a in self.prob_depth],
                path / scene / "video" / f"depth.mp4",
                is_depth=True
            )
            if self.test_cfg.save_encoder_depth:
                save_video(
                    [a.squeeze(0) for a in self.prob_encoder_depths],
                    path / scene / "video" / f"depth_encoder.mp4",
                    is_depth=True
                )
            # lane shift video
            if self.test_cfg.lane_shift:
                save_video(
                    [a for a in self.prob_image_shift],
                    path / scene / "video" / f"rgb_shift.mp4",
                    is_depth=False
                )
            # lane rotate video
            if self.test_cfg.lane_rotate:
                save_video(
                    [a for a in self.prob_image_rotate],
                    path / scene / "video" / f"rgb_rotate.mp4",
                    is_depth=False
                )
                # save_video(
                #     [a for a in self.prob_depth_shift],
                #     path / scene / "video" / f"depth_shift_{scene}.mp4",
                #     is_depth=True
                # )


    # @rank_zero_only
    def validation_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        if self.global_rank == 0 and batch_idx == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {[a[:20] for a in batch['scene']]}; "
                # f"context = {batch['context']['index'].tolist()}"
            )
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1
        visualization_dump = {}
        encoder_output = self.encoder(
            batch["context"],
            self.global_step,
            visualization_dump=visualization_dump,
        )
        if isinstance(encoder_output, dict):
            pred_depth = encoder_output["depth"] # [B, V, H, W]
            if "depth" in batch["context"]:
                depth_gt = batch["context"]["depth"]  # [B, V, C, H, W]
            gaussians = encoder_output["gaussians"]
        output_softmax = self.decoder.forward(
            gaussians,
            batch["target"]["extrinsics"],
            batch["target"]["intrinsics"],
            repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
            repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
            (h, w),
        )
        rgb_softmax = output_softmax.color[0] # [B, V, C, H, W] -> [V, C, H, W] = [1, 3, H, W]
        context_id = batch["context"]["index"][0] # [B, V] -> [V] = [1]
        target_id = batch["target"]["index"][0] # [B, V] -> [V] = [1]
        # Get visibility mask (new tensor format)
        visibility_mask = None
        if 'visibility_masks' in batch and batch['visibility_masks'].numel() > 0:
            # visibility_masks shape: [B, num_contexts, num_targets, H, W]
            visibility_mask = batch['visibility_masks'][:, 0, 0] # [B, H, W] for single context and target view
        # Compute validation metrics.
        rgb_gt = batch["target"]["image"][0] # [B, V, C, H, W] -> [V, C, H, W] = [1, 3, H, W]
        # Apply visibility mask to images before computing metrics
        visibility_mask = rearrange(visibility_mask, 'b h w -> b 1 h w') # [B, H, W] -> [B, C, H, W]
        for tag, rgb in zip(("val",), (rgb_softmax,)):
            # Apply mask to both ground truth and prediction
            rgb_gt_masked = rgb_gt * visibility_mask
            rgb_masked = rgb * visibility_mask
            # Only compute metrics on visible pixels
            # For masked metrics, we'll reshape and only use visible pixels
            visible_pixels = visibility_mask.squeeze() > 0  # [H, W]
            if visible_pixels.sum() > 0:
                # Compute metrics on visible pixels only
                # For PSNR: compute MSE only on visible pixels
                psnr_masked = compute_psnr(rgb_gt, rgb, visibility_mask).mean()
                self.log(f"val/psnr_{tag}_masked", psnr_masked)
                # For SSIM and LPIPS, we still need the full images but masked
                ssim = compute_ssim(rgb_gt_masked, rgb_masked).mean()
                self.log(f"val/ssim_{tag}", ssim)
                lpips = compute_lpips(rgb_gt_masked, rgb_masked).mean() 
                self.log(f"val/lpips_{tag}", lpips)
            else:
                # If no visible pixels, log NaN or zero
                self.log(f"val/psnr_{tag}", float('nan'))
                self.log(f"val/ssim_{tag}", float('nan'))
                self.log(f"val/lpips_{tag}", float('nan'))
            # # Also log unmasked metrics for comparison
            # psnr = compute_psnr(rgb_gt, rgb).mean() # self.log(f"val/psnr_{tag}", psnr)

            # # Also log unmasked metrics for comparison
            # psnr = compute_psnr(rgb_gt, rgb).mean() # self.log(f"val/psnr_{tag}", psnr)
            # lpips = compute_lpips(rgb_gt, rgb).mean() # self.log(f"val/lpips_{tag}", lpips)
            # ssim = compute_ssim(rgb_gt, rgb).mean() # self.log(f"val/ssim_{tag}", ssim)
        if batch_idx % self.train_cfg.validate_log_imgs_every_n_batches == 0:
            # Construct comparison image.
            context_img = batch["context"]["image"][0] # [B, V, C, H, W] -> [V, C, H, W] = [1, 3, H, W]
            # context_img_depth = vis_depth_map(pred_depth) # [B, V, C, H, W] = [1, 1, 3, H, W]
            rgb_gt_masked = rgb_gt * visibility_mask
            rgb_softmax_masked = rgb_softmax * visibility_mask
            # Create a 3-channel visualization of the mask for display
            # mask_vis = visibility_mask.squeeze().unsqueeze(0).repeat(3, 1, 1)  # [3, H, W]
            comparison = hcat(
                add_label(vcat(*context_img), "Context"),
                # add_label(vcat(*rgb_gt), "Target (GT)"),
                add_label(vcat(*rgb_gt_masked), "Target (GT Masked)"),
                add_label(vcat(*rgb_softmax), "Target (Pred)"),
                # add_label(vcat(mask_vis), "Visibility Mask"),
                # add_label(vcat(*rgb_softmax_masked), "Target (Pred Masked)"),
            )
            self.logger.log_image(
                "comparison",
                [prep_image(add_border(comparison))],
                # step=self.global_step,
                caption=batch["scene"],
            )
            if self.train_cfg.validate_log_projections:
                # Render projections and construct projection image.
                projections = hcat(*render_projections(gaussians, 256, extra_label="(Softmax)",)[0])
                self.logger.log_image(
                    "projection",
                    [prep_image(add_border(projections))],
                    step=self.global_step,
                )
            if self.train_cfg.validate_log_cameras:
                # Draw cameras.
                cameras = hcat(*render_cameras(batch, 256))
                self.logger.log_image(
                    "cameras", 
                    [prep_image(add_border(cameras))], 
                    step=self.global_step
                )
            if self.encoder_visualizer is not None:
                for k, image in self.encoder_visualizer.visualize(batch["context"], self.global_step).items():
                    self.logger.log_image(k, [prep_image(image)], step=self.global_step)

        if self.train_cfg.validate_log_videos_every_n_batches > 0 and batch_idx % self.train_cfg.validate_log_videos_every_n_batches == 0:
            # Run video validation step.
            self.render_video_shift(batch)
            self.render_video_context2target(batch)
            self.render_video_interpolation(batch)
            self.render_video_wobble(batch)
            if self.train_cfg.extended_visualization:
                self.render_video_interpolation_exaggerated(batch)

    @rank_zero_only
    def render_video_shift(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            # Use the first shift step value for video generation
            shift_step = self.test_cfg.lane_shift_step[0] if self.test_cfg.lane_shift_step else 1.0
            extrinsics = generate_shift(
                batch["context"]["extrinsics"][:, 0],
                t,
                shift_step
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "shift", num_frames=60)

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                batch["context"]["extrinsics"][:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "wobble", num_frames=60)

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v < 2:
            return

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                batch["context"]["extrinsics"][0, -1],
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                batch["context"]["intrinsics"][0, -1],
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "rgb")

    # ============= 

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
    ) -> None:
        # Render probabilistic estimate of scene.
        encoder_output = self.encoder(batch["context"], self.global_step, False)
        # encoder_output = self.encoder(batch["context"], self.global_step, True)
        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)
        b, v, _, h, w = batch["context"]["image"].shape
        # TODO: Interpolate near and far planes?
        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output_prob = self.decoder.forward(
            encoder_output["gaussians"], extrinsics, intrinsics, near, far, (h, w), "depth"
        )
        color = output_prob.color[0].clone()
        depth = output_prob.depth[0].clone()
        images_prob = [
            vcat(rgb, depth)
            for rgb, depth in zip(color, vis_depth_map(depth))
        ]
        if self.test_cfg.novel_view_video_with_pcd:
            xy_ray, _ = sample_image_grid((h, w), batch["context"]["depth"].device)
            xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy") # [338688, 1, 2]
            xy_ray = rearrange(xy_ray, "r s xy -> () () r s xy")  # [1, 1, 338688, 1, 2]
            # Use the trajectory extrinsics and intrinsics for the first frame to generate point cloud
            origins, directions = get_world_rays(rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"), batch["context"]["extrinsics"], batch["context"]["intrinsics"])
            means = origins + directions * rearrange(encoder_output["depth"], "b v h w -> b v (h w) () ()")[..., None]

            # Create point cloud from depth-rendered points with spherical Gaussians
            xyzs = rearrange(means, "b v r srf spp xyz -> b (v r srf spp) xyz").float()
            
            # Get RGB colors from rendered images, reshape to match points
            rgb_colors = rearrange(batch["context"]["image"], "b v c h w -> 1 (b v h w) c").float()  # [1, B*V*H*W, 3]
            
            # Create spherical Gaussians (point cloud representation)
            num_points = xyzs.shape[1]
            device = xyzs.device
            
            # Set small uniform scales for spherical appearance
            scales = torch.full((b, num_points, 3), 0.002, device=device, dtype=torch.float32)
            
            # Identity rotations (no rotation)
            rotations = torch.zeros((b, num_points, 4), device=device, dtype=torch.float32)
            rotations[..., 0] = 1.0  # w component = 1 for identity quaternion
            
            # High opacity for all points
            opacities = torch.full((b, num_points), 0.9, device=device, dtype=torch.float32)
            
            B, V, _, _  = intrinsics.shape
            test_intr_normalized = intrinsics.float()
            test_intr = test_intr_normalized.clone()
            test_intr[:, :, 0] = test_intr_normalized[:, :, 0] * w
            test_intr[:, :, 1] = test_intr_normalized[:, :, 1] * h
            rendering, alpha, _ = rasterization(
                xyzs, rotations, scales, opacities, rgb_colors,
                extrinsics.float().inverse(), test_intr, w, h, 
                render_mode="RGB+D", 
                packed=False,
                near_plane=1e-10,
                backgrounds=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(B, V, 1).to(device),
                rasterize_mode='classic',
            )  # [B, V, H, W, 4], [B, V, H, W]

            # Extract RGB and depth from point cloud rendering
            point_cloud_rgb, point_cloud_depth = torch.split(rendering, [3, 1], dim=-1)
            point_cloud_rgb = point_cloud_rgb.clamp(0.0, 1.0)
            point_cloud_rgb = point_cloud_rgb.permute(0, 1, 4, 2, 3)
            point_cloud_depth = point_cloud_depth.squeeze(-1)
            # Create images from point cloud rendering
            images_point_cloud = [
                vcat(rgb, vis_depth_map(depth))
                for rgb, depth in zip(point_cloud_rgb[0], point_cloud_depth[0])
            ]

            images = [
                add_border(
                    hcat(
                        add_label(image_prob, "FFGS"),
                        add_label(image_pc, "Depth Point Cloud"),
                    )
                )
                for image_prob, image_pc in zip(images_prob, images_point_cloud)
            ]
        else:
            images = images_prob

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
                
        if get_cfg()['mode'] == "test":
            # In test mode, directly save video without using wandb
            video = rearrange(video, "frame c h w -> frame h w c")
            clip = mpy.ImageSequenceClip(list(video), fps=12)
            dir_name = get_cfg()["wandb"]["name"]
            out_dir = self.test_cfg.output_path / dir_name / self.scene / "video" / name
            out_dir.mkdir(exist_ok=True, parents=True)
            image_name = batch["context"]["image_name"][0][0]
            image_name = image_name.split("/")[-1].split(".")[0]
            clip.write_videofile(
                str(out_dir / f"{image_name}.mp4"), logger=None
            )
        else:
            # Since the PyTorch Lightning doesn't support video logging, log to wandb directly.
            visualizations = {
                f"video/{name}": wandb.Video(video[None], fps=12, format="mp4")
            }
            try:
                wandb.log(visualizations)
            except Exception:
                assert isinstance(self.logger, LocalLogger)
                for key, value in visualizations.items():
                    tensor = value._prepare_video(value.data)
                    clip = mpy.ImageSequenceClip(list(tensor), fps=12)
                    dir = LOG_PATH / key
                    dir.mkdir(exist_ok=True, parents=True)
                    clip.write_videofile(
                        str(dir / f"{self.global_step:0>6}.mp4"), logger=None
                    )

    @rank_zero_only
    def render_video_context2target(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                batch["target"]["extrinsics"][0, 0],
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                batch["target"]["intrinsics"][0, 0],
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "c2t")

    @rank_zero_only
    def render_video_interpolation_exaggerated(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
        )

    def configure_optimizers(self):
        # optimizer = optim.Adam(self.parameters(), lr=self.optimizer_cfg.lr)
        # if self.optimizer_cfg.cosine_lr:
        #     warm_up = torch.optim.lr_scheduler.OneCycleLR(
        #                     optimizer, self.optimizer_cfg.lr,
        #                     self.trainer.max_steps + 10,
        #                     pct_start=0.01,
        #                     cycle_momentum=False,
        #                     anneal_strategy='cos',
        #                 )
        # else:
        #     warm_up_steps = self.optimizer_cfg.warm_up_steps
        #     warm_up = torch.optim.lr_scheduler.LinearLR(
        #         optimizer,
        #         1 / warm_up_steps,
        #         1,
        #         total_iters=warm_up_steps,
        # )
        # return {
        #     "optimizer": optimizer,
        #     "lr_scheduler": {
        #         "scheduler": warm_up,
        #         "interval": "step",
        #         "frequency": 1,
        #     },
        # }
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.optimizer_cfg.lr,
            weight_decay=self.optimizer_cfg.weight_decay,
        )

        # scheduler = torch.optim.lr_scheduler.OneCycleLR(
        #     optimizer,
        #     self.optimizer_cfg.lr,
        #     self.trainer.max_steps + 10,
        #     pct_start=0.01,
        #     cycle_momentum=False,
        #     anneal_strategy="cos",
        # )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=self.optimizer_cfg.T_0,
            T_mult=self.optimizer_cfg.T_mult,
            eta_min=self.optimizer_cfg.lr * 0.01,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    #  =========== final


    def generate_lane_shift_results(self, batch, batch_idx=None, save_images=True, save_video=True):
        """
        Generate lane shift and rotate results for a given batch, and save images and video if requested.
        Now supports multiple lane_shift_step and lane_rotate_step with separate folders for each transformation.
        """
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1
        encoder_output = self.encoder(
            batch["context"],
            self.global_step,
            deterministic=False,
        )
        (scene,) = batch["scene"]
        self.scene = scene
        path = self.test_cfg.output_path
        h_start, h_end = (self.crop_h[0], h - self.crop_h[1]) if self.crop_h is not None else (0, h)
        w_start, w_end = (self.crop_w[0], w - self.crop_w[1]) if self.crop_w is not None else (0, w)
        all_results = []
        # Process lane shift
        if self.test_cfg.lane_shift:
            for shift in self.test_cfg.lane_shift_step:
                if shift == 0:
                    continue
                # Initialize shift-specific image list if not exists
                if shift not in self.prob_image_shift_dict:
                    self.prob_image_shift_dict[shift] = []
                tf = torch.eye(4, dtype=torch.float32, device=batch["target"]["image"].device)
                tf = tf.broadcast_to((b, v, 4, 4)).clone()
                # Use intelligent lane shift direction calculation
                # Since decoder applies: extrinsics @ shift_trans, we need shift_trans to be in camera coordinates
                # The lane_shift_direction is already in camera/ego coordinates, so we use it directly
                shift_direction = torch.tensor(batch["lane_shift_direction"], dtype=torch.float32, device=batch["target"]["image"].device) # This is in camera/ego coordinates
                ego_pose = batch["target"]["ego_cam_pose"][0][0]
                cam_to_egos = torch.linalg.inv(ego_pose) @ batch["target"]["extrinsics"]
                ego_pose[:3, 3] += shift_direction * shift
                c2w = ego_pose @ cam_to_egos
                # # Apply the shift in camera coordinates (this will be transformed by extrinsics @ shift_trans)
                # shift_vector = torch.tensor(shift_direction, dtype=torch.float32, device=batch["target"]["image"].device) * shift
                # tf[..., :3, 3] += shift_vector
                output_shift = self.decoder.forward(
                    encoder_output["gaussians"],
                    c2w,
                    batch["target"]["intrinsics"],
                    repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                    repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                    (h, w),
                    # depth_mode="depth", # did not implement depth shift yet
                    shift_trans=tf,
                    trans_type="shift"
                )
                images_prob_shift = output_shift.color[0].clone()
                # Extract mask if available
                shift_mask = None
                if output_shift.mask is not None:
                    shift_mask = output_shift.mask[0].clone()
                # Create shift-specific folder structure
                shift_folder = path / f"{scene:0>3}" / f"shift_{shift}"
                if save_images and self.test_cfg.save_image:
                    for index, color in zip(batch["target"]["index"][0], images_prob_shift):
                        filename = f"pred_shift/{batch_idx:0>6}_{index}.png"
                        save_image(color, shift_folder / filename)
                    # Save mask if available
                    if shift_mask is not None:
                        for index, mask in zip(batch["target"]["index"][0], shift_mask):
                            mask_img = mask.float()
                            mask_filename = f"mask_shift/{batch_idx:0>6}_{index}.png"
                            save_image(mask_img.unsqueeze(0).repeat(3, 1, 1), shift_folder / mask_filename)
                # Store images for video generation (per shift)
                for prob_i in images_prob_shift:
                    self.prob_image_shift_dict[shift].append(prob_i)
                    self.prob_image_shift.append(prob_i)  # Keep for backward compatibility
                all_results.append({
                    "scene": batch["scene"][0],
                    "type": "shift",
                    "value": shift,
                })
        # Process lane rotate
        if self.test_cfg.lane_rotate:
            for rotate_angle in self.test_cfg.lane_rotate_step:
                if rotate_angle == 0:
                    continue
                # Initialize rotate-specific image list if not exists
                if rotate_angle not in self.prob_image_rotate_dict:
                    self.prob_image_rotate_dict[rotate_angle] = []
                # Create rotation transformation matrix around Z-axis
                # Convert angle from degrees to radians
                rotate_rad = np.radians(rotate_angle)
                c, s = np.cos(rotate_rad), np.sin(rotate_rad)
                # Create rotation transformation matrix
                tf_rotate = torch.eye(4, dtype=torch.float32, device=batch["target"]["image"].device)
                tf_rotate = tf_rotate.broadcast_to((b, v, 4, 4)).clone()
                tf_rotate[..., 0, 0] = c
                tf_rotate[..., 0, 1] = -s
                tf_rotate[..., 1, 0] = s
                tf_rotate[..., 1, 1] = c
                output_rotate = self.decoder.forward(
                    encoder_output["gaussians"],
                    batch["target"]["extrinsics"],
                    batch["target"]["intrinsics"],
                    repeat(batch["context"]["near"].min(), "-> b v", b=b, v=v),
                    repeat(batch["context"]["far"].max(), "-> b v", b=b, v=v),
                    (h, w),
                    # depth_mode="depth", # did not implement depth rotate yet
                    shift_trans=tf_rotate,
                    trans_type="rotate"
                )
                images_prob_rotate = output_rotate.color[0].clone()

                # Extract mask if available
                rotate_mask = None
                if output_rotate.mask is not None:
                    rotate_mask = output_rotate.mask[0].clone()

                # Create rotate-specific folder structure
                rotate_folder = path / f"{scene:0>3}" / f"rotate_{rotate_angle}"
                
                if save_images and self.test_cfg.save_image:
                    for index, color in zip(batch["target"]["index"][0], images_prob_rotate):
                        filename = f"pred_rotate/{batch_idx:0>6}_{index}.png"
                        save_image(color, rotate_folder / filename)
                    # Save mask if available
                    if rotate_mask is not None:
                        for index, mask in zip(batch["target"]["index"][0], rotate_mask):
                            mask_img = mask.float()
                            mask_filename = f"mask_rotate/{batch_idx:0>6}_{index}.png"
                            save_image(mask_img.unsqueeze(0).repeat(3, 1, 1), rotate_folder / mask_filename)

                # Store images for video generation (per rotation)
                for prob_i in images_prob_rotate:
                    self.prob_image_rotate_dict[rotate_angle].append(prob_i)
                    self.prob_image_rotate.append(prob_i)  # Keep for backward compatibility

                all_results.append({
                    "scene": batch["scene"][0],
                    "type": "rotate",
                    "value": rotate_angle,
                })

        return all_results

