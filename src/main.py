import os
from pathlib import Path
import warnings

import sys
import hydra
import torch
import wandb
import numpy as np
from tqdm import tqdm
from colorama import Fore
from jaxtyping import install_import_hook
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers.wandb import WandbLogger

sys.path.append('src/model/encoder/mast3r')
sys.path.append('src/model/encoder/mast3r/dust3r')
# Configure beartype and jaxtyping.
# with install_import_hook(
#     ("src",),
#     ("beartype", "beartype"),
# ):
from src.config import load_typed_root_config
from src.dataset.data_module import DataModule
from src.global_cfg import set_cfg
from src.loss import get_losses
from src.misc.LocalLogger import LocalLogger
from src.misc.step_tracker import StepTracker
from src.misc.wandb_tools import update_checkpoint_path
from src.misc.resume_ckpt import find_latest_ckpt
from src.model.decoder import get_decoder
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"

def get_lane_shift_direction_waymo(ego_frame_poses, frame, last_valid_motion_2d=None):
    """
    Calculate lane shift direction based on vehicle motion history.
    If stationary, uses the last valid motion direction before stopping.
    If always stationary, defaults to x-axis.
    
    Args:
        ego_frame_poses: Vehicle historical pose sequence.
        frame: Current frame index.
        last_valid_motion_2d: The last valid motion vector from previous frames.
    Returns:
        A tuple containing:
        - direction: Lane shift direction vector (3,).
        - last_valid_motion_2d: The last valid motion vector to be used in next frame.
    """
    assert frame >= 0 and frame < len(ego_frame_poses), f"Frame {frame} out of range [0, {len(ego_frame_poses)})"
    
    STATIONARY_THRESHOLD = 0.05
    
    # Step 1: Get current motion
    motion = None
    if frame > 0:
        motion = ego_frame_poses[frame][:3, 3] - ego_frame_poses[frame - 1][:3, 3]
    elif len(ego_frame_poses) > 1: # frame is 0
        motion = ego_frame_poses[1][:3, 3] - ego_frame_poses[0][:3, 3]

    # Step 2: Check if current motion is significant
    current_motion_2d = None
    if motion is not None:
        motion_2d = motion[:2]
        if np.linalg.norm(motion_2d) > STATIONARY_THRESHOLD:
            current_motion_2d = motion_2d / np.linalg.norm(motion_2d)

    # Step 3: Determine the motion direction to use
    if current_motion_2d is not None:
        # Currently moving, use current motion and update last_valid_motion_2d
        final_motion_2d = current_motion_2d
        last_valid_motion_2d = current_motion_2d.copy()
    else:
        # Currently stationary, use last valid motion if available
        if last_valid_motion_2d is not None:
            final_motion_2d = last_valid_motion_2d
        else:
            # Always stationary, default to x-axis
            final_motion_2d = np.array([1.0, 0.0])
            last_valid_motion_2d = final_motion_2d.copy()

    # Step 4: Calculate perpendicular direction (lane shift)
    direction = np.array([final_motion_2d[1], -final_motion_2d[0], 0])
    
    return direction, last_valid_motion_2d


#  split 1 ============
#  split 1 ============
#  split 1 ============
#  split 1 ============

def generate_novel_view_results(model_wrapper: ModelWrapper, data_module, checkpoint_path):
    """Generate novel view (lane shift and rotate) results."""
    import torch
    
    if checkpoint_path:
        print(cyan(f"Loading checkpoint from {checkpoint_path}"))
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model_wrapper.load_state_dict(checkpoint['state_dict'])
    
    if torch.cuda.is_available():
        model_wrapper = model_wrapper.cuda()
    
    model_wrapper.eval()
    data_module.setup("test")
    test_dataloader = data_module.test_dataloader()
        
    # model_wrapper.prob_image_shift = []
    # model_wrapper.prob_image_shift_dict = {}
    last_valid_motion_2d = None

    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(test_dataloader), desc="Generating lane shift and rotate results", total=len(test_dataloader)):
            # Move batch to device (same as model)
            if torch.cuda.is_available():
                def move_to_device(obj):
                    if isinstance(obj, dict):
                        return {k: move_to_device(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [move_to_device(v) for v in obj]
                    elif torch.is_tensor(obj):
                        return obj.cuda()
                    else:
                        return obj
                
                batch = move_to_device(batch)
            
            # Generate lane shift results
            direction, last_valid_motion_2d = get_lane_shift_direction_waymo(
                test_dataloader.dataset.all_ego_frame_poses[int(batch['scene'][0])], 
                batch_idx,
                last_valid_motion_2d
            )
            batch['lane_shift_direction'] = direction

            results = model_wrapper.generate_lane_shift_results(
                batch, 
                batch_idx=batch_idx, 
            )
            
    # Generate videos for each transformation separately
    if model_wrapper.test_cfg.save_video:
        from src.misc.image_io import save_video
        from src.global_cfg import get_cfg
        
        scene = model_wrapper.scene
        path = model_wrapper.test_cfg.output_path
        
        # Generate video for each shift value
        if model_wrapper.prob_image_shift_dict:
            for shift, images in model_wrapper.prob_image_shift_dict.items():
                if images:  # Only create video if there are images
                    shift_folder = path / f"{scene:0>3}" / f"shift_{shift}"
                    video_path = shift_folder / "video" / f"rgb_shift_{shift}_{scene}.mp4"
                    save_video(
                        images,
                        video_path,
                        is_depth=False
                    )
                    print(cyan(f"Saved lane shift video for shift {shift}: {video_path}"))
        
        # Generate video for each rotate value
        if model_wrapper.prob_image_rotate_dict:
            for rotate_angle, images in model_wrapper.prob_image_rotate_dict.items():
                if images:  # Only create video if there are images
                    rotate_folder = path / f"{scene:0>3}" / f"rotate_{rotate_angle}"
                    video_path = rotate_folder / "video" / f"rgb_rotate_{rotate_angle}_{scene}.mp4"
                    save_video(
                        images,
                        video_path,
                        is_depth=False
                    )
                    print(cyan(f"Saved lane rotate video for angle {rotate_angle}: {video_path}"))
    
    print(cyan("Novel view generation completed!"))


#  split 2 ============
#  split 2 ============

#  split 2 ============
#  split 2 ============
@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def train(cfg_dict: DictConfig):
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    if cfg_dict.output_dir is None:
        output_dir = Path(
            hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
        )
    else:  # for resuming
        output_dir = Path(cfg_dict.output_dir)
        os.makedirs(output_dir, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))
    latest_run = output_dir.parents[1] / "latest-run"
    os.system(f"rm {latest_run}")
    os.system(f"ln -s {output_dir} {latest_run}")

    # Set up logging with wandb.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled" and cfg.mode == "train":
        os.environ["WANDB_BASE_URL"] = "https://api.bandw.top"
        wandb_extra_kwargs = {}
        if cfg_dict.wandb.id is not None:
            wandb_extra_kwargs.update({'id': cfg_dict.wandb.id,
                                       'resume': "must"})
        logger = WandbLogger(
            entity=cfg_dict.wandb.entity,
            project=cfg_dict.wandb.project,
            mode=cfg_dict.wandb.mode,
            name=f"{cfg_dict.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
            tags=cfg_dict.wandb.get("tags", None),
            log_model=False,
            save_dir=output_dir,
            config=OmegaConf.to_container(cfg_dict),
            **wandb_extra_kwargs,
        )
        callbacks.append(LearningRateMonitor("step", True))

        # On rank != 0, wandb.run is None.
        if wandb.run is not None:
            wandb.run.log_code("src")
    else:
        logger = LocalLogger()

    if cfg.checkpointing.every_n_epochs is not None:
        cfg.checkpointing.every_n_train_steps = None

    # Set up checkpointing.
    callbacks.append(
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            every_n_epochs=cfg.checkpointing.every_n_epochs,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",  # save the lastest k ckpt, can do offline test later
        )
    )
    for cb in callbacks:
        cb.CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    if cfg.checkpointing.resume:
        if not os.path.exists(output_dir / 'checkpoints'):
            checkpoint_path = None
        else:
            checkpoint_path = find_latest_ckpt(output_dir / 'checkpoints')
            print(f'resume from {checkpoint_path}')
    else:
        checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # This allows the current step to be shared with the data loader processes.
    step_tracker = StepTracker()

    trainer = Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator="gpu",
        logger=logger,
        devices="auto",
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        # max_steps=cfg.trainer.max_steps,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        # num_nodes=cfg.trainer.num_nodes,
        # DEBUG
        # limit_train_batches=0.1,
        # limit_val_batches=0.1,
        # limit_test_batches=0.1
    )
    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.mode, cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker
    )
    
    assert cfg.dataset.split_file != '' and cfg.dataset.split_file is not None, "Using dataset.split_file=xxxx to specify the split file."
    split_file_str = str(cfg.dataset.split_file)
    if split_file_str.endswith('val_all.txt') or split_file_str.endswith('val_all_byd.txt'):
        cfg.dataset.data_path = os.path.join(cfg.dataset.data_path, 'validation')
        cfg.test.output_path = Path(cfg.test.output_path) / 'validation'
    elif split_file_str.endswith('train_all.txt'):
        cfg.dataset.data_path = os.path.join(cfg.dataset.data_path, 'training')
        cfg.test.output_path = Path(cfg.test.output_path) / 'training'

    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        global_rank=trainer.global_rank,
    )

    if cfg.mode == "train":
        print("train:", len(data_module.train_dataloader()))
        print("val:", len(data_module.val_dataloader()))
        print("test:", len(data_module.test_dataloader()))


    if cfg.mode == "train":
        trainer.fit(model_wrapper, datamodule=data_module, ckpt_path=checkpoint_path)
    elif cfg.mode == "novel_view":
        # Generate novel view (lane shift) results
        generate_novel_view_results(model_wrapper, data_module, checkpoint_path)
    else:
        # load full model
        if cfg.checkpointing.pretrained_model is not None:
            pretrained_model = torch.load(cfg.checkpointing.pretrained_model, map_location='cpu')
            if 'state_dict' in pretrained_model:
                pretrained_model = pretrained_model['state_dict']

            model_wrapper.load_state_dict(pretrained_model, strict=False)
            print(cyan(f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}"))
        
        if checkpoint_path is not None:
            checkpoint_parent_parent = checkpoint_path.parent.parent
            checkpoint_name = checkpoint_path.name.split('.')[0]
            print(cyan(f"Test save directory: {checkpoint_parent_parent}/test/{checkpoint_name}"))
            model_wrapper.test_cfg.output_path = checkpoint_parent_parent / "test" / checkpoint_name

        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()


#  split 3 ============
#  split 3 ============

