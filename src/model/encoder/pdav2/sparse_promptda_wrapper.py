import os
from typing import List
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from .sparse_promptda.dpt import DPTHead
from .warp_func import WarpMedian
from .sparse_promptda.prompt_models import GeneralPromptModel

EPS = 1e-6

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384], 'layer_idxs': [2, 5, 8, 11]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768], 'layer_idxs': [2, 5, 8, 11]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024], 'layer_idxs': [4, 11, 17, 23]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536], 'layer_idxs': [9, 19, 29, 39]}
}


acc_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


class SparsePromptDA(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.model_config = model_configs['vitl']
        self.patch_size = 14  # Default patch size for ViT models

        # backbone
        self.pretrained = torch.hub.load(
            "src/model/encoder/pdav2/sparse_promptda/torchhub/facebookresearch_dinov2_main",
            f"dinov2_vitl14",
            pretrained=False,
            source="local",
        )
        self.dim = self.pretrained.blocks[0].attn.qkv.in_features

        if os.path.exists(self.config.dino_checkpoint):
            pretrained_model = torch.load(self.config.dino_checkpoint, map_location="cpu")
            print(f"Loading DINO checkpoint from {self.config.dino_checkpoint}")
        else:
            print("No checkpoint found")
            print("Trying:  wget https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth")
            raise ValueError("No checkpoint found")
        self.pretrained.load_state_dict(pretrained_model, strict=True)

        # prompt
        self.prompt_model = GeneralPromptModel(prompt_stage=[3])

        # head
        self.depth_head = DPTHead(
            nclass=1,
            in_channels=self.dim,
            features=self.model_config["features"],
            out_channels=self.model_config["out_channels"],
        )

        # simplified warp function
        self.warp_func = WarpMedian()

        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Load pretrained model and checkpoint
        # self._load_pretrain(config)
        self._load_checkpoint(config)
        
        # Freeze weights based on config
        self._freeze_weights(config)

    def _load_checkpoint(self, config):
        if config.get("ckpt_path", None) is None:
            return
        if os.path.exists(config.ckpt_path):
            print(f"Loading checkpoint from {config.ckpt_path}")
            checkpoint = torch.load(config.ckpt_path, map_location="cpu")
            self.load_state_dict({k[9:]: v for k, v in checkpoint["state_dict"].items()})
        else:
            print(f"Checkpoint {config.ckpt_path} not found")

    def _freeze_weights(self, config):
        """Freeze weights based on configuration"""
        # Freeze DINO backbone if specified
        if config.freeze_dino:
            print("Freezing DINO backbone weights")
            for param in self.pretrained.parameters():
                param.requires_grad = False
        
        # Freeze PDA (prompt model and depth head) if specified
        if config.freeze_pda:
            print("Freezing PDA weights (prompt model and depth head)")
            for param in self.prompt_model.parameters():
                param.requires_grad = False
            for param in self.depth_head.parameters():
                param.requires_grad = False

    def forward_test(self, batch, return_features=False):
        prompt_disparity = batch["prompt_disparity"]
        prompt_mask = batch["prompt_mask"]
        ground_truth = batch["disparity"]
        ground_truth_mask = batch["disparity_mask"]
        prompt_disparity_warped, prompt_mask_warped, reference_meta = self.warp_func.warp(
            depth=prompt_disparity,
            prompt_depth=prompt_disparity,
            prompt_mask=prompt_mask,
            ground_truth=ground_truth,
            ground_truth_mask=ground_truth_mask,
            reference_meta=None
        )
        disparity, features_dino, features_depth = self.forward(
            batch["image"],
            prompt_disparity=prompt_disparity_warped,
            prompt_mask=prompt_mask_warped,
        )
        disparity = self.warp_func.unwarp(
            disparity,
            reference_meta=reference_meta
        )
        depth = 1.0 / torch.clamp(disparity, min=5e-3)
        if return_features:
            return {
                "depth": depth,
                "disparity": disparity,
                "features_dino": features_dino,
                "features_depth": features_depth
            }
        else:
            return {
                "depth": depth,
                "disparity": disparity
            }

    def forward(self, x, prompt_disparity, prompt_mask):
        x = (x - self._mean) / self._std
        h, w = x.shape[-2:] # 504, 672
        with torch.autocast("cuda", enabled=True, dtype=acc_dtype):
            features = self.pretrained.get_intermediate_layers(
                x,
                self.model_config["layer_idxs"],
                return_class_token=True,
            )
        features = [list(feature) for feature in features]
        patch_h, patch_w = h // self.patch_size, w // self.patch_size

        features_dino = [feature[0] for feature in features]
        for i in range(len(features_dino)):
            features_dino[i] = (
                features_dino[i]
                .reshape(x.shape[0], patch_h, patch_w, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
            ) # (1, 1024, 36, 48)

        features = self.prompt_model(features, prompt_disparity, prompt_mask, patch_h, patch_w)        
        disparity, feature_depth = self.depth_head(features, patch_h, patch_w, prompt_disparity, prompt_mask)
        return disparity, features_dino, feature_depth



