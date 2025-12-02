from functools import cache

import torch
from einops import reduce
from jaxtyping import Float
from lpips import LPIPS
from skimage.metrics import structural_similarity
from torch import Tensor


@torch.no_grad()
def compute_psnr(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    mask: Float[Tensor, "batch 1 height width"] = None,
) -> Float[Tensor, " batch"]:
    ground_truth = ground_truth.clip(min=0, max=1)
    predicted = predicted.clip(min=0, max=1)
    
    if mask is not None:
        # Compute MSE only on visible pixels (without pre-masking the images)
        mse_list = []
        for b in range(ground_truth.shape[0]):
            visible_pixels = mask[b, 0] > 0  # [H, W]
            if visible_pixels.sum() > 0:  # Ensure there are visible pixels
                # Extract visible pixels directly from original images
                gt_vis = ground_truth[b, :, visible_pixels]  # [C, N_visible]
                pred_vis = predicted[b, :, visible_pixels]   # [C, N_visible]
                mse_vis = ((gt_vis - pred_vis) ** 2).mean()
                mse_list.append(mse_vis)
            else:
                # If no visible pixels, return a default value (or could be NaN)
                mse_list.append(torch.tensor(0.0, device=ground_truth.device))
        mse = torch.stack(mse_list)
    else:
        mse = reduce((ground_truth - predicted) ** 2, "b c h w -> b", "mean")
    
    return -10 * mse.log10()


@cache
def get_lpips(device: torch.device) -> LPIPS:
    return LPIPS(net="vgg").to(device)


@torch.no_grad()
def compute_lpips(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
) -> Float[Tensor, " batch"]:
    value = get_lpips(predicted.device).forward(ground_truth, predicted, normalize=True)
    return value[:, 0, 0, 0]


@torch.no_grad()
def compute_ssim(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
) -> Float[Tensor, " batch"]:
    ssim = [
        structural_similarity(
            gt.detach().cpu().numpy(),
            hat.detach().cpu().numpy(),
            win_size=11,
            gaussian_weights=True,
            channel_axis=0,
            data_range=1.0,
        )
        for gt, hat in zip(ground_truth, predicted)
    ]
    return torch.tensor(ssim, dtype=predicted.dtype, device=predicted.device)


