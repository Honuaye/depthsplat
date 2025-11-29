from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from src.dataset.types import BatchedExample
from src.model.decoder.decoder import DecoderOutput
from src.model.types import Gaussians
from src.loss import Loss


@dataclass
class LossMseCfg:
    weight: float


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: Float[Tensor, "batch view c h w"],
        gt: Float[Tensor, "batch view c h w"],
        gaussians: Gaussians,
        global_step: int,
        mask: None | Float[Tensor, "batch view 1 h w"] = None,
        depth: None | Float[Tensor, "batch view h w"] = None
    ) -> Float[Tensor, ""]:
        if mask is not None:
            # Calculate squared error for all pixels first.
            error_sq = (prediction - gt) ** 2  # [batch, view, c, h, w]

            # Apply the mask to the squared error.
            masked_error_sq = error_sq * mask  # [batch, view, c, h, w]

            # Calculate the mean only over the visible pixels.
            # Sum over spatial dimensions (h, w) and channel dimension (c)
            masked_error_sum = masked_error_sq.sum(dim=(2, 3, 4))  # [batch, view]
            
            # Count visible pixels per batch and view
            num_visible_pixels = mask.sum(dim=(2, 3, 4))  # [batch, view]
            
            # Calculate MSE for each batch and view, then take mean
            # Add epsilon to avoid division by zero
            mse_per_sample = masked_error_sum / (num_visible_pixels * prediction.shape[2] + 1e-8)
            loss = mse_per_sample.mean()

            return self.cfg.weight * loss
        else:
            delta = prediction - gt
            return self.cfg.weight * (delta**2).mean()



if __name__ == "__main__":
    loss_mse = LossMse(LossMseCfgWrapper(mse=LossMseCfg(weight=1.0)))
    
    import math
    from einops import rearrange
    from src.evaluation.metrics import compute_psnr

    # Example 5D tensors: [batch, view, channel, height, width]
    img_1 = Tensor([[[[[0.5, 0.6], [0.7, 0.8]],
                      [[0.1, 0.2], [0.3, 0.4]],
                      [[0.9, 0.8], [0.7, 0.6]]]]])      # shape: [batch, view, c=3, h=2, w=2]
    img_2 = Tensor([[[[[0.345, 0.23], [0.1234, 0.831245]],
                      [[0.11, 0.22], [0.33, 0.44]],
                      [[0.91, 0.82], [0.73, 0.64]]]]])  # shape: [batch, view, c=3, h=2, w=2]

    mask = Tensor([[[[[1, 0], [1, 1]]]]])  # shape: [1, 1, 1, 2, 2]

    psnr = compute_psnr(
        rearrange(img_1, "b v c h w -> (b v) c h w"), 
        rearrange(img_2, "b v c h w -> (b v) c h w"), 
        rearrange(mask, "b v 1 h w -> (b v) 1 h w")
    )

    print(f"PSNR: {psnr}")

    # mse
    global_step = 0
    loss_value = loss_mse.forward(img_1, img_2, None, global_step, mask=mask)
    psnr_from_mse = 10 * math.log10(1 / loss_value.item())
    print(f"PSNR from MSE: {psnr_from_mse}")

