import torch
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor

from src.dataset.types import BatchedExample
from src.misc.nn_module_tools import convert_to_buffer
from src.model.decoder.decoder import DecoderOutput
from src.model.types import Gaussians
from src.loss import Loss


@dataclass
class LossLpipsCfg:
    weight: float
    apply_after_step: int


@dataclass
class LossLpipsCfgWrapper:
    lpips: LossLpipsCfg


class LossLpips(Loss[LossLpipsCfg, LossLpipsCfgWrapper]):
    lpips: LPIPS

    def __init__(self, cfg: LossLpipsCfgWrapper) -> None:
        super().__init__(cfg)

        self.lpips = LPIPS(net="vgg")
        convert_to_buffer(self.lpips, persistent=False)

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
            gt = gt * mask
            prediction = prediction * mask

        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=gt.device)

        loss = self.lpips.forward(
            rearrange(prediction, "b v c h w -> (b v) c h w"),
            rearrange(gt, "b v c h w -> (b v) c h w"),
            normalize=True,
        )
        return self.cfg.weight * loss.mean()

if __name__ == "__main__":
    loss_lpips = LossLpips(LossLpipsCfgWrapper(lpips=LossLpipsCfg(weight=1.0, apply_after_step=100)))

    import math
    from einops import rearrange
    from src.evaluation.metrics import compute_lpips

    # Example 5D tensors: [batch, view, channel, height, width]
    img_1 = torch.rand(1, 1, 3, 256, 256)  # shape: [1, 1, 3, 256, 256]
    img_2 = torch.rand(1, 1, 3, 256, 256)  # shape: [1, 1, 3, 256, 256]

    mask = torch.ones(1, 1, 256, 256)  # shape: [1, 1, 256, 256]

    mask[0, 0, 128:256, 200:256] = 0  # Set a region to zero

    img_1_masked = img_1.squeeze(0) * mask # [1, 3, 256, 256]
    img_2_masked = img_2.squeeze(0) * mask # [1, 3, 256, 256]

    lpips = compute_lpips(img_1_masked, img_2_masked)

    print(f"LPIPS: {lpips.item()}")

    lpips = loss_lpips(img_1, img_2, None, global_step=101, mask=mask.unsqueeze(1))  # Add a view dimension for the loss

    print(f"LPIPS from LossLpips: {lpips.item()}")

