from ...dataset import DatasetCfg
from .decoder import Decoder
from .decoder_splatting_cuda import DecoderSplattingCUDA, DecoderSplattingCUDACfg
from .decoder_gsplat import DecoderGsplat, DecoderGsplatCfg

DECODERS = {
    "splatting_cuda": DecoderSplattingCUDA,
    "gsplat": DecoderGsplat,
}

DecoderCfg = DecoderSplattingCUDACfg | DecoderGsplatCfg


def get_decoder(mode: str, decoder_cfg: DecoderCfg, dataset_cfg: DatasetCfg) -> Decoder:
    return DECODERS[decoder_cfg.name](mode, decoder_cfg, dataset_cfg)
