import torch
import torch.nn as nn
from einops import rearrange

EPS = 1e-3

class WarpMedian:
    def __init__(self, **kwargs):
        pass

    def warp(self, depth, prompt_depth, prompt_mask, ground_truth, ground_truth_mask, reference_meta=None):
        if reference_meta is not None:
            median_val = reference_meta
            return depth / torch.clamp(median_val, min=1e-3), (depth > EPS), median_val
        median_val = []
        batch_size = depth.shape[0]
        for b in range(batch_size):
            if (prompt_mask[b] > 0).sum() <= 5:
                median = torch.quantile(ground_truth[b][ground_truth_mask[b] > 0.0], 0.5)
            else:
                median = torch.quantile(prompt_depth[b][prompt_mask[b] > 0.0], 0.5)
                if (median <= 1e-2).any():
                    median = torch.quantile(ground_truth[b][ground_truth_mask[b] > 0.0], 0.5)
            median_val.append(median)
        median_val = torch.stack(median_val, dim=0)
        median_val = rearrange(median_val, "b -> b 1 1 1")
        return depth / torch.clamp(median_val, min=1e-2), (depth >= 0) & (prompt_mask > 0.0), median_val

    def unwarp(self, depth, reference_meta):
        return depth * torch.clamp(reference_meta, min=1e-3)


