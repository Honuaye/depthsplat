import os
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf.listconfig import ListConfig
from src.misc.depth_utils import GenerateSpotMask, bilateralFilter, interp_depth_rgb
from src.misc.logger import Log
EPS = 1e-4

class Rotate:
    """Prepare sample for usage as network input."""

    def __init__(self):
        pass

    def __str__(self):
        return "Rotate"

    def __repr__(self):
        return "Rotate"

    def __call__(self, sample):
        assert "direction" in sample, "No direction in sample"
        if sample["direction"] == "Up":
            pass
        else:
            if sample["direction"] == "Left":
                rotate_option = cv2.ROTATE_90_CLOCKWISE
            elif sample["direction"] == "Right":
                rotate_option = cv2.ROTATE_90_COUNTERCLOCKWISE
            elif sample["direction"] == "Down":
                rotate_option = cv2.ROTATE_180
            else:
                raise Exception(f'No such direction (={sample["direction"]}) rotation')
            sample["image"] = cv2.rotate(sample["image"], rotate_option)
            if "mask" in sample:
                sample["mask"] = cv2.rotate(sample["mask"], rotate_option)
            if "depth" in sample:
                sample["depth"] = cv2.rotate(sample["depth"], rotate_option)
            if "lowres_depth" in sample:
                sample["lowres_depth"] = cv2.rotate(sample["lowres_depth"], rotate_option)
            if "confidence" in sample:
                sample["confidence"] = cv2.rotate(sample["confidence"], rotate_option)
        return sample

class UnPrepareForNet:
    def __init__(self):
        pass

    def __str__(self):
        return "UnPrepareForNet"

    def __repr__(self):
        return "UnPrepareForNet"

    def __call__(self, sample):
        image = np.transpose(sample["image"], (1, 2, 0))
        sample["image"] = image
        if "mask" in sample:
            sample["mask"] = sample["mask"][0]
        if "confidence" in sample:
            sample["confidence"] = sample["confidence"][0]
        if "depth" in sample:
            sample["depth"] = sample["depth"][0]
        if "lowres_depth" in sample:
            sample["lowres_depth"] = sample["lowres_depth"][0]
        if "disparity" in sample:
            sample["disparity"] = sample["disparity"][0]
        if "disparity_mask" in sample:
            sample["disparity_mask"] = sample["disparity_mask"][0]
        if "semseg_mask" in sample:
            sample["semseg_mask"] = sample["semseg_mask"][0]
        if "semantic" in sample:
            sample["semantic"] = sample["semantic"][0]
        if "mesh_depth" in sample:
            sample["mesh_depth"] = sample["mesh_depth"][0]
        if "prompt_depth" in sample:
            sample["prompt_depth"] = sample["prompt_depth"][0]
        if "prompt_mask" in sample:
            sample["prompt_mask"] = sample["prompt_mask"][0]
        if "prompt_disparity" in sample:
            sample["prompt_disparity"] = sample["prompt_disparity"][0]
        return sample

class PrepareForNet:
    """Prepare sample for usage as network input."""

    def __init__(self):
        pass

    def __str__(self):
        return "PrepareForNet"

    def __repr__(self):
        return "PrepareForNet"

    def __call__(self, sample):
        image = np.transpose(sample["image"], (2, 0, 1))
        sample["image"] = np.ascontiguousarray(image).astype(np.float32)

        if "right_image" in sample:
            right_image = np.transpose(sample["right_image"], (2, 0, 1))
            sample["right_image"] = np.ascontiguousarray(right_image).astype(np.float32)

        if "mask" in sample:
            sample["mask"] = sample["mask"].astype(np.uint8)
            sample["mask"] = np.ascontiguousarray(sample["mask"])[None]

        if "disparity_mask" in sample:
            disparity_mask = sample["disparity_mask"].astype(np.uint8)
            sample["disparity_mask"] = np.ascontiguousarray(disparity_mask)[None]

        if "confidence" in sample:
            sample["confidence"] = sample["confidence"].astype(np.uint8)
            sample["confidence"] = np.ascontiguousarray(sample["confidence"])[None]

        if "depth" in sample:
            depth = sample["depth"].astype(np.float32)
            sample["depth"] = np.ascontiguousarray(depth)[None]

        if "disparity" in sample:
            disparity = sample["disparity"].astype(np.float32)
            sample["disparity"] = np.ascontiguousarray(disparity)[None]

        if "mesh_depth" in sample:
            mesh_depth = sample["mesh_depth"].astype(np.float32)
            sample["mesh_depth"] = np.ascontiguousarray(mesh_depth)[None]

        if "semseg_mask" in sample:
            sample["semseg_mask"] = sample["semseg_mask"].astype(np.float32)
            sample["semseg_mask"] = np.ascontiguousarray(sample["semseg_mask"])[None]

        if "semantic" in sample:
            sample["semantic"] = sample["semantic"].astype(np.uint8)
            sample["semantic"] = np.ascontiguousarray(sample["semantic"])[None]

        if "lowres_depth" in sample:
            lowres_depth = sample["lowres_depth"].astype(np.float32)
            sample["lowres_depth"] = np.ascontiguousarray(lowres_depth)[None]

        if "prompt_depth" in sample:
            prompt_depth = sample["prompt_depth"].astype(np.float32)
            sample["prompt_depth"] = np.ascontiguousarray(prompt_depth)[None]

        if "prompt_mask" in sample:
            prompt_mask = sample["prompt_mask"].astype(np.uint8)
            sample["prompt_mask"] = np.ascontiguousarray(prompt_mask)[None]

        if "prompt_disparity" in sample:
            prompt_disparity = sample["prompt_disparity"].astype(np.float32)
            sample["prompt_disparity"] = np.ascontiguousarray(prompt_disparity)[None]

        return sample
# split 1 ===================
# split 1 ===================
# split 1 ===================
# split 1 ===================

def cv2_resize(image, size, interpolation=cv2.INTER_LINEAR):
    return cv2.resize(image, size, interpolation=interpolation)[None]


def random_simu(depth, tar_size, use_bi=True, mean=-0.01, std=0.005):
    img_w, img_h = tar_size
    depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    if np.random.random() < 0.2:
        return depth.astype(np.float32)
    if img_w == img_h:
        dist_coef = 0.0
    else:
        dist_coef = 2e-5
    orig_depth = depth
    rand = np.random.randn(img_h * img_w).reshape(img_h, img_w)
    rand = rand * std + mean
    np.min(depth)
    depth = depth + rand * depth
    if np.random.random() < float(os.environ.get("spot_mask_prob", 0.5)):
        return depth.astype(np.float32)
    spot_mask = GenerateSpotMask(img_h, img_w, stride=3, dist_coef=dist_coef)
    sparse_depth = np.zeros_like(depth)
    spot_mask = spot_mask == 1.0
    sparse_depth[spot_mask] = depth[spot_mask]

    sparse_depth = interp_depth_rgb(sparse_depth, orig_depth, speed=5, k=4)
    if use_bi:
        bi_sparse_depth = bilateralFilter(orig_depth, 5, 0.01, 50.0, sparse_depth)
        return bi_sparse_depth.astype(np.float32)
    else:
        return sparse_depth.astype(np.float32)
    import matplotlib.pyplot as plt

    plt.subplot(231)
    plt.imshow(orig_depth)
    plt.axis("off")
    plt.subplot(232)
    plt.imshow(depth)
    plt.axis("off")
    plt.subplot(233)
    plt.imshow(sparse_depth)
    plt.axis("off")
    plt.subplot(234)
    plt.imshow(spot_mask)
    plt.axis("off")
    plt.subplot(235)
    plt.imshow(bi_sparse_depth)
    plt.axis("off")
    plt.tight_layout()
    plt.tight_layout()
    plt.savefig("test.jpg", dpi=300)
    return bi_sparse_depth


def random_simu_wtof(depth, tof, tar_size, use_bi=True, mean=0.01, std=0.005):
    img_w, img_h = tar_size
    depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    tof = cv2.resize(tof, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    # if np.random.random() < 0.2:
    #     return depth.astype(np.float32)
    if img_w == img_h:
        dist_coef = 0.0
    else:
        dist_coef = 2e-5
    orig_depth = depth

    rand = np.random.randn(img_h * img_w).reshape(img_h, img_w)
    rand = rand * std + mean
    depth = depth + rand * depth
    # if np.random.random() < float(os.environ.get('spot_mask_prob', 0.5)):
    #     return depth.astype(np.float32)
    spot_mask = GenerateSpotMask(img_h, img_w, stride=3, dist_coef=dist_coef)
    sparse_depth = np.zeros_like(depth)
    spot_mask = spot_mask == 1.0
    tof_mask = spot_mask & (tof != 0)
    depth_mask = spot_mask & (depth != 0) & (not tof_mask)
    Log.info("num tof_mask: ", tof_mask.sum())
    if tof_mask.sum() != 0:
        sparse_depth[tof_mask] = tof[tof_mask]
    else:
        depth_mask = spot_mask & (depth != 0)
        sparse_depth[depth_mask] = depth[depth_mask]
    if depth_mask.sum() != 0:
        sparse_depth[depth_mask] = depth[depth_mask]
    sparse_depth = interp_depth_rgb(sparse_depth, orig_depth, speed=5, k=4)
    if use_bi:
        bi_sparse_depth = bilateralFilter(orig_depth, 5, 0.01, 50.0, sparse_depth)
        return bi_sparse_depth.astype(np.float32)
    else:
        return sparse_depth.astype(np.float32)
    import matplotlib.pyplot as plt

    plt.subplot(231)
    plt.imshow(orig_depth)
    plt.axis("off")
    plt.subplot(232)
    plt.imshow(depth)
    plt.axis("off")
    plt.subplot(233)
    plt.imshow(sparse_depth)
    plt.axis("off")
    plt.subplot(234)
    plt.imshow(spot_mask)
    plt.axis("off")
    plt.subplot(235)
    plt.imshow(bi_sparse_depth)
    plt.axis("off")
    plt.tight_layout()
    plt.tight_layout()
    plt.savefig("test.jpg", dpi=300)
    return bi_sparse_depth
# split 2 ===================
# split 2 ===================
# split 2 ===================
# split 2 ===================

class CompLowRes:
    def __init__(self, height=None, width=None, ranges=None, range_prob=None, interpolation="cv2"):
        self._height = height
        self._width = width
        self._ranges = ranges
        self._range_prob = range_prob
        self._interpolation = interpolation
        self.idx = 0

    def __str__(self):
        return f"SimLowRes: height: {self._height}, width: {self._width}, ranges: {self._ranges}, range_prob: {self._range_prob}"

    def __call__(self, sample):
        try:
            rgb = np.transpose(sample["image"], (1, 2, 0))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            lowres_depth = sample["lowres_depth"][0]
            if (lowres_depth != 0).sum() <= 10:
                sample["lowres_depth"] = cv2_resize(
                    sample["depth"][0], (lowres_depth.shape[1], lowres_depth.shape[0]), interpolation=cv2.INTER_LINEAR
                )
                return sample

            if gray.shape[0] != lowres_depth.shape[0] or gray.shape[1] != lowres_depth.shape[1]:
                gray = cv2.resize(gray, (lowres_depth.shape[1], lowres_depth.shape[0]), interpolation=cv2.INTER_LINEAR)
            sparse_depth = interp_depth_rgb(lowres_depth, gray, speed=5, k=4)
            if rgb.shape[0] < sparse_depth.shape[0] or rgb.shape[1] < sparse_depth.shape[1]:
                sparse_depth = cv2.resize(sparse_depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            # bi_sparse_depth = bilateralFilter(gray, 5, 0.01, 50., sparse_depth)
            sample["lowres_depth"] = sparse_depth[None]
            sample["sparse_depth"] = lowres_depth[None]
            # import ipdb; ipdb.set_trace()
            # import matplotlib.pyplot as plt
            # plt.subplot(131)
            # plt.imshow(sample['image'].transpose(1, 2, 0))
            # plt.axis('off')
            # plt.subplot(132)
            # plt.imshow(sparse_depth)
            # plt.axis('off')
            # plt.subplot(133)
            # plt.imshow(lowres_depth)
            # plt.axis('off')
            # plt.tight_layout()
            # plt.savefig(f'test_comp_{self.idx}.jpg', dpi=300)
            # self.idx += 1
        except Exception:
            pass
        return sample


class SimLowRes:
    def __init__(self, height=None, width=None, ranges=None, range_prob=None, interpolation="cv2", use_bi=True):
        self._height = height
        self._width = width
        self._ranges = ranges
        self._range_prob = range_prob
        self._interpolation = interpolation
        self._use_bi = use_bi

    def __str__(self):
        return f"SimLowRes: height: {self._height}, width: {self._width}, ranges: {self._ranges}, range_prob: {self._range_prob}"

    def __call__(self, sample):
        assert "lowres_depth" not in sample, "lowres depth in sample"
        if self._height is not None:
            tar_size = (self._width, self._height)
        else:
            assert sample["depth"].shape[1] == sample["depth"].shape[2]
            choice = np.random.choice(np.arange(len(self._range_prob)), p=self._range_prob)
            if choice == 0:
                tar_size = (self._ranges[0], self._ranges[0])
            elif choice == 2:
                tar_size = (self._ranges[1], self._ranges[1])
            elif choice == 1:
                tar_size = int(np.random.random() * (self._ranges[1] - self._ranges[0]) + self._ranges[0])
                tar_size = (tar_size, tar_size)
        if self._interpolation == "cv2":
            sample["lowres_depth"] = cv2_resize(sample["depth"][0], tar_size, interpolation=cv2.INTER_LINEAR)
        elif self._interpolation == "random_simu":
            sample["lowres_depth"] = random_simu(sample["depth"][0], tar_size, use_bi=self._use_bi)[None]
        elif self._interpolation == "copy":
            sample["lowres_depth"] = np.copy(sample["depth"][0][None])
        return sample


class SimLowResHammer:
    def __init__(self, height=None, width=None, ranges=None, range_prob=None, interpolation="cv2", use_bi=True):
        self._height = height
        self._width = width
        self._ranges = ranges
        self._range_prob = range_prob
        self._interpolation = interpolation
        self._use_bi = use_bi

    def __str__(self):
        return f"SimLowResHammer: height: {self._height}, width: {self._width}, ranges: {self._ranges}, range_prob: {self._range_prob}"

    def __call__(self, sample):
        assert "lowres_depth" in sample, "lowres depth not in sample"
        if self._height is not None:
            tar_size = (self._width, self._height)
        else:
            assert sample["depth"].shape[1] == sample["depth"].shape[2]
            choice = np.random.choice(np.arange(len(self._range_prob)), p=self._range_prob)
            if choice == 0:
                tar_size = (self._ranges[0], self._ranges[0])
            elif choice == 2:
                tar_size = (self._ranges[1], self._ranges[1])
            elif choice == 1:
                tar_size = int(np.random.random() * (self._ranges[1] - self._ranges[0]) + self._ranges[0])
                tar_size = (tar_size, tar_size)
        if self._interpolation == "cv2":
            sample["lowres_depth"] = cv2_resize(sample["lowres_depth"][0], tar_size, interpolation=cv2.INTER_NEAREST)
        elif self._interpolation == "random_simu":
            sample["lowres_depth"] = random_simu_wtof(
                sample["depth"][0], sample["lowres_depth"][0], tar_size, use_bi=self._use_bi
            )[None]
        return sample
# split 3 ===================
# split 3 ===================

# split 3 ===================
# split 3 ===================

class SimuCarLidar:
    def __init__(self, tar_lines=64, reserve_ratio=0.5, min_pitch=-0.07):
        self._tar_lines = tar_lines
        self._reserve_ratio = reserve_ratio
        self._min_pitch = min_pitch
        self.ixt = np.array([[640.0, 0.0, 315], [0.0, 640.0, 210.0], [0.0, 0.0, 1.0]])

    def __str__(self):
        return f"SimuCarLidar: tar_lines: {self._tar_lines}, reserve_ratio: {self._reserve_ratio}, min_pitch: {self._min_pitch}"

    def __call__(self, sample):
        assert "lowres_depth" not in sample, "lowres depth in sample"
        depth_map = sample["depth"][0]
        v, u = np.nonzero(depth_map)
        z = depth_map[v, u]

        points = np.linalg.inv(self.ixt) @ (np.vstack([u, v, np.ones_like(u)]) * z)
        points = points.transpose([1, 0])

        scan_y = points[:, 1]
        distance = np.linalg.norm(points, 2, axis=1)
        pitch = np.arcsin(scan_y / distance)
        num_points = np.shape(pitch)[0]
        pitch = np.reshape(pitch, (num_points, 1))
        max_pitch = np.max(pitch)
        min_pitch = np.min(pitch)

        input_lines = depth_map.shape[0]
        num_lines = int(input_lines * (self._min_pitch - max_pitch) / (min_pitch - max_pitch)) - 1
        keep_ratio = self._tar_lines / num_lines

        angle_interval = (max_pitch - self._min_pitch) / num_lines
        angle_label = np.round((pitch - min_pitch) / angle_interval)

        sampling_mask = angle_label % int(1.0 / keep_ratio) == 0
        sampling_mask = sampling_mask & (pitch >= self._min_pitch)

        final_mask = sampling_mask.reshape(depth_map.shape)

        random_mask = np.random.random(final_mask.shape) < self._reserve_ratio

        grid_mask = np.zeros_like(final_mask, dtype=bool)
        grid_mask[:, ::2] = True

        max_val = 80
        trunc_val = 50
        distance_drop = ((depth_map - trunc_val) / (max_val - trunc_val)) ** 3 + np.random.random(depth_map.shape)
        final_mask = final_mask & grid_mask & random_mask & (distance_drop < 1.0)

        output_depth = np.zeros_like(depth_map)
        output_depth[final_mask] = depth_map[final_mask]

        sample["lowres_depth"] = output_depth[None]
        return sample


class SimuCarLidarApollo:
    def __init__(self, tar_lines=64, reserve_ratio=0.5, min_pitch=-0.07):
        self._tar_lines = tar_lines
        self._reserve_ratio = reserve_ratio
        self._min_pitch = min_pitch
        self.ixt = np.array([[2015.0, 0.0, 810.0], [0.0, 2015.0, 540.0], [0.0, 0.0, 1.0]])
        self.ixt[:2] *= 0.62222222

    def __str__(self):
        return f"SimuCarLidar: tar_lines: {self._tar_lines}, reserve_ratio: {self._reserve_ratio}, min_pitch: {self._min_pitch}"

    def __call__(self, sample):
        assert "lowres_depth" not in sample, "lowres depth in sample"
        depth_map = sample["depth"][0]
        v, u = np.nonzero(depth_map)
        z = depth_map[v, u]

        points = np.linalg.inv(self.ixt) @ (np.vstack([u, v, np.ones_like(u)]) * z)
        points = points.transpose([1, 0])

        scan_y = points[:, 1]
        distance = np.linalg.norm(points, 2, axis=1)
        pitch = np.arcsin(scan_y / distance)
        num_points = np.shape(pitch)[0]
        pitch = np.reshape(pitch, (num_points, 1))
        max_pitch = np.max(pitch)
        min_pitch = np.min(pitch)

        input_lines = depth_map.shape[0]
        num_lines = int(input_lines * (self._min_pitch - max_pitch) / (min_pitch - max_pitch)) - 1
        keep_ratio = self._tar_lines / num_lines

        angle_interval = (max_pitch - self._min_pitch) / num_lines
        angle_label = np.round((pitch - min_pitch) / angle_interval)

        sampling_mask = angle_label % int(1.0 / keep_ratio) == 0
        sampling_mask = sampling_mask & (pitch >= self._min_pitch)

        final_mask = sampling_mask.reshape(depth_map.shape)

        random_mask = np.random.random(final_mask.shape) < self._reserve_ratio

        grid_mask = np.zeros_like(final_mask, dtype=bool)
        grid_mask[:, ::3] = True

        max_val = 80
        trunc_val = 50
        distance_drop = ((depth_map - trunc_val) / (max_val - trunc_val)) ** 3 + np.random.random(depth_map.shape)
        final_mask = final_mask & grid_mask & random_mask & (distance_drop < 1.0)

        output_depth = np.zeros_like(depth_map)
        output_depth[final_mask] = depth_map[final_mask]

        # import imageio
        # imageio.imwrite('test.png', (final_mask * 255).astype(np.uint8))
        # imageio.imwrite('test.jpg', (sample['image'].transpose(1, 2, 0) * 255.).astype(np.uint8))
        # import ipdb; ipdb.set_trace()
        sample["lowres_depth"] = output_depth[None]
        return sample
# split 4 ===================
# split 4 ===================

# split 4 ===================
# split 4 ===================

class Crop:
    """Crop sample for batch-wise training. Image is of shape CxHxW"""

    def __init__(self, size, down_scale=1, center=False, down_scales=None, down_scale_prob=None):
        self.size = size
        self._center = center
        # downs_scale = 1, 2, 4, 7.5, 8
        assert down_scale in [-1, 1, 2, 3.75, 4, 7.5, 8, 14, 15, 28], "Wrong down_scale"
        self._down_scale = down_scale
        local_dict = {-1: 1, 1: 1, 2: 2, 3.75: 15, 4: 4, 8: 8, 7.5: 15, 14: 1, 28: 1, 15: 15}
        self._local_dict = local_dict
        self._ensure_round = local_dict[down_scale]
        self._down_scales = down_scales
        self._down_scale_prob = down_scale_prob
        # Log.info(f"Crop size: {size}, down_scale: {down_scale}, center: {center}")

    def __str__(self):
        return f"RandomCrop: size: {self.size}, down_scale: {self._down_scale}, center: {self._center}"

    def get_bbox(self, sample, h, w, ensure_round):
        if isinstance(self.size, int):
            if self.size == -1:
                return 0, 0, h, w
            assert h >= self.size and w >= self.size, "Wrong size"
            if h - self.size == 0:
                h_start = 0
            else:
                h_start = np.random.randint(0, h - self.size)
            if w - self.size == 0:
                w_start = 0
            else:
                w_start = np.random.randint(0, w - self.size)
            if "lowres_depth" in sample:
                h_start = h_start // ensure_round * ensure_round
                w_start = w_start // ensure_round * ensure_round
            if "prompt_depth" in sample:
                h_start = h_start // ensure_round * ensure_round
                w_start = w_start // ensure_round * ensure_round
            h_end = h_start + self.size
            w_end = w_start + self.size
        elif isinstance(self.size, ListConfig):
            if self.size == []:
                return 0, 0, h, w
            new_size_h, new_size_w = self.size
            assert h >= new_size_h and w >= new_size_w, "Wrong size"
            h_start = (h - new_size_h) // 2
            w_start = (w - new_size_w) // 2
            if "lowres_depth" in sample:
                h_start = h_start // ensure_round * ensure_round
                w_start = w_start // ensure_round * ensure_round
            if "prompt_depth" in sample:
                h_start = h_start // ensure_round * ensure_round
                w_start = w_start // ensure_round * ensure_round
            h_end = h_start + new_size_h
            w_end = w_start + new_size_w
        return h_start, w_start, h_end, w_end

    def __call__(self, sample):
        if self._down_scales is not None:
            down_scale = np.random.choice(self._down_scales, p=self._down_scale_prob)
            ensure_round = self._local_dict[down_scale]
        else:
            down_scale = self._down_scale
            ensure_round = self._ensure_round
        if isinstance(self.size, int) or (isinstance(self.size, ListConfig) and (len(self.size) == 2)):
            h_start, w_start, h_end, w_end = self.get_bbox(
                sample, sample["image"].shape[-2], sample["image"].shape[-1], ensure_round
            )
        else:
            h_start, w_start, h_end, w_end = self.size

        sample["image"] = sample["image"][:, h_start:h_end, w_start:w_end]

        if "right_image" in sample:
            sample["right_image"] = sample["right_image"][:, h_start:h_end, w_start:w_end]

        if "depth" in sample:
            sample["depth"] = sample["depth"][:, h_start:h_end, w_start:w_end]

        if "mask" in sample:
            sample["mask"] = sample["mask"][:, h_start:h_end, w_start:w_end]

        if "disparity" in sample:
            sample["disparity"] = sample["disparity"][:, h_start:h_end, w_start:w_end]

        if "disparity_mask" in sample:
            sample["disparity_mask"] = sample["disparity_mask"][:, h_start:h_end, w_start:w_end]

        if "semseg_mask" in sample:
            sample["semseg_mask"] = sample["semseg_mask"][:, h_start:h_end, w_start:w_end]

        if "prompt_depth" in sample:
            ds = down_scale
            sample["prompt_depth"] = sample["prompt_depth"][
                :, int(h_start / ds) : int(h_end / ds), int(w_start / ds) : int(w_end / ds)
            ]

            sample["prompt_disparity"] = sample["prompt_disparity"][
                :, int(h_start / ds) : int(h_end / ds), int(w_start / ds) : int(w_end / ds)
            ]

            sample["prompt_mask"] = sample["prompt_mask"][
                :, int(h_start / ds) : int(h_end / ds), int(w_start / ds) : int(w_end / ds)
            ]

        if "confidence" in sample:
            ds = down_scale
            sample["confidence"] = sample["confidence"][
                :, int(h_start / ds) : int(h_end / ds), int(w_start / ds) : int(w_end / ds)
            ]

        return sample

class TopCrop:
    """TopCrop sample for batch-wise training. Image is of shape CxHxW"""

    def __init__(self, size):
        self.size = size

    def __str__(self):
        return f"TopCrop: size: {self.size}"

    def __call__(self, sample):
        sample["image"] = sample["image"][:, self.size :, :]

        if "depth" in sample:
            sample["depth"] = sample["depth"][self.size :, :]

        if "mask" in sample:
            sample["mask"] = sample["mask"][self.size :, :]

        if "semseg_mask" in sample:
            sample["semseg_mask"] = sample["semseg_mask"][:, self.size :, :]

        if "lowres_depth" in sample:
            sample["lowres_depth"] = sample["lowres_depth"][self.size :, :]

        if "confidence" in sample:
            sample["confidence"] = sample["confidence"][:, self.size :, :]

        return sample
# split 5 ===================
# split 5 ===================

# split 5 ===================
# split 5 ===================

class Resize:
    """Resize sample to given size (width, height)."""

    def __init__(
        self,
        width=None,
        height=None,
        resize_ratio=None,
        resize_range=None,  # [min_length, max_length]
        resize_target=False,
        keep_aspect_ratio=False,
        ensure_multiple_of=1,
        resize_method="lower_bound",
        image_interpolation_method=cv2.INTER_AREA,
        resize_lowres=False,
        normalize_disp=False,
    ):
        """Init.

        Args:
            width (int): desired output width
            height (int): desired output height
            resize_target (bool, optional):
                True: Resize the full sample (image, mask, target).
                False: Resize image only.
                Defaults to True.
            keep_aspect_ratio (bool, optional):
                True: Keep the aspect ratio of the input sample.
                Output sample might not have the given width and height, and
                resize behaviour depends on the parameter 'resize_method'.
                Defaults to False.
            ensure_multiple_of (int, optional):
                Output width and height is constrained to be multiple of this parameter.
                Defaults to 1.
            resize_method (str, optional):
                "lower_bound": Output will be at least as large as the given size.
                "upper_bound": Output will be at max as large as the given size. (Output size might be smaller than given size.)
                "minimal": Scale as least as possible.  (Output size might be smaller than given size.)
                Defaults to "lower_bound".
        """
        self.width = width
        self.height = height
        self.__width = width
        self.__height = height
        self.__resize_ratio = resize_ratio
        self.__resize_range = resize_range
        self.__normalize_disp = normalize_disp

        # Validate that only one resizing method is specified
        resize_methods_specified = sum(
            [(width is not None and height is not None), resize_ratio is not None, resize_range is not None]
        )
        if resize_methods_specified != 1:
            raise ValueError(
                "Exactly one resize method must be specified: "
                "either (width and height), resize_ratio, or resize_range"
            )

        self.__resize_target = resize_target
        self.__resize_lowres = resize_lowres
        self.__keep_aspect_ratio = keep_aspect_ratio
        self.__multiple_of = ensure_multiple_of
        self.__resize_method = resize_method
        self.__image_interpolation_method = image_interpolation_method

    def __str__(self):
        return f"Resize(w={self.__width}, h={self.__height}, method={self.__resize_method})"

    def constrain_to_multiple_of(self, x, min_val=0, max_val=None):
        y = (np.round(x / self.__multiple_of) * self.__multiple_of).astype(int)
        if max_val is not None and y > max_val:
            y = (np.floor(x / self.__multiple_of) * self.__multiple_of).astype(int)

        if y < min_val:
            y = (np.ceil(x / self.__multiple_of) * self.__multiple_of).astype(int)

        return y

    def get_size(self, width, height):
        # determine new height and width
        if self.__resize_ratio is not None:
            __height = int(height * self.__resize_ratio)
            __width = int(width * self.__resize_ratio)
        elif self.__resize_range is not None:
            if width < height:
                __width = np.random.randint(self.__resize_range[0], self.__resize_range[1])
                __height = int(__width * height / width)
            else:
                __height = np.random.randint(self.__resize_range[0], self.__resize_range[1])
                __width = int(__height * width / height)
        else:
            __height = self.__height if self.__height is not None else height
            __width = self.__width if self.__width is not None else width
        scale_height = __height / height
        scale_width = __width / width

        if self.__keep_aspect_ratio:
            if self.__resize_method == "lower_bound":
                # scale such that output size is lower bound
                if scale_width > scale_height:
                    # fit width
                    scale_height = scale_width
                else:
                    # fit height
                    scale_width = scale_height
            elif self.__resize_method == "upper_bound":
                # scale such that output size is upper bound
                if scale_width < scale_height:
                    # fit width
                    scale_height = scale_width
                else:
                    # fit height
                    scale_width = scale_height
            elif self.__resize_method == "minimal":
                # scale as least as possbile
                if abs(1 - scale_width) < abs(1 - scale_height):
                    # fit width
                    scale_height = scale_width
                else:
                    # fit height
                    scale_width = scale_height
            else:
                raise ValueError(f"resize_method {self.__resize_method} not implemented")

        if self.__resize_method == "lower_bound":
            new_height = self.constrain_to_multiple_of(scale_height * height, min_val=__height)
            new_width = self.constrain_to_multiple_of(scale_width * width, min_val=__width)
        elif self.__resize_method == "upper_bound":
            new_height = self.constrain_to_multiple_of(scale_height * height, max_val=__height)
            new_width = self.constrain_to_multiple_of(scale_width * width, max_val=__width)
        elif self.__resize_method == "minimal":
            new_height = self.constrain_to_multiple_of(scale_height * height)
            new_width = self.constrain_to_multiple_of(scale_width * width)
        else:
            raise ValueError(f"resize_method {self.__resize_method} not implemented")

        return (new_width, new_height)
# split 6 ===================
# split 6 ===================
# split 6 ===================
# split 6 ===================
    def __call__(self, sample):
        width, height = self.get_size(sample["image"].shape[1], sample["image"].shape[0])
        if width == sample["image"].shape[1] and height == sample["image"].shape[0]:
            return sample
        Log.debug("Resize: {} -> {}".format(sample["image"].shape, (height, width)))
        # resize sample
        orig_height, orig_width = sample["image"].shape[:2]
        sample["image"] = cv2.resize(
            sample["image"],
            (width, height),
            interpolation=self.__image_interpolation_method,
        )

        if "right_image" in sample:
            sample["right_image"] = cv2.resize(
                sample["right_image"],
                (width, height),
                interpolation=self.__image_interpolation_method,
            )

        # if 'lowres_depth' in sample:
        #     width_low, height_low = int(width / 7.5), int(height / 7.5)
        #     sample['lowres_depth'] = cv2.resize(
        #         sample['lowres_depth'],
        #         (width_low, height_low),
        #         interpolation=cv2.INTER_LINEAR
        #     )

        if self.__resize_target:
            Log.debug("Resize target")
            if "disparity" in sample:
                sample["disparity"] = cv2.resize(
                    sample["disparity"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                if self.__normalize_disp:
                    sample["disparity"] = sample["disparity"] * width / orig_width

            if "depth" in sample:
                sample["depth"] = cv2.resize(sample["depth"], (width, height), interpolation=cv2.INTER_NEAREST)

            if "mesh_depth" in sample:
                sample["mesh_depth"] = cv2.resize(
                    sample["mesh_depth"], (width, height), interpolation=cv2.INTER_NEAREST
                )

            if "semseg_mask" in sample:
                sample["semseg_mask"] = F.interpolate(
                    torch.from_numpy(sample["semseg_mask"]).float()[None, None, ...], (height, width), mode="nearest"
                ).numpy()[0, 0]

            if "semantic" in sample:
                sample["semantic"] = cv2.resize(
                    sample["semantic"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            if "mask" in sample:
                sample["mask"] = cv2.resize(
                    sample["mask"].astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                # sample["mask"] = sample["mask"].astype(bool)
            if "disparity_mask" in sample:
                sample["disparity_mask"] = cv2.resize(
                    sample["disparity_mask"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            if "prompt_depth" in sample:
                sample["prompt_depth"] = cv2.resize(
                    sample["prompt_depth"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            if "prompt_mask" in sample:
                sample["prompt_mask"] = cv2.resize(
                    sample["prompt_mask"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            if "prompt_disparity" in sample:
                sample["prompt_disparity"] = cv2.resize(
                    sample["prompt_disparity"],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )

            if "focal" in sample:
                # assert width / height == orig_width / orig_height
                sample["focal"] = sample["focal"] * width / orig_width
        if self.__resize_lowres:
            sample["lowres_depth"] = cv2.resize(
                sample["lowres_depth"], (width, height), interpolation=cv2.INTER_NEAREST
            )
        # print(sample['image'].shape, sample['depth'].shape)
        return sample

class Normalize:
    """Normalize sample to given mean and std."""

    def __init__(
        self,
        mean,
        std,
    ):
        """Init.

        Args:
            mean (ListConfig): Normalize mean
            std (ListConfig): Normalize std
        """
        self.mean = np.array(mean).astype(np.float32) / 256.0
        self.std = np.array(std).astype(np.float32) / 256.0

    def __str__(self):
        return f"Normalize: mean: {self.mean}, std: {self.std}"

    def __call__(self, sample):
        sample["image"] = (sample["image"] - self.mean[:, None, None]) / self.std[:, None, None]
        return sample

class RandomDrop:
    def __init__(self, drop_min, drop_max, drop_down_size):
        self.drop_min = drop_min
        self.drop_max = drop_max
        self.drop_down_size = drop_down_size

        self.idx = 0

    def __call__(self, sample):
        # from 1 to self.drop_down_size
        drop_img_down = np.random.random() * (self.drop_down_size - 1) + 1
        down_ratio = 1 / drop_img_down
        lowres_depth = sample["lowres_depth"]
        h, w = lowres_depth.shape[-2:]
        h_down = int(h * down_ratio)
        w_down = int(w * down_ratio)
        lowres_depth_mask = cv2.resize(sample["lowres_depth"][0], (w_down, h_down), interpolation=cv2.INTER_AREA)

        # random drop depth according to depth distance drop_min->prob 0, drop_max->prob 1
        drop_prob = (lowres_depth_mask - self.drop_min) / (self.drop_max - self.drop_min)
        # drop_prob = np.clip(drop_prob, 0, 1)
        drop_mask = np.asarray(np.random.random(lowres_depth_mask.shape) < drop_prob, dtype=np.float32)
        drop_mask = cv2.resize(drop_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        lowres_depth[0][drop_mask > 0.5] = 0.0
        # import ipdb; ipdb.set_trace()
        # import matplotlib.pyplot as plt
        # plt.subplot(121)
        # plt.imshow(lowres_depth[0])
        # plt.axis('off')
        # plt.subplot(122)
        # plt.imshow(sample['image'].transpose(1, 2, 0))
        # plt.axis('off')
        # plt.tight_layout()
        # plt.savefig(f'test_{self.idx}.jpg', dpi=300)
        # self.idx += 1
        return sample
# split 7 ===================
# split 7 ===================
# split 7 ===================
# split 7 ===================

class RandomKeep:
    def __init__(self, min_keep, max_keep, ratio=0.1):
        self.ratio = ratio
        self.min_keep = min_keep
        self.max_keep = max_keep

    def __call__(self, sample):
        lowres_depth = sample["lowres_depth"][0]
        ratio = self.ratio
        current_num = np.sum(lowres_depth != 0)
        if current_num == 0:
            return sample
        min_ratio = self.min_keep / current_num
        max_ratio = self.max_keep / current_num
        ratio = max(min_ratio, min(max_ratio, ratio))
        drop_mask = np.random.random(lowres_depth.shape) > ratio
        lowres_depth[drop_mask] = 0.0
        return sample


# class RandomSample(object):
#     def __init__(self, pts_num):
#         self.pts_num = pts_num

#     def __call__(self, sample):
#         lowres_depth = sample['lowres_depth'][0]
#         height, width = lowres_depth.shape
#         index = np.random.choice(height * width, self.pts_num, replace=False)
#         lowres_depth = lowres_depth.reshape(-1)
#         sample_mask = np.ones_like(lowres_depth)
#         sample_mask[index] = 0.
#         lowres_depth[sample_mask.astype(bool)] = 0.
#         lowres_depth = lowres_depth.reshape(height, width)
#         return sample


class RandomSample:
    def __init__(self, pts_num=None, pts_range=None, fps=False):  # [min_num, max_num]
        assert (pts_num is not None and pts_range is None) or (pts_num is None and pts_range is not None)
        self.pts_num = pts_num
        self.pts_range = pts_range
        self.fps = fps
        if self.fps:
            raise NotImplementedError("FPS is not implemented")

    def get_num_points(self, num_valid_points):

        if num_valid_points == 0:
            return 0

        if self.pts_range is not None:
            # Return valid points count if below minimum threshold
            if num_valid_points <= self.pts_range[0]:
                return num_valid_points

            # Random number within range if above maximum threshold
            if num_valid_points > self.pts_range[1]:
                return np.random.randint(self.pts_range[0], self.pts_range[1])

            # Random number between min threshold and available points
            return np.random.randint(self.pts_range[0], num_valid_points)
        else:
            # For fixed point count mode, return either all valid points
            # or the specified number, whichever is smaller
            return min(num_valid_points, self.pts_num)

    def __call__(self, sample):
        if self.pts_num == -1:
            return sample
        if self.pts_num is None and self.pts_range[0] == 0:
            if np.random.random() < 0.1:
                sample["prompt_mask"] = np.zeros_like(sample["prompt_mask"])
                sample["prompt_depth"] = np.zeros_like(sample["prompt_depth"])
                sample["prompt_disparity"] = np.zeros_like(sample["prompt_disparity"])
                return sample
        num_valid_depth = sample["prompt_mask"].sum()
        num_valid_disparity = sample["prompt_mask"].sum()
        assert num_valid_depth == num_valid_disparity  # just for check

        num_pts = self.get_num_points(num_valid_depth)

        if num_pts == num_valid_depth:
            return sample

        assert num_pts < num_valid_depth
        prompt_mask = sample["prompt_mask"]
        # Get indices of non-zero points in the prompt mask
        valid_indices = np.where(prompt_mask > 0)

        # Randomly select num_pts indices from the valid points
        random_indices = np.random.choice(valid_indices[0].size, num_pts, replace=False)

        # Create a new mask with only the selected points
        # new_mask = np.zeros_like(prompt_mask).reshape(-1)
        # new_mask[random_indices] = 1
        # new_mask = new_mask.reshape(prompt_mask.shape)
        new_mask = np.zeros_like(prompt_mask)
        new_mask[
            valid_indices[0][random_indices], valid_indices[1][random_indices], valid_indices[2][random_indices]
        ] = 1
        # Update the prompt mask with the new mask

        sample["prompt_mask"] = new_mask
        sample["prompt_disparity"][new_mask == 0] = 0.0
        sample["prompt_depth"][new_mask == 0] = 0.0

        return sample


class RandomLineSample:
    def __init__(self, line_width_min=2, line_width_max=5, degree=45):
        self.line_width_min = line_width_min
        self.line_width_max = line_width_max
        self.degree = degree

    def get_line_mask(self, height, width):
        # Create an empty black image (all zeros)
        mask = np.zeros((height, width), dtype=np.uint8)
        # Define the center of the image
        center_x, center_y = width // 2, height // 2
        # Randomly select line width between the min and max values
        line_width = random.randint(self.line_width_min, self.line_width_max)
        # Randomly select a rotation angle between -15 and 15 degrees
        angle = random.uniform(-self.degree, self.degree)
        # Define the line's start and end points (horizontal line centered in the image)
        start_x = 0
        end_x = width
        start_y = center_y - line_width // 2
        end_y = center_y + line_width // 2
        # Rotate the line
        rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1)
        points = np.array([[start_x, start_y], [end_x, end_y]], dtype=np.float32)
        rotated_points = cv2.transform(np.array([points]), rotation_matrix)[0]
        # Draw the rotated line on the mask
        cv2.line(mask, tuple(rotated_points[0].astype(int)), tuple(rotated_points[1].astype(int)), 1, line_width)
        return mask

    def __call__(self, sample):
        prompt_mask = sample["prompt_mask"]
        _, h, w = prompt_mask.shape
        line_mask = self.get_line_mask(h, w)
        sample["prompt_mask"] = prompt_mask * line_mask[None]
        sample["prompt_depth"][sample["prompt_mask"] == 0] = 0.0
        sample["prompt_disparity"][sample["prompt_mask"] == 0] = 0.0
        return sample
# split 8 ===================
# split 8 ===================
# split 8 ===================
# split 8 ===================

class RandomDoubleLineSample:
    def __init__(self, line_width_min=2, line_width_max=5, degree=45):
        self.line_width_min = line_width_min
        self.line_width_max = line_width_max
        self.degree = degree

    def get_line_mask(self, height, width):
        # Create an empty black image (all zeros)
        mask = np.zeros((height, width), dtype=np.uint8)
        # Define the center of the image
        center_x, center_y = width // 2, height // 2
        # Randomly select line width between the min and max values
        line_width = random.randint(self.line_width_min, self.line_width_max)
        # Randomly select a rotation angle between -degree and degree
        angle1 = random.uniform(-self.degree, self.degree)

        # First line - extending across the entire image
        # Calculate the diagonal length to ensure line covers the entire image
        diagonal_length = int(np.sqrt(width**2 + height**2))
        # Define the line's start and end points (horizontal line centered in the image)
        start_x = center_x - diagonal_length
        end_x = center_x + diagonal_length
        start_y = center_y
        end_y = center_y
        # Rotate the line
        rotation_matrix1 = cv2.getRotationMatrix2D((center_x, center_y), angle1, 1)
        points1 = np.array([[start_x, start_y], [end_x, end_y]], dtype=np.float32)
        rotated_points1 = cv2.transform(np.array([points1]), rotation_matrix1)[0]
        # Draw the rotated line on the mask
        cv2.line(mask, tuple(rotated_points1[0].astype(int)), tuple(rotated_points1[1].astype(int)), 1, line_width)

        # Second line with angle between 60 to 90 degrees from the first line
        angle_diff = random.uniform(60, 90)
        # Randomly decide if the second line is clockwise or counter-clockwise from the first
        if random.random() > 0.5:
            angle2 = angle1 + angle_diff
        else:
            angle2 = angle1 - angle_diff

        # Create the second line - also extending across the entire image
        rotation_matrix2 = cv2.getRotationMatrix2D((center_x, center_y), angle2, 1)
        points2 = np.array([[start_x, start_y], [end_x, end_y]], dtype=np.float32)
        rotated_points2 = cv2.transform(np.array([points2]), rotation_matrix2)[0]
        # Draw the second rotated line on the mask
        cv2.line(mask, tuple(rotated_points2[0].astype(int)), tuple(rotated_points2[1].astype(int)), 1, line_width)

        return mask

    def __call__(self, sample):
        prompt_mask = sample["prompt_mask"]
        _, h, w = prompt_mask.shape
        line_mask = self.get_line_mask(h, w)
        sample["prompt_mask"] = prompt_mask * line_mask[None]
        sample["prompt_depth"][sample["prompt_mask"] == 0] = 0.0
        sample["prompt_disparity"][sample["prompt_mask"] == 0] = 0.0
        return sample


# class RandomDoubleLineSample:
#     def __init__(self, line_width_min=3, line_width_max=5, degree=15):
#         self.line_width_min = line_width_min
#         self.line_width_max = line_width_max
#         self.degree = degree

#     def __call__(self, sample):
#         pass


class RandomLine:

    def __call__(self, sample):
        lowres_depth = sample["lowres_depth"]
        if (lowres_depth > 0).sum() <= 100:
            lowres_depth = sample["depth"]
        if (lowres_depth > 0).sum() <= 100:
            return sample
        lowres_depth = lowres_depth[0].copy()

        H, W = lowres_depth.shape
        # randomly generate a image mask where it contains a random line pixel 1, and other pixels = 0
        # Create an empty mask
        mask = np.zeros((H, W), dtype=np.float32)

        # Get non-zero depth points
        nonzero_y, nonzero_x = np.where(lowres_depth > 0.0)
        if len(nonzero_y) == 0:
            # If no valid depth points, return original sample
            return sample

        # Randomly select two points to form a line
        idx1, idx2 = np.random.choice(len(nonzero_y), 2, replace=False)
        y1, x1 = nonzero_y[idx1], nonzero_x[idx1]
        y2, x2 = nonzero_y[idx2], nonzero_x[idx2]

        # Calculate line slope and intercept
        if x2 != x1:
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1

            # Extend line to image boundaries
            x_start, x_end = 0, W - 1
            y_start = int(slope * x_start + intercept)
            y_end = int(slope * x_end + intercept)

            # Clip y-coordinates to image boundaries
            if y_start < 0 or y_start >= H:
                # If y is out of bounds, calculate where the line intersects the top or bottom
                if y_start < 0:
                    y_start = 0
                    x_start = int((y_start - intercept) / slope)
                else:
                    y_start = H - 1
                    x_start = int((y_start - intercept) / slope)

            if y_end < 0 or y_end >= H:
                if y_end < 0:
                    y_end = 0
                    x_end = int((y_end - intercept) / slope)
                else:
                    y_end = H - 1
                    x_end = int((y_end - intercept) / slope)
        else:
            # Vertical line
            x_start = x_end = x1
            y_start, y_end = 0, H - 1

        # Calculate points along the extended line
        num_points = max(abs(x_end - x_start), abs(y_end - y_start)) * 2  # Ensure enough points for a smooth line
        t = np.linspace(0, 1, num_points)
        line_x = (x_start * (1 - t) + x_end * t).astype(int)
        line_y = (y_start * (1 - t) + y_end * t).astype(int)

        # Clip coordinates to image boundaries (for safety)
        line_x = np.clip(line_x, 0, W - 1)
        line_y = np.clip(line_y, 0, H - 1)
        # Create mask using numpy indexing
        valid_depth_points = lowres_depth[line_y, line_x] > 0.1
        mask[line_y[valid_depth_points], line_x[valid_depth_points]] = 1.0
        # Apply the mask to the depth image
        filtered_depth = lowres_depth * mask
        if mask.sum() > 2000:
            pass
        sample["lowres_depth"] = filtered_depth[None]  # Add channel dimension

        return sample
# split 9 ===================
# split 9 ===================
# split 9 ===================
# split 9 ===================

# class RandomDropFar:
#     def __init__(self, start_range, act_prob):
#         self.start_range = start_range
#         self.act_prob = act_prob

#     def __call__(self, sample):
#         if np.random.random() > self.act_prob:
#             return sample
#         prompt_depth = sample["prompt_depth"]
#         prompt_mask = sample["prompt_mask"]
#         prompt_values = prompt_depth[prompt_mask == 1]
#         far_range = np.random.random() * (1 - self.start_range) + self.start_range
#         start_clip_depth = np.percentile(prompt_values, far_range * 100)
#         max_depth = np.max(prompt_values)
#         # Calculate drop probability based on depth value
#         # The deeper the point, the higher the probability to drop it
#         np.zeros_like(prompt_mask)
#         # Only consider points that are in the far range (between start_clip_depth and max_depth)
#         far_points = (prompt_depth > start_clip_depth) & (prompt_mask == 1)
#         if np.any(far_points):
#             # Normalize depths to [0, 1] range for probability calculation
#             normalized_depths = (prompt_depth[far_points] - start_clip_depth) / (max_depth - start_clip_depth + EPS)
#             # Generate random values for each point
#             random_values = np.random.random(normalized_depths.shape)

#             # Points with random value less than normalized depth will be dropped
#             # This ensures deeper points have higher probability of being dropped
#             points_to_drop = random_values < normalized_depths

#             # Create temporary mask for indexing
#             temp_mask = np.zeros_like(prompt_mask)
#             temp_mask[far_points] = points_to_drop

#             # Update the prompt mask by removing the dropped points
#             sample["prompt_mask"] = prompt_mask * (1 - temp_mask)
#         return sample

class RandomNoise:
    def __init__(self, std, act_prob):
        self.std = std
        self.act_prob = act_prob

    def __call__(self, sample):
        if np.random.random() > self.act_prob:
            return sample
        rand_noise = np.random.randn(*sample["prompt_depth"].shape) * self.std
        prompt_depth = sample["prompt_depth"] + rand_noise * sample["prompt_depth"]
        prompt_mask = np.logical_and(sample["prompt_mask"], prompt_depth > EPS).astype(np.uint8)
        if prompt_mask.sum() <= 1000:
            return sample
        sample["prompt_depth"] = prompt_depth
        sample["prompt_mask"] = prompt_mask
        if prompt_mask.sum() >= 100:
            sample["prompt_disparity"][prompt_mask == 1] = 1.0 / (
                np.clip(prompt_depth[prompt_mask == 1], a_min=1e-3, a_max=None)
            )
        return sample

class RandomDropPatch:
    def __init__(self, scales=[3, 4], probs=[0.5, 0.5], act_prob=0.5):
        self.scales = scales
        self.probs = probs
        self.act_prob = act_prob

    def __call__(self, sample):
        if np.random.random() > self.act_prob:
            return sample
        if sample["prompt_mask"].sum() <= 10:
            return sample
        # print("Drop patch starting", sample['prompt_mask'].sum())
        scale = np.random.choice(self.scales, p=self.probs)
        height, width = sample["prompt_depth"].shape[1:]
        patch_h, patch_w = height // scale, width // scale
        num_patch = np.random.randint(1, scale * scale // 2)
        drop_mask = np.ones_like(sample["prompt_mask"])
        for _ in range(num_patch):
            h_start = np.random.randint(0, height - 1)
            w_start = np.random.randint(0, width - 1)
            drop_mask[
                :,
                max(h_start - patch_h // 2, 0) : min(h_start + patch_h // 2, height - 1),
                max(w_start - patch_w // 2, 0) : min(w_start + patch_w // 2, width - 1),
            ] = 0
        sample["prompt_mask"] = np.logical_and(sample["prompt_mask"], drop_mask).astype(np.uint8)
        sample["prompt_depth"][sample["prompt_mask"] == 0] = 0.0
        sample["prompt_disparity"][sample["prompt_mask"] == 0] = 0.0
        # print("Drop patch ending", sample['prompt_mask'].sum())
        return sample

class RandomDropFar:
    def __init__(self, drop_far=[0.5, 0.9], act_prob=0.5):
        self.drop_far = drop_far
        self.act_prob = act_prob

    def __call__(self, sample):
        if np.random.random() > self.act_prob:
            return sample
        if sample["prompt_mask"].sum() <= 10:
            return sample
        # print("Drop far starting", sample['prompt_mask'].sum())
        start_drop = np.random.random() * (self.drop_far[1] - self.drop_far[0]) + self.drop_far[0]
        depth_drop = np.percentile(sample["depth"][sample["mask"] != 0], start_drop * 100)
        sample["prompt_mask"] = np.logical_and(sample["prompt_mask"], sample["prompt_depth"] < depth_drop).astype(
            np.uint8
        )
        sample["prompt_depth"][sample["prompt_mask"] == 0] = 0.0
        sample["prompt_disparity"][sample["prompt_mask"] == 0] = 0.0
        # print("Drop far ending", sample['prompt_mask'].sum())
        return sample


class DropAllPrompt:

    def __call__(self, sample):
        sample["prompt_mask"] = np.zeros_like(sample["prompt_mask"])
        sample["prompt_depth"] = np.zeros_like(sample["prompt_depth"])
        sample["prompt_disparity"] = np.zeros_like(sample["prompt_disparity"])
        return sample
# split 10 ===================
# split 10 ===================



