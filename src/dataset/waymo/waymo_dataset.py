import os
import torch
import cv2
import h5py
import numpy as np
import glob
import hydra
import torchvision
import numpy as np

from typing import Literal
from dataclasses import dataclass
from pathlib import Path
from omegaconf import DictConfig
from PIL import Image
from einops import rearrange, repeat
from torch.utils.data import Dataset

from ..shims.augmentation_shim import apply_augmentation_shim
from src.misc.logger import Log

EPS = 1e-6

@dataclass
class WaymoDatasetCfg:
    name: Literal["waymo"]
    data_path: Path
    # load_size: list[int]
    num_cams: int
    num_frames: int
    context_ids: list[int]
    target_ids: list[int]
    split_file: Path 
    eval_scene_id: list[int]
    # test_scene_ids_list: list[int]
    background_color: list[float]
    transforms: list = None

class WaymoDataset(Dataset):
    def __init__(
            self,
            mode,
            cfg,
    ):
        super().__init__()
        self.dataset_name = cfg.name
        self.mode = mode
        self.data_path = cfg.data_path
        self.num_cams = cfg.num_cams
        self.num_frames = cfg.num_frames
        
        self.context_ids = cfg.context_ids
        self.target_ids = cfg.target_ids
        
        self.transforms = getattr(cfg, "transforms", [])

        assert self.num_cams==1
        
        self.ORIGINAL_SIZE = [[1280, 1920], [1280, 1920], [1280, 1920], [884, 1920], [884, 1920]]  # cam_id: 0 1 2 3 4
        
        # torch.from_numpy = torchvision.transforms.Compose([
        #     torchvision.transforms.ToTensor()
        # ])

        self.build_transforms(self.transforms)

        # parse the split file
        split_file = open(cfg.split_file, "r").readlines()[1:]
        scene_ids_list = [int(line.strip().split(",")[0]) for line in split_file]
        start_timestep = [int(line.strip().split(",")[2]) for line in split_file]
        end_timestep = [int(line.strip().split(",")[3]) for line in split_file]
        
        eval_start_timestep = []
        eval_end_timestep = []
        for eval_scene in cfg.eval_scene_id:
            if eval_scene in scene_ids_list:
                id = scene_ids_list.index(eval_scene)
                eval_start_timestep.append(start_timestep[id])
                eval_end_timestep.append(end_timestep[id])
                del scene_ids_list[id]
                del start_timestep[id]
                del end_timestep[id]
        
        scene_ids_list = cfg.eval_scene_id if self.mode!="train" else scene_ids_list
        start_timestep = eval_start_timestep if self.mode!="train" else start_timestep
        end_timestep = eval_end_timestep if self.mode!="train" else end_timestep
        self.all_datas = []
        self.all_ego_frame_poses = {}  # scene_id -> (timesteps, 4, 4)
        for l_id, scene_id in enumerate(scene_ids_list):
            img_filepaths, dynamic_mask_filepaths, lidar_depth_filepaths = self.create_all_filelist(scene_id, start_timestep[l_id], end_timestep[l_id])
            
            # creat frame
            # step = 1 if mode=="train" else cfg.num_frames
            step = 1
            for frame_id in range(0, len(img_filepaths) - 1, step):
                
                self.all_datas.append(
                    {
                        "scene_id": scene_id,
                        "img_filepaths": img_filepaths[frame_id:frame_id+cfg.num_frames*cfg.num_cams],
                        "dynamic_mask_filepaths": dynamic_mask_filepaths[frame_id:frame_id+cfg.num_frames*cfg.num_cams],
                        "lidar_depth_filepaths": lidar_depth_filepaths[frame_id:frame_id+cfg.num_frames*cfg.num_cams]
                    }
                )
            intrinsics, cam_to_worlds, ego_frame_poses, ego_cam_poses = self.load_calibrations(img_filepaths)
            self.all_ego_frame_poses[scene_id] = np.stack([np.array(pose, dtype=np.float32) for pose in ego_frame_poses], axis=0)  # (timesteps, 4, 4)

    def build_transforms(self, transforms):
        """
        Build the transformation pipeline for data augmentation.
        If no transforms are specified in config, use identity function.
        Otherwise, compose all transforms and log the transformation layers.
        """
        # Get transforms from config or use empty list as default

        # If no transforms specified, use identity function
        if len(transforms) == 0:
            self.transform = lambda x: x
            return

        # Prepare log message for transform layers
        log_str = f"{self.dataset_name} transform layers: \n"
        compose_transforms = []
        for idx, transform in enumerate(transforms):
            # Add newline after each transform except the last one
            log_str += (str(transform) + "\n") if idx != len(transforms) - 1 else str(transform)
            if isinstance(transform, dict) or isinstance(transform, DictConfig):
                transform = hydra.utils.instantiate(transform)
            compose_transforms.append(transform)

        # Log the transform layers
        Log.info(log_str)

        # Create the transform pipeline using torchvision's Compose
        self.transform = torchvision.transforms.Compose(compose_transforms)
# split 1 =====================
# split 1 =====================
# split 1 =====================
# split 1 =====================

    def create_all_filelist(self, scene_id, start_timestep, end_timestep):
        """
        Create file lists for all data files.
        e.g., img files, feature files, etc.
        """
        # ---- define camera list ---- #
        # 0: front, 1: front_left, 2: front_right, 3: side_left, 4: side_right
        if self.num_cams == 1:
            self.camera_list = [0]
        elif self.num_cams == 3:
            self.camera_list = [1, 0, 2]
        elif self.num_cams == 5:
            self.camera_list = [3, 1, 0, 2, 4]
        else:
            raise NotImplementedError(
                f"num_cams: {self.num_cams} not supported for waymo dataset"
            )

        # ---- define filepaths ---- #
        img_filepaths = []
        intrin_filepaths, extrin_filepaths, egop_filepaths = [], [], []
        dynamic_mask_filepaths, lidar_depth_filepaths = [], []
        
        if self.mode == "test":
            start_timestep = 0
            end_timestep = -1
        if end_timestep == -1:
            all_filepaths = os.path.join(self.data_path, str(scene_id).zfill(3), 'images', "*.png")
            image_filenames_all = glob.glob(all_filepaths)
            num_frames_all = len(image_filenames_all) // 5 # 5 cameras
            end_timestep = num_frames_all - 1

        # Note: we assume all the files in waymo dataset are synchronized
        for t in range(start_timestep, end_timestep + 1):
            for cam_idx in self.camera_list:
                img_filepaths.append(
                    os.path.join(self.data_path, str(scene_id).zfill(3), "images", f"{t:06d}_{cam_idx}.png")
                )
                dynamic_mask_filepaths.append(
                    os.path.join(
                        self.data_path, str(scene_id).zfill(3), "dynamic_mask", f"{t:06d}_{cam_idx}.png"
                    )
                )
                lidar_depth_filepaths.append(
                    os.path.join(self.data_path, str(scene_id).zfill(3), "lidar_depth", f"{t:06d}_{cam_idx}.npy")
                )
        
        return img_filepaths, dynamic_mask_filepaths, lidar_depth_filepaths

    def load_calibrations(self, img_filepaths):
        """
        Load the camera intrinsics, extrinsics, timestamps, etc.
        Compute the camera-to-world matrices, ego-to-world matrices, etc.
        """
        # extract calib path and timestep
        start_filepath, end_filepath = img_filepaths[0], img_filepaths[-1]
        data_path, start_filename = os.path.split(start_filepath)
        _, end_filename = os.path.split(end_filepath)
        start_timestep = int(start_filename.split('.')[0][:6])
        end_timestep = int(end_filename.split('.')[0][:6])
        
        # to store per-camera intrinsics and extrinsics
        _intrinsics = []
        cam_to_egos = []
        for i in range(self.num_cams):
            # load camera intrinsics
            # 1d Array of [f_u, f_v, c_u, c_v, k{1, 2}, p{1, 2}, k{3}].
            # ====!! we did not use distortion parameters for simplicity !!====
            # to be improved!!
            intrinsic = np.loadtxt(
                os.path.join(data_path.replace("images", "intrinsics"), f"{i}.txt")
            )
            fx, fy, cx, cy = intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]
            # normalize intrinsics w.r.t. ORIGINAL_SIZE
            # Use normalized intrinsics, which will be scaled back to a specific resolution in diff-gaussian-rasterization_ms
            # https://github.com/donydchen/mvsplat/issues/28
            # submodules/diff-gaussian-rasterization_ms/cuda_rasterizer/rasterizer_impl.cu#L228
            fx, fy = (
                fx / self.ORIGINAL_SIZE[i][1],
                fy / self.ORIGINAL_SIZE[i][0],
            )
            cx, cy = (
                cx / self.ORIGINAL_SIZE[i][1],
                cy / self.ORIGINAL_SIZE[i][0],
            )
            intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            _intrinsics.append(intrinsic)

            # load camera extrinsics
            cam_to_ego = np.loadtxt(
                os.path.join(data_path.replace("images", "extrinsics"), f"{i}.txt")
            )
            # opencv coordinate system: x right, y down, z front
            cam_to_egos.append(cam_to_ego)

        # compute per-image poses and intrinsics
        cam_to_worlds, ego_frame_poses, ego_cam_poses = [], [], []
        intrinsics, cam_ids = [], []
        # ===! for waymo, we simplify timestamps as the time indices
        timestamps, timesteps = [], []

        # we tranform the camera poses w.r.t. the first timestep to make the translation vector of
        # the first ego pose as the origin of the world coordinate system.
        # ego_to_world_start = np.loadtxt(
        #     os.path.join(data_path.replace("images", "ego_pose"), f"{start_timestep:06d}.txt")
        # )
        for t in range(start_timestep, end_timestep+1):
            ego_to_world_current = np.loadtxt(
                os.path.join(data_path.replace("images", "ego_pose"), f"{t:06d}.txt")
            )
            # compute ego_to_world transformation
            # ego_to_world = np.linalg.inv(ego_to_world_start) @ ego_to_world_current # TODO: To align with streetgs, so we temporarily just use the current ego pose
            ego_frame_poses.append(ego_to_world_current)
            
            for cam_id in self.camera_list:
                cam_ids.append(cam_id)
                # transformation:
                #   (opencv_cam -> waymo_cam -> waymo_ego_vehicle) -> current_world
                ego_cam_pose = np.loadtxt(
                    os.path.join(data_path.replace("images", "ego_pose"), f"{t:06d}_{cam_id}.txt")
                )
                ego_cam_poses.append(torch.from_numpy(ego_cam_pose).float())
                cam2world = ego_cam_pose @ cam_to_egos[cam_id]
                cam_to_worlds.append(torch.from_numpy(cam2world).float())
                intrinsics.append(torch.from_numpy(_intrinsics[cam_id]).float())
                # ===! we use time indices as the timestamp for waymo dataset for simplicity
                # ===! we can use the actual timestamps if needed
                # to be improved
                timestamps.append(t - start_timestep)
                timesteps.append(t - start_timestep)

        # intrinsics = torch.from_numpy(np.stack(intrinsics, axis=0)).float()
        # cam_to_worlds = torch.from_numpy(np.stack(cam_to_worlds, axis=0)).float()
        # ego_to_worlds = torch.from_numpy(np.stack(ego_to_worlds, axis=0)).float()
        # cam_ids = torch.from_numpy(np.stack(cam_ids, axis=0)).long()

        # # the underscore here is important.
        # _timestamps = torch.from_numpy(np.stack(timestamps, axis=0)).float()
        # _timesteps = torch.from_numpy(np.stack(timesteps, axis=0)).long()
        
        return intrinsics, cam_to_worlds, ego_frame_poses, ego_cam_poses


# split 2 =====================
# split 2 =====================

    def load_rgb(self, img_filepath):
        """
        Load the RGB images if they are available. We cache the images in memory for faster loading.
        Note this can be memory consuming.
        """
        rgb = Image.open(img_filepath).convert("RGB")
        # # resize them to the load_size
        # rgb = rgb.resize(
        #     (self.load_size[1], self.load_size[0]), Image.BILINEAR
        # )

        # PIL to numpy
        rgb = np.array(rgb, dtype=np.float32) / 255.0
        return rgb

    def load_dynamic_mask(self, dynamic_mask_filepath):
        """
        Load the dynamic masks if they are available.
        """
        dyn_mask = Image.open(dynamic_mask_filepath).convert("L")
        # resize them to the load_size
        # dyn_mask = dyn_mask.resize(
        #     (self.load_size[1], self.load_size[0]), Image.BILINEAR
        # )
            
        return np.array(dyn_mask) > 0

    # def load_lidar_depth(self, lidar_depth_filepath):
    #     """
    #     Load the lidar depths if they are available.
    #     """
    #     depth = np.load(lidar_depth_filepath, allow_pickle=True)
    #     depth = dict(depth.item())
        
    #     _, filename = os.path.split(lidar_depth_filepath)
    #     cam_id = int(filename.split('.')[0].split('_')[-1])
    #     scaling_h = self.ORIGINAL_SIZE[cam_id][0] / self.load_size[0]
    #     scaling_w = self.ORIGINAL_SIZE[cam_id][1] / self.load_size[1]
        
    #     u,v = depth['mask'].nonzero()
    #     u, v = u//int(scaling_h), v//int(scaling_w)
    #     depth_ = np.zeros(self.load_size).astype(np.float32)
    #     depth_[u, v] = depth['value']
            
    #     return depth_

    def load_depth_disparity(self, lidar_depth_filepath, depth=None):
        """
        Read the depth map from the file path.
        return depth, depth_mask, disparity, disparity_mask
        """
        # reading depth values
        depth_dict = np.load(lidar_depth_filepath, allow_pickle=True).item()
        depth = np.zeros_like(depth_dict["mask"]).astype(np.float32)
        depth[depth_dict["mask"]] = depth_dict["value"]

        # parse depth
        if len(depth.shape) == 2:
            pass
        elif len(depth.shape) == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        else:
            raise ValueError(f"Invalid depth file: {lidar_depth_filepath}")

        # valid mask
        depth_mask = np.logical_and(np.logical_and(depth > EPS, ~np.isnan(depth)), (~np.isinf(depth)))

        if depth_mask.sum() == 0:
            Log.warn(f"No valid mask in the depth map of {lidar_depth_filepath}")
        if depth_mask.sum() != 0 and np.isnan(depth).sum() != 0:
            depth[np.isnan(depth)] = depth[depth_mask].max()
        if depth_mask.sum() != 0 and np.isinf(depth).sum() != 0:
            depth[np.isinf(depth)] = depth[depth_mask].max()

        # disparity
        disparity_mask = np.logical_and(depth_mask, depth > 0.01)
        disparity = np.zeros_like(depth)
        disparity[disparity_mask] = 1.0 / depth[disparity_mask]
        return depth, depth_mask.astype(np.uint8), disparity, disparity_mask.astype(np.uint8)

    def read_prompt_depth(self, depth, depth_mask, disparity, disparity_mask):
        prompt_mask = np.logical_and(
            np.logical_and(np.logical_and(depth_mask == 1, disparity_mask == 1), depth > 0.0), disparity > 0.0
        ).astype(np.uint8)
        prompt_depth = depth.copy()
        prompt_disparity = disparity.copy()
        prompt_depth[prompt_mask == 0] = 0.0
        prompt_disparity[prompt_mask == 0] = 0.0

        # if self.mode == "train":
        #     edge_mask = create_edge_mask(prompt_depth, edge_width=4, canny_lower=10, canny_upper=200)
        #     prompt_mask_ = np.logical_and(prompt_mask > 0, edge_mask > 0).astype(np.uint8)
        #     if prompt_mask_.sum() > 10000:
        #         prompt_mask = prompt_mask_

        return prompt_depth, prompt_disparity, prompt_mask
# split 3 =====================
# split 3 =====================

# split 3 =====================
# split 3 =====================
    def check_shape(self, rgb, dpt):
        assert rgb.shape[:2] == dpt.shape[:2], f"rgb.shape: {rgb.shape}, dpt.shape: {dpt.shape}"
        assert len(rgb.shape) == 3, f"rgb.shape: {rgb.shape}"
        assert len(dpt.shape) == 2, f"dpt.shape: {dpt.shape}"

    def __getitem__(self, index):
        scan = self.all_datas[index]
        
        img_filepaths = scan["img_filepaths"]
        dynamic_mask_filepaths = scan["dynamic_mask_filepaths"]
        lidar_depth_filepaths = scan["lidar_depth_filepaths"]
        
        images = []
        depths = []
        # depth_masks = []
        disparitys = []
        disparity_masks = []
        # prompt_depths = []
        prompt_disparitys = []
        prompt_masks = []

        near = []
        far = []
        dynamic_masks = []

        for i in range(len(img_filepaths)):
            rgb = self.load_rgb(img_filepaths[i])
            dyn_mask = self.load_dynamic_mask(dynamic_mask_filepaths[i])
            depth, depth_mask, disparity, disparity_mask = self.load_depth_disparity(lidar_depth_filepaths[i])
            
            self.check_shape(rgb, depth)
            
            sample = {
                "image": rgb,
                "depth": depth,
                "disparity": disparity,
                "disparity_mask": disparity_mask,
            }
            prompt_depth, prompt_disp, prompt_mask = self.read_prompt_depth(
                depth=depth, depth_mask=depth_mask, disparity=disparity, disparity_mask=disparity_mask
            )
            sample["prompt_mask"] = prompt_mask
            sample["prompt_disparity"] = prompt_disp
            sample["prompt_depth"] = prompt_depth

            sample = self.transform(sample)
            
            images.append(torch.from_numpy(sample["image"]))
            depths.append(torch.from_numpy(sample["depth"]))
            disparitys.append(torch.from_numpy(sample["disparity"]))
            disparity_masks.append(torch.from_numpy(sample["disparity_mask"]).float())
            prompt_disparitys.append(torch.from_numpy(sample["prompt_disparity"]))
            prompt_masks.append(torch.from_numpy(sample["prompt_mask"]))

            # depths.append(torch.from_numpy(depth).float())
            dynamic_masks.append(torch.from_numpy(dyn_mask).float())
            
            near.append(torch.tensor(depth[depth!=0].min(), dtype=torch.float32))
            far.append(torch.tensor(depth[depth!=0].max(), dtype=torch.float32))

        intrinsics, cam_to_worlds, ego_frame_poses, ego_cam_poses = self.load_calibrations(img_filepaths)

        data = {
            "context": {
                "extrinsics": torch.stack([cam_to_worlds[i] for i in self.context_ids]),
                "intrinsics": torch.stack([intrinsics[i] for i in self.context_ids]),
                "ego_cam_pose": torch.stack([ego_cam_poses[i] for i in self.context_ids]),
                "dynamic_mask": torch.stack([dynamic_masks[i] for i in self.context_ids]),
                "image": torch.stack([images[i] for i in self.context_ids]),
                "depth": torch.stack([depths[i] for i in self.context_ids]),
                "disparity": torch.stack([disparitys[i] for i in self.context_ids]),
                "disparity_mask": torch.stack([disparity_masks[i] for i in self.context_ids]),
                "prompt_disparity": torch.stack([prompt_disparitys[i] for i in self.context_ids]),
                "prompt_mask": torch.stack([prompt_masks[i] for i in self.context_ids]),
                "near": torch.stack([near[i] for i in self.context_ids]),
                "far": torch.stack([far[i] for i in self.context_ids]),
                "index": torch.tensor(self.context_ids),
                "image_name": [img_filepaths[i] for i in self.context_ids],
            },
            "target": {
                "extrinsics": torch.stack([cam_to_worlds[i] for i in self.target_ids]),
                "intrinsics": torch.stack([intrinsics[i] for i in self.target_ids]),
                "ego_cam_pose": torch.stack([ego_cam_poses[i] for i in self.target_ids]),
                "image": torch.stack([images[i] for i in self.target_ids]),
                "depth": torch.stack([depths[i] for i in self.target_ids]),
                "near": torch.stack([near[i] for i in self.target_ids]),
                "far": torch.stack([far[i] for i in self.target_ids]),
                "index": torch.tensor(self.target_ids),
                "image_name": [img_filepaths[i] for i in self.target_ids],
            },
            "scene": str(int(scan["scene_id"])),
        }
        
        # if self.mode == "train":
        #     data = apply_augmentation_shim(data)
        
        return data

    def __len__(self):
        return len(self.all_datas)

# split 4 =====================
# split 4 =====================


