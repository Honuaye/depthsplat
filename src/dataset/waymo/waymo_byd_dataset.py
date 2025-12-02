@dataclass
class WaymoBydDatasetCfg:
    name: Literal["waymobyd"]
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

class WaymoBydDataset(Dataset):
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
        
        self.ORIGINAL_SIZE = [[1200, 1920], [1200, 1920], [1200, 1920], [1200, 1920], [1200, 1920], [2160, 3840], [2160, 3840]]  # cam_id: 0 1 2 3 4 5 6
        #   
        # torch.from_numpy = torchvision.transforms.Compose([
        #     torchvision.transforms.ToTensor()
        # ])

# 其它代码相同

    def create_all_filelist(self, scene_id, start_timestep, end_timestep):
        """
        Create file lists for all data files.
        e.g., img files, feature files, etc.
        """
        # ---- define camera list ---- #
        # 0: front, 1: front_left, 2: front_right, 3: side_left, 4: side_right
        if self.num_cams == 1:
            # self.camera_list = [0]
            self.camera_list = [5]
        elif self.num_cams == 3:
            self.camera_list = [1, 0, 2]
        elif self.num_cams == 5:
            self.camera_list = [3, 1, 0, 2, 4]
        elif self.num_cams == 7:
            self.camera_list = [3, 1, 0, 2, 4, 5, 6]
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
            all_filepaths = os.path.join(self.data_path, str(scene_id).zfill(3), 'images', "*.jpg") # "*.{png,jpg}"
            image_filenames_all = glob.glob(all_filepaths)
            num_frames_all = len(image_filenames_all) // 7 # 7 cameras
            end_timestep = num_frames_all - 1
        # Note: we assume all the files in waymo dataset are synchronized
        for t in range(start_timestep, end_timestep + 1):
            for cam_idx in self.camera_list:
                img_filepath = os.path.join(self.data_path, str(scene_id).zfill(3), "images", f"{t:03d}_{cam_idx}.jpg") 
                dynamic_mask_filepath = os.path.join(self.data_path, str(scene_id).zfill(3), "dynamic_masks/all", f"{t:03d}_{cam_idx}.png")
                lidar_depth_filepath = os.path.join(self.data_path, str(scene_id).zfill(3), "lidar_depth", f"{t:03d}_{cam_idx}.npy")
                img_filepaths.append(img_filepath)
                dynamic_mask_filepaths.append(dynamic_mask_filepath)
                lidar_depth_filepaths.append(lidar_depth_filepath)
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
        start_timestep = int(start_filename.split('.')[0][:3])
        end_timestep = int(end_filename.split('.')[0][:3])
        
        # to store per-camera intrinsics and extrinsics
        _intrinsics = []
        cam_to_egos = []
        for i in range(self.num_cams):
            # load camera intrinsics
            # 1d Array of [f_u, f_v, c_u, c_v, k{1, 2}, p{1, 2}, k{3}].
            # ====!! we did not use distortion parameters for simplicity !!====
            # to be improved!!
            cam_valid = self.camera_list[i]
            intrinsic = np.loadtxt(
                os.path.join(data_path.replace("images", "intrinsics"), f"{cam_valid}.txt")
            )
            fx, fy, cx, cy = intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]
            # normalize intrinsics w.r.t. ORIGINAL_SIZE
            # Use normalized intrinsics, which will be scaled back to a specific resolution in diff-gaussian-rasterization_ms
            # https://github.com/donydchen/mvsplat/issues/28
            # submodules/diff-gaussian-rasterization_ms/cuda_rasterizer/rasterizer_impl.cu#L228
            fx, fy = (
                fx / self.ORIGINAL_SIZE[cam_valid][1],
                fy / self.ORIGINAL_SIZE[cam_valid][0],
            )
            cx, cy = (
                cx / self.ORIGINAL_SIZE[cam_valid][1],
                cy / self.ORIGINAL_SIZE[cam_valid][0],
            )
            intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            _intrinsics.append(intrinsic)

            # load camera extrinsics
            cam_to_ego = np.loadtxt(
                os.path.join(data_path.replace("images", "extrinsics"), f"{cam_valid}.txt")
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
        # print("ego start end", start_timestep, end_timestep)
        for t in range(start_timestep, end_timestep+1):
            ego_to_world_current_path = os.path.join(data_path.replace("images", "ego_pose"), f"{t:03d}.txt")
            ego_to_world_current = np.loadtxt(ego_to_world_current_path)
            # compute ego_to_world transformation
            # ego_to_world = np.linalg.inv(ego_to_world_start) @ ego_to_world_current # TODO: To align with streetgs, so we temporarily just use the current ego pose
            ego_frame_poses.append(ego_to_world_current)
            
            for i,cam_id in enumerate(self.camera_list):
                cam_ids.append(cam_id)
                # transformation:
                #   (opencv_cam -> waymo_cam -> waymo_ego_vehicle) -> current_world
                ego_cam_pose_path = os.path.join(data_path.replace("images", "ego_pose"), f"{t:06d}_{cam_id}.txt")
                if os.path.exists(ego_cam_pose_path):
                    ego_cam_pose = np.loadtxt(ego_cam_pose_path)
                else:
                    ego_cam_pose = ego_to_world_current
                ego_cam_poses.append(torch.from_numpy(ego_cam_pose).float())
                # cam2world = ego_cam_pose @ cam_to_egos[cam_id]
                cam2world = ego_cam_pose @ cam_to_egos[i] # only for one
                cam_to_worlds.append(torch.from_numpy(cam2world).float())
                # intrinsics.append(torch.from_numpy(_intrinsics[cam_id]).float())
                intrinsics.append(torch.from_numpy(_intrinsics[i]).float())
                # ===! we use time indices as the timestamp for waymo dataset for simplicity
                # ===! we can use the actual timestamps if needed
                # to be improved
                timestamps.append(t - start_timestep)
                timesteps.append(t - start_timestep)

        # intrinsics = torch.from_numpy


