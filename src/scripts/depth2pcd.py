# python src/scripts/depth2pcd.py --depth_path data/vipe/waymo_002/images.zip --image_path data/waymo/processed/training/002/images/000000_0.png --intrinsics_path data/waymo/processed/training/002/intrinsics/0.txt --output_path vipe_002.ply
# python src/scripts/depth2pcd.py --depth_path data/vipe/realadsim/312/lidar_depth/000000_0.npy --image_path data/vipe/realadsim/312/images/000000_0.png --intrinsics_path data/vipe/realadsim/312/intrinsics/0.txt --output_path vipe.ply
import os
from os.path import join
import imageio
import numpy as np
import open3d as o3d
from tqdm.auto import tqdm
import argparse
import zipfile
from pathlib import Path
import torch
import logging
try:
    import OpenEXR
except ImportError:
    OpenEXR = None

# Dataset configurations
DATASET_CONFIGS = {
    'waymo': {
        'original_size': (1280, 1920),  # (height, width)
        'intrinsics': (2086.0056, 2086.0056, 957.8002, 641.8963),  # (fx, fy, cx, cy)
        'crop_width': 672  # Crop width for waymo
    },
    'kitti': {
        'original_size': (375, 1242),  # (height, width)
        'intrinsics': (721.54, 721.54, 609.56, 172.85),  # (fx, fy, cx, cy)
        'crop_width': 672  # Crop width for kitti (same as depth data width)
    },
    'dl3dv': {
        'original_size': (2160, 3840),  # (height, width)
        'intrinsics': (1728.0443039071617, 1730.081128808712, 1920.0, 1080.0),  # (fx, fy, cx, cy)
        'crop_width': 672
    },
    'hypersim': {
        'original_size': (768, 1024),  # (height, width)
        'intrinsics': (886.81, 886.81, 512.0, 384.0),  # (fx, fy, cx, cy)
        'crop_width': 672
    }
}

def depth2pcd(
    depth,
    ixt,
    depth_min=None,
    depth_max=None,
    color=None,
    ext=None,
    conf=None,
    ret_pcd=False,
    clip_box=None,
    ret_mask=False,
):
    height, width = depth.shape
    x = np.arange(0, width)
    y = np.arange(0, height)
    xx, yy = np.meshgrid(x, y)
    xx = xx.reshape(-1)
    yy = yy.reshape(-1)
    zz = depth.reshape(-1)
    mask = np.ones_like(xx, dtype=np.bool_)
    if depth_min is not None:
        mask &= zz >= depth_min
    if depth_max is not None:
        mask &= zz <= depth_max
    if conf is not None:
        mask &= conf.reshape(-1) == 2
    # xx = xx[mask]
    # yy = yy[mask]
    # zz = zz[mask]
    pcd = np.stack([xx, yy, np.ones_like(xx)], axis=1)
    pcd = pcd * zz[:, None]
    pcd = np.dot(pcd, np.linalg.inv(ixt).T)
    if ext is not None:
        pcd = np.concatenate([pcd, np.ones((pcd.shape[0], 1))], axis=1)
        pcd = np.dot(pcd, np.linalg.inv(ext).T)
    new_mask = np.logical_and(np.ones_like(pcd[:, 0]).astype(np.bool_), mask.reshape(-1))
    if clip_box is not None:
        assert len(clip_box) == 6
        for i, val in enumerate(clip_box):
            if val is None:
                continue
            if i == 0:
                new_mask &= pcd[:, 0] <= val
            elif i == 1:
                new_mask &= pcd[:, 1] <= val
            elif i == 2:
                new_mask &= pcd[:, 2] <= val
            elif i == 3:
                new_mask &= pcd[:, 0] >= val
            elif i == 4:
                new_mask &= pcd[:, 1] >= val
            elif i == 5:
                new_mask &= pcd[:, 2] >= val
    if color is not None:
        if color.dtype == np.uint8:
            color = color.astype(np.float32) / 255.0
        if ret_pcd:
            import open3d as o3d

            points = pcd
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[:, :3][new_mask])
            pcd.colors = o3d.utility.Vector3dVector(color.reshape(-1, 3)[mask][new_mask])
        else:
            return pcd[:, :3][new_mask], color.reshape(-1, 3)[mask][new_mask]
    else:
        if ret_pcd:
            import open3d as o3d

            points = pcd
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[:, :3][new_mask])
            if ret_mask:
                return pcd, new_mask
        else:
            return pcd[:, :3][new_mask]
    return pcd

def process_dataset(dataset_name, base_path):
    """Process a specific dataset for point cloud visualization"""
    
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset {dataset_name} not supported. Available datasets: {list(DATASET_CONFIGS.keys())}")
    
    config = DATASET_CONFIGS[dataset_name]
    
    # Setup paths
    input_vis = join(base_path, dataset_name, "vis_depth")
    input_depth = join(base_path, dataset_name, "orig_pred")
    output_dir = join(base_path, dataset_name, "vis_pcd")
    
    # Check if input directories exist
    if not os.path.exists(input_vis):
        print(f"Warning: {input_vis} does not exist. Skipping {dataset_name}.")
        return
    if not os.path.exists(input_depth):
        print(f"Warning: {input_depth} does not exist. Skipping {dataset_name}.")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get intrinsic parameters
    fx, fy, cx, cy = config['intrinsics']
    original_size = config['original_size']
    crop_width = config['crop_width']
    
    print(f"Processing {dataset_name} dataset...")
    print(f"Original size: {original_size}")
    print(f"Intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    print(f"Input vis: {input_vis}")
    print(f"Input depth: {input_depth}")
    print(f"Output dir: {output_dir}")
    
    raise NotImplementedError("批量处理已禁用。请使用单张图片和深度图处理模式。")

def read_depth_artifacts(zip_file_path: Path):
    """
    Read metric depth from zipped exr files. 返回 (frame_idx, depth_tensor)
    """
    valid_width, valid_height = 0, 0
    with zipfile.ZipFile(zip_file_path, "r") as z:
        for file_name in sorted(z.namelist()):
            frame_idx = int(file_name.split(".")[0])
            with z.open(file_name) as f:
                try:
                    exr = OpenEXR.InputFile(f)
                except OSError:
                    logging.warning(f"Failed to load EXR file {zip_file_path}-{file_name}. Returning all nan maps.")
                    assert valid_width > 0 and valid_height > 0
                    yield (
                        frame_idx,
                        torch.full(
                            (valid_height, valid_width),
                            float("nan"),
                            dtype=torch.float32,
                        ),
                    )
                    continue
                header = exr.header()
                dw = header["dataWindow"]
                valid_width = width = dw.max.x - dw.min.x + 1
                valid_height = height = dw.max.y - dw.min.y + 1
                channels = exr.channels(["Z"])
                depth_data = np.frombuffer(channels[0], dtype=np.float16).reshape((height, width))
                yield frame_idx, torch.from_numpy(depth_data.copy()).float()

# split 1 ============
# split 1 ============
# split 1 ============
# split 1 ============

def main_simple():
    parser = argparse.ArgumentParser(description="Generate point cloud from depth, image, and intrinsics file")
    parser.add_argument("--depth_path", type=str, required=True, help="Path to depth map (.npy/.npz/.png)")
    parser.add_argument("--image_path", type=str, required=True, help="Path to image file (png/jpg)")
    parser.add_argument("--intrinsics_path", type=str, required=True, help="Path to intrinsics file (txt/yaml/npy)")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save output point cloud (.ply)")
    args = parser.parse_args()

    # 读取深度
    if args.depth_path.endswith('.npz'):
        depth_data = np.load(args.depth_path)['data']
    elif args.depth_path.endswith('.npy'):
        depth_dict = np.load(args.depth_path, allow_pickle=True).item()
        depth_data = np.zeros_like(depth_dict["mask"]).astype(np.float32)
        depth_data[depth_dict["mask"]] = depth_dict["value"]
    elif args.depth_path.endswith('.zip'):
        # 只取第一个frame
        if OpenEXR is None:
            raise ImportError('需要安装OpenEXR库以读取zip内exr文件')
        zip_path = Path(args.depth_path)
        depth_iter = read_depth_artifacts(zip_path)
        try:
            frame_idx, depth_tensor = next(depth_iter)
        except StopIteration:
            raise RuntimeError('zip文件内无有效exr文件')
        depth_data = depth_tensor.numpy()
    else:
        depth_data = imageio.imread(args.depth_path)
        if depth_data.ndim == 3:
            depth_data = depth_data[..., 0]

    # 读取图片
    img = imageio.imread(args.image_path)

    from PIL import Image
    img_pil = Image.fromarray(img)
    img_resized = np.array(img_pil.resize((depth_data.shape[1], depth_data.shape[0]), Image.BILINEAR))
    if img_resized.ndim == 2:
        img_resized = np.stack([img_resized]*3, axis=-1)
    elif img_resized.shape[2] == 4:
        img_resized = img_resized[..., :3]

    # 读取内参
    intrinsic = np.loadtxt(args.intrinsics_path)
    fx, fy, cx, cy = intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]

    ixt = np.eye(3)
    ixt[0, 0], ixt[1, 1], ixt[0, 2], ixt[1, 2] = fx, fy, cx, cy

    # 生成点云
    pcd = depth2pcd(depth_data, ixt, color=img_resized, ret_pcd=True)

    # 保存点云
    if args.output_path is None:
        out_name = os.path.splitext(args.image_path)[0] + '.ply'
        args.output_path = out_name
    o3d.io.write_point_cloud(args.output_path, pcd)
    print(f"Saved point cloud to {args.output_path}")

# 保留原main入口
def main():
    parser = argparse.ArgumentParser(description="Generate point cloud visualization from depth maps")
    parser.add_argument("--dataset", type=str, choices=['waymo', 'kitti', 'dl3dv', 'hypersim'], required=False,
                        help="Dataset to process (waymo, kitti, dl3dv, hypersim)")
    parser.add_argument("--depth_path", type=str, required=True,
                        help="Path to the depth map file (npy or png)")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to the image file (png/jpg)")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save the output point cloud (.ply)")
    parser.add_argument("--intrinsics_path", type=str, required=False,
                        help="Path to intrinsics file (txt/yaml/npy)")
    args = parser.parse_args()

    if args.intrinsics_path:
        # 走简易入口
        import sys
        sys.argv = [sys.argv[0]] + [f'--depth_path={args.depth_path}', f'--image_path={args.image_path}', f'--intrinsics_path={args.intrinsics_path}'] + ([f'--output_path={args.output_path}'] if args.output_path else [])
        main_simple()
        return

    # 兼容原有dataset模式
    if not args.dataset:
        raise ValueError('未指定dataset或intrinsics_path')
    config = DATASET_CONFIGS[args.dataset]
    fx, fy, cx, cy = config['intrinsics']
    original_size = config['original_size']

    # Load depth
    if args.depth_path.endswith('.npz'):
        depth_data = np.load(args.depth_path)['data']
    elif args.depth_path.endswith('.npy'):
        depth_data = np.load(args.depth_path)
    else:
        depth_data = imageio.imread(args.depth_path)
        if depth_data.ndim == 3:
            depth_data = depth_data[..., 0]

    # Load image
    img = imageio.imread(args.image_path)
    if img.shape[0] == 504:
        img = img[:, :672]
    from PIL import Image
    img_pil = Image.fromarray(img)
    img_resized = np.array(img_pil.resize((depth_data.shape[1], depth_data.shape[0]), Image.BILINEAR))
    if img_resized.ndim == 2:
        img_resized = np.stack([img_resized]*3, axis=-1)
    elif img_resized.shape[2] == 4:
        img_resized = img_resized[..., :3]

    # Calculate scaling factors
    orig_h, orig_w = DATASET_CONFIGS[args.dataset]['original_size']
    new_h, new_w = depth_data.shape
    scale_h = new_h / orig_h
    scale_w = new_w / orig_w

    # Scale intrinsics
    fx_new = fx * scale_w
    fy_new = fy * scale_h
    cx_new = cx * scale_w
    cy_new = cy * scale_h

    # Create intrinsic matrix
    ixt = np.eye(3)
    ixt[0, 0], ixt[1, 1], ixt[0, 2], ixt[1, 2] = fx_new, fy_new, cx_new, cy_new

    # Generate point cloud
    pcd = depth2pcd(
        depth_data,
        ixt,
        color=img_resized,
        ret_pcd=True
    )

    # Save point cloud
    if args.output_path is None:
        out_name = os.path.splitext(args.image_path)[0] + '.ply'
        args.output_path = out_name
    o3d.io.write_point_cloud(args.output_path, pcd)
    print(f"Saved point cloud to {args.output_path}")

if __name__ == "__main__":
    main()



