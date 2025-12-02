# Modified from https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_hypersim.py
"""
Preprocess the Hypersim dataset with parallel processing for speed optimization.

This script reads camera parameters from a CSV file, converts an OpenGL-style
projection matrix into a camera intrinsic matrix, applies tone mapping, and
saves processed RGB images, depth maps, and camera metadata into an output
directory. Processing is done per scene and per camera view with multi-processing
for improved performance.

Features:
- Parallel processing of scenes and cameras
- Optimized file I/O operations
- Configurable number of worker processes
- Progress tracking with tqdm

Usage:
    python hypersim_converter.py --hypersim_dir /path/to/hypersim \
                                 --output_dir /path/to/processed_hypersim \
                                 --num_workers 8
"""

import argparse
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import imageio
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Ensure OpenEXR support for OpenCV.
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

def visualize_depth(
    depth: np.ndarray,
    depth_min=None,
    depth_max=None,
    percentile=2,
    ret_minmax=False,
    ret_type=np.uint8,
    cmap="plasma",
):
    """
    Visualize a depth map using a colormap.

    Args:
        depth: Input depth map array
        depth_min: Minimum depth value for normalization. If None, uses percentile
        depth_max: Maximum depth value for normalization. If None, uses percentile
        percentile: Percentile for min/max computation if not provided
        ret_minmax: Whether to return min/max depth values
        ret_type: Return array type (uint8 or float)
        cmap: Matplotlib colormap name to use

    Returns:
        Colored depth visualization as numpy array
        If ret_minmax=True, also returns depth_min and depth_max
    """
    valid_mask = np.logical_and(depth > 1e-3, depth < 1e3)
    if depth_min is None:
        if valid_mask.sum() > 0:
            depth_min = np.percentile(depth[valid_mask], percentile)
        else:
            depth_min = 0
    if depth_max is None:
        if valid_mask.sum() > 0:
            depth_max = np.percentile(depth[valid_mask], 100 - percentile)
        else:
            depth_max = 1
    if depth_min == depth_max:
        depth_min = depth_min - 1e-6
        depth_max = depth_max + 1e-6
    cm = matplotlib.colormaps[cmap]
    depth = ((depth - depth_min) / (depth_max - depth_min)).clip(0, 1)
    img_colored_np = cm(depth[None], bytes=False)[:, :, :, 0:3]  # value from 0 to 1
    if ret_type == np.uint8:
        img_colored_np = (img_colored_np[0] * 255.0).astype(np.uint8)
    elif ret_type == np.float32 or ret_type == np.float64:
        img_colored_np = img_colored_np[0]
    else:
        raise ValueError(f"Invalid return type: {ret_type}")
    # img_colored_np[~valid_mask] = 0
    if ret_minmax:
        return img_colored_np, depth_min, depth_max
    else:
        return img_colored_np

def get_parser():
    parser = argparse.ArgumentParser(
        description="Preprocess the Hypersim dataset by converting projection "
        "matrices, applying tone mapping, and saving processed outputs."
    )
    parser.add_argument(
        "--hypersim_dir",
        default="/path/to/hypersim",
        help="Root directory of the Hypersim dataset.",
    )
    parser.add_argument(
        "--output_dir",
        default="/path/to/processed_hypersim",
        help="Output directory for processed Hypersim data.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of worker processes. If None, uses all available CPU cores.",
    )
    parser.add_argument(
        "--scene_ids",
        nargs="*",
        default=None,
        help="List of scene IDs to process. If not set, process all scenes.",
    )
    return parser


def opengl_to_intrinsics(proj_matrix, width_pixels, height_pixels):
    # Extract parameters from the projection matrix.
    K00 = proj_matrix[0, 0] * width_pixels / 2.0
    K01 = -proj_matrix[0, 1] * width_pixels / 2.0
    K02 = (1.0 - proj_matrix[0, 2]) * width_pixels / 2.0
    K11 = proj_matrix[1, 1] * height_pixels / 2.0
    K12 = (1.0 + proj_matrix[1, 2]) * height_pixels / 2.0
    return np.array([[K00, K01, K02], [0.0, K11, K12], [0.0, 0.0, 1.0]])

# split 1 ==========
# split 1 ==========
# split 1 ==========
# split 1 ==========
def process_camera(args):
    """Process a single camera for a scene."""
    (rootdir, outdir, scene_name, camera_id, df_camera_parameters, 
     worldscale, gamma, inv_gamma, percentile, brightness_nth_percentile_desired) = args
    scene_outdir = os.path.join(outdir, scene_name)
    seq_dir = os.path.join(rootdir, scene_name)
    seq_detail_dir = os.path.join(seq_dir, "_detail")
    seq_images_dir = os.path.join(seq_dir, "images")
    
    # Get camera parameters for this scene
    df_ = df_camera_parameters.loc[scene_name]
    width_pixels = int(df_["settings_output_img_width"])
    height_pixels = int(df_["settings_output_img_height"])
    
    M_proj = np.array([
        [df_["M_proj_00"], df_["M_proj_01"], df_["M_proj_02"], df_["M_proj_03"]],
        [df_["M_proj_10"], df_["M_proj_11"], df_["M_proj_12"], df_["M_proj_13"]],
        [df_["M_proj_20"], df_["M_proj_21"], df_["M_proj_22"], df_["M_proj_23"]],
        [df_["M_proj_30"], df_["M_proj_31"], df_["M_proj_32"], df_["M_proj_33"]],
    ])
    
    camera_intrinsics = opengl_to_intrinsics(M_proj, width_pixels, height_pixels).astype(np.float32)
    if camera_intrinsics[0, 1] != 0:
        print(f"camera_intrinsics[0, 1] != 0: {camera_intrinsics[0, 1]}")
        return
    
    # Create output directories
    images_dir = os.path.join(scene_outdir, "images")
    depths_dir = os.path.join(scene_outdir, "depths")
    intrinsics_dir = os.path.join(scene_outdir, "intrinsics")
    extrinsics_dir = os.path.join(scene_outdir, "extrinsics")
    
    camera_dir = os.path.join(seq_detail_dir, camera_id)
    if not os.path.exists(camera_dir):
        print(f"{camera_dir} does not exist.")
        return
    
    color_dir = os.path.join(seq_images_dir, f"scene_{camera_id}_final_hdf5")
    geometry_dir = os.path.join(seq_images_dir, f"scene_{camera_id}_geometry_hdf5")
    if not (os.path.exists(color_dir) and os.path.exists(geometry_dir)):
        print(f"{color_dir} or {geometry_dir} does not exist.")
        return

    camera_positions_hdf5_file = os.path.join(camera_dir, "camera_keyframe_positions.hdf5")
    camera_orientations_hdf5_file = os.path.join(camera_dir, "camera_keyframe_orientations.hdf5")

    with h5py.File(camera_positions_hdf5_file, "r") as f:
        camera_positions = f["dataset"][:]
    with h5py.File(camera_orientations_hdf5_file, "r") as f:
        camera_orientations = f["dataset"][:]

    assert len(camera_positions) == len(camera_orientations), f"len(camera_positions)={len(camera_positions)} != len(camera_orientations)={len(camera_orientations)}"

    rgbs = sorted([f for f in os.listdir(color_dir) if f.endswith(".color.hdf5")])
    depths = sorted([f for f in os.listdir(geometry_dir) if f.endswith(".depth_meters.hdf5")])
    assert len(rgbs) == len(depths), f"len(rgbs)={len(rgbs)} != len(depths)={len(depths)}"
    exist_frame_ids = [int(f.split(".")[1]) for f in rgbs]
    valid_camera_positions = camera_positions[exist_frame_ids]
    valid_camera_orientations = camera_orientations[exist_frame_ids]

    for i, (rgb, depth) in enumerate(tqdm(zip(rgbs, depths), total=len(rgbs), desc=f"Camera {camera_id}")):
        frame_id = int(rgb.split(".")[1])
        assert frame_id == int(depth.split(".")[1]), f"frame_id={frame_id} != {int(depth.split('.')[1])}"
        
        render_entity = os.path.join(geometry_dir, depth.replace("depth_meters.hdf5", "render_entity_id.hdf5"))
        with h5py.File(os.path.join(color_dir, rgb), "r") as f:
            color = f["dataset"][:]
        with h5py.File(os.path.join(geometry_dir, depth), "r") as f:
            distance = f["dataset"][:]
        
        R_cam2world = valid_camera_orientations[i]
        R_cam2world = R_cam2world @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])  # OpenGL to OpenCV
        t_cam2world = valid_camera_positions[i] * worldscale
        T_cam2world = np.eye(4)
        T_cam2world[:3, :3] = R_cam2world
        T_cam2world[:3, 3] = t_cam2world

        if not np.isfinite(T_cam2world).all():
            print(f"frame_id={frame_id} T_cam2world is not finite.")
            continue

        focal = (camera_intrinsics[0, 0] + camera_intrinsics[1, 1]) / 2.0
        ImageplaneX = (
            np.linspace(
                (-0.5 * width_pixels) + 0.5,
                (0.5 * width_pixels) - 0.5,
                width_pixels,
            )
            .reshape(1, width_pixels)
            .repeat(height_pixels, 0)
            .astype(np.float32)[:, :, None]
        )
        ImageplaneY = (
            np.linspace(
                (-0.5 * height_pixels) + 0.5,
                (0.5 * height_pixels) - 0.5,
                height_pixels,
            )
            .reshape(height_pixels, 1)
            .repeat(width_pixels, 1)
            .astype(np.float32)[:, :, None]
        )
        ImageplaneZ = np.full([height_pixels, width_pixels, 1], focal, np.float32)
        Imageplane = np.concatenate([ImageplaneX, ImageplaneY, ImageplaneZ], axis=2)

        depth_map = distance / np.linalg.norm(Imageplane, axis=2) * focal

        with h5py.File(render_entity, "r") as f:
            render_entity_id = f["dataset"][:].astype(np.int32)
        assert (render_entity_id != 0).all()
        valid_mask = render_entity_id != -1

        if np.sum(valid_mask) == 0:
            scale = 1.0
        else:
            brightness = 0.3 * color[:, :, 0] + 0.59 * color[:, :, 1] + 0.11 * color[:, :, 2]
            brightness_valid = brightness[valid_mask]
            eps = 0.0001
            brightness_nth_percentile_current = np.percentile(brightness_valid.astype(np.float64), percentile)
            if brightness_nth_percentile_current < eps:
                scale = 0.0
            else:
                scale = np.power(brightness_nth_percentile_desired, inv_gamma) / brightness_nth_percentile_current

        color = np.power(np.maximum(scale * color, 0), gamma)
        color = np.clip(color, 0.0, 1.0)

        # {camera_id_num}_{frame_id:06d}.xxx
        camera_id_num = camera_id.split("_")[-1]
        base_name = f"{camera_id_num}_{frame_id:06d}"
        out_rgb_path = os.path.join(images_dir, base_name + ".png")
        out_depth_path = os.path.join(depths_dir, base_name + ".npy")
        out_intrinsics_path = os.path.join(intrinsics_dir, base_name + ".txt")
        out_extrinsics_path = os.path.join(extrinsics_dir, base_name + ".txt")
        Image.fromarray((color * 255).astype(np.uint8)).save(out_rgb_path)
        np.save(out_depth_path, depth_map.astype(np.float32))
        # save intrinsics as a 3x3 matrix, each row on a new line
        with open(out_intrinsics_path, "w") as f:
            for row in camera_intrinsics:
                f.write(" ".join(f"{v:.18e}" for v in row) + "\n")
        # save extrinsics as a 4x4 matrix, each row on a new line
        with open(out_extrinsics_path, "w") as f:
            for row in T_cam2world:
                f.write(" ".join(f"{v:.18e}" for v in row) + "\n")
        depth_vis = visualize_depth(depth_map)
        imageio.imwrite(out_depth_path.replace(".npy", ".jpg"), depth_vis)      
# split 2 ==========
# split 2 ==========
# split 2 ==========


def process_scene(args):
    rootdir, outdir, scene_name, num_workers = args
    scene_outdir = os.path.join(outdir, scene_name)
    os.makedirs(scene_outdir, exist_ok=True)
    seq_dir = os.path.join(rootdir, scene_name)
    seq_detail_dir = os.path.join(seq_dir, "_detail")
    seq_images_dir = os.path.join(seq_dir, "images")

    # Read global camera parameters from the CSV file.
    all_metafile = os.path.join(rootdir, "metadata_camera_parameters.csv")
    df_camera_parameters = pd.read_csv(all_metafile, index_col="scene_name")

    # Read world scale and camera IDs.
    worldscale = (
        pd.read_csv(
            os.path.join(seq_detail_dir, "metadata_scene.csv"),
            index_col="parameter_name",
        )
        .to_numpy()
        .flatten()[0]
        .astype(np.float32)
    )
    camera_ids = (
        pd.read_csv(
            os.path.join(seq_detail_dir, "metadata_cameras.csv"),
            header=None,
            skiprows=1,
        )
        .to_numpy()
        .flatten()
    )

    # Tone mapping parameters.
    gamma = 1.0 / 2.2  # Standard gamma correction exponent.
    inv_gamma = 1.0 / gamma
    percentile = 90  # Desired percentile brightness in the unmodified image.
    brightness_nth_percentile_desired = 0.8  # Desired brightness after scaling.

    # Create output directories
    images_dir = os.path.join(scene_outdir, "images")
    depths_dir = os.path.join(scene_outdir, "depths")
    intrinsics_dir = os.path.join(scene_outdir, "intrinsics")
    extrinsics_dir = os.path.join(scene_outdir, "extrinsics")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(depths_dir, exist_ok=True)
    os.makedirs(intrinsics_dir, exist_ok=True)
    os.makedirs(extrinsics_dir, exist_ok=True)

    # Prepare arguments for parallel processing of cameras
    camera_args = []
    for camera_id in camera_ids:
        camera_args.append((
            rootdir, outdir, scene_name, camera_id, df_camera_parameters,
            worldscale, gamma, inv_gamma, percentile, brightness_nth_percentile_desired
        ))

    # Process cameras in parallel
    with ProcessPoolExecutor(max_workers=min(num_workers, len(camera_ids))) as executor:
        futures = [executor.submit(process_camera, args) for args in camera_args]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error processing camera: {e}")

    print(f"Completed scene: {scene_name}")


def main():
    parser = get_parser()
    args = parser.parse_args()

    # Use placeholder paths to avoid personal/private information.
    rootdir = args.hypersim_dir  # e.g., '/path/to/hypersim'
    outdir = args.output_dir  # e.g., '/path/to/processed_hypersim'
    num_workers = args.num_workers if args.num_workers else multiprocessing.cpu_count()
    
    os.makedirs(outdir, exist_ok=True)

    if args.scene_ids is not None and len(args.scene_ids) > 0:
        scenes = args.scene_ids
    else:
        scenes = sorted(
            [f for f in os.listdir(rootdir) if os.path.isdir(os.path.join(rootdir, f))]
        )

    print(f"Found {len(scenes)} scenes to process")
    print(f"Using {num_workers} worker processes")

    # Prepare arguments for parallel processing of scenes
    scene_args = [(rootdir, outdir, scene, num_workers) for scene in scenes]

    # Process scenes in parallel
    with ProcessPoolExecutor(max_workers=min(num_workers, len(scenes))) as executor:
        futures = [executor.submit(process_scene, args) for args in scene_args]
        for future in tqdm(as_completed(futures), total=len(scenes), desc="Processing scenes"):
            try:
                future.result()
            except Exception as e:
                print(f"Error processing scene: {e}")

    print("All scenes processed successfully!")


if __name__ == "__main__":
    main()

