from pathlib import Path

import numpy as np
import torch
from einops import einsum, rearrange
from jaxtyping import Float
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R
from torch import Tensor
from gsplat import export_splats

def construct_list_of_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attributes.append(f"f_dc_{i}")
    for i in range(num_rest):
        attributes.append(f"f_rest_{i}")
    attributes.append("opacity")
    for i in range(3):
        attributes.append(f"scale_{i}")
    for i in range(4):
        attributes.append(f"rot_{i}")
    return attributes


def export_ply(
    means: Float[Tensor, "gaussian 3"],
    harmonics: Float[Tensor, "gaussian 3 d_sh"],
    opacities: Float[Tensor, " gaussian"],
    path: Path,
    scales: Float[Tensor, "gaussian 3"] | None = None,
    rotations: Float[Tensor, "gaussian 4"] | None = None,
    covariances: Float[Tensor, "gaussian 3 3"] | None = None,  # Use covariances directly
    shift_and_scale: bool = False,
    save_sh_dc_only: bool = False,  # Changed default to False to preserve quality
    center_method: str = "mean",  # "mean", "median", or "bbox_center"
    apply_coordinate_transform: bool = True,  # Apply x90° rotation for viewer compatibility
):
    # Check input consistency
    if covariances is None and (scales is None or rotations is None):
        raise ValueError("Either provide covariances or both scales and rotations")
    
    # Fast covariance to scale/rotation conversion using batch operations
    if covariances is not None:
        # Batch eigenvalue decomposition - much faster than individual decompositions
        eigenvalues, eigenvectors = torch.linalg.eigh(covariances)
        scales = torch.sqrt(torch.clamp(eigenvalues, min=1e-8))
        
        # Fast batch conversion from rotation matrices to quaternions
        # Using direct mathematical conversion instead of scipy loops
        def rotation_matrix_to_quaternion_batch(R):
            """Fast batch conversion from rotation matrices to quaternions"""
            trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
            
            # Pre-allocate quaternion tensor
            quat = torch.zeros(R.shape[0], 4, dtype=R.dtype, device=R.device)
            
            # Case 1: trace > 0
            mask1 = trace > 0
            if mask1.any():
                s = torch.sqrt(trace[mask1] + 1.0) * 2  # s = 4 * qw
                quat[mask1, 0] = 0.25 * s  # qw
                quat[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s  # qx
                quat[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s  # qy
                quat[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s  # qz
            
            # Case 2: R[0,0] > R[1,1] and R[0,0] > R[2,2]
            mask2 = ~mask1 & (R[..., 0, 0] > R[..., 1, 1]) & (R[..., 0, 0] > R[..., 2, 2])
            if mask2.any():
                s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2
                quat[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s  # qw
                quat[mask2, 1] = 0.25 * s  # qx
                quat[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s  # qy
                quat[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s  # qz
            
            # Case 3: R[1,1] > R[2,2]
            mask3 = ~mask1 & ~mask2 & (R[..., 1, 1] > R[..., 2, 2])
            if mask3.any():
                s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2
                quat[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s  # qw
                quat[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s  # qx
                quat[mask3, 2] = 0.25 * s  # qy
                quat[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s  # qz
            
            # Case 4: else
            mask4 = ~mask1 & ~mask2 & ~mask3
            if mask4.any():
                s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2
                quat[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s  # qw
                quat[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s  # qx
                quat[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s  # qy
                quat[mask4, 3] = 0.25 * s  # qz
            
            return quat
        
        # Ensure proper rotation matrices
        det = torch.det(eigenvectors)
        eigenvectors = torch.where(det.unsqueeze(-1).unsqueeze(-1) < 0, 
                                 -eigenvectors, eigenvectors)
        
        # Fast batch conversion
        rotations = rotation_matrix_to_quaternion_batch(eigenvectors)
    
    # Apply centering - vectorized operations
    if shift_and_scale:
        if center_method == "mean":
            center = means.mean(dim=0)
        elif center_method == "median":
            center = means.median(dim=0).values
        elif center_method == "bbox_center":
            center = (means.min(dim=0).values + means.max(dim=0).values) / 2
        else:
            raise ValueError(f"Unknown center_method: {center_method}")
        means = means - center

    # Fast coordinate transformation using batch operations
    if apply_coordinate_transform:
        # X-axis 90° rotation matrix
        rot_x = torch.tensor([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0]
        ], dtype=means.dtype, device=means.device)
        
        # Apply to positions - batch matrix multiplication
        means = means @ rot_x.T
        
        # Apply to rotations - batch quaternion operations
        transform_quat = torch.tensor([0.7071068, 0.7071068, 0.0, 0.0], 
                                    dtype=rotations.dtype, device=rotations.device)  # 90° around X
        
        # Batch quaternion multiplication
        w1, x1, y1, z1 = transform_quat[0], transform_quat[1], transform_quat[2], transform_quat[3]
        w2, x2, y2, z2 = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
        
        rotations = torch.stack([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,  # w
            w1*x2 + x1*w2 + y1*z2 - z1*y2,  # x
            w1*y2 - x1*z2 + y1*w2 + z1*x2,  # y
            w1*z2 + x1*y2 - y1*x2 + z1*w2   # z
        ], dim=1)

    # Convert to numpy for PLY writing - single conversion
    means_np = means.detach().cpu().numpy()
    scales_np = scales.detach().cpu().numpy()
    rotations_np = rotations.detach().cpu().numpy()
    opacities_np = opacities.detach().cpu().numpy()
    harmonics_np = harmonics.detach().cpu().numpy()

    # Process harmonics
    f_dc = harmonics_np[..., 0]
    f_rest = harmonics_np[..., 1:].reshape(harmonics_np.shape[0], -1)
    
    num_sh_rest = 0 if save_sh_dc_only else f_rest.shape[1]
    dtype_full = [(attribute, "f4") for attribute in construct_list_of_attributes(num_sh_rest)]
    elements = np.empty(means_np.shape[0], dtype=dtype_full)
    
    # Build attrib


    # Build attributes list
    attributes = [
        means_np,
        np.zeros_like(means_np),  # normals
        f_dc,
    ]
    
    if not save_sh_dc_only:
        attributes.append(f_rest)
    
    attributes.extend([
        opacities_np.reshape(-1, 1),
        np.log(scales_np),
        rotations_np
    ])

    attributes = np.concatenate(attributes, axis=1)
    elements[:] = list(map(tuple, attributes))
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


