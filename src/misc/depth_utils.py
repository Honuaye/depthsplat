import numpy as np
from scipy.spatial import KDTree

def GenerateSpotMask(img_h, img_w, stride=11, dist_coef=2e-5, noise=0, plt_flag=False):
    '''
    Simulate pincushion distortion:
    --stride: 
    It controls the distance between neighbor spots7
    Suggest stride value:       5/6

    --dist_coef:
    It controls the curvature of the spot pattern
    Larger dist_coef distorts the pattern more.
    Suggest dist_coef value:    0 ~ 5e-5

    --noise:
    standard deviation of the spot shift
    Suggest noise value:        0 ~ 0.5
    '''

    # Generate Grid points
    hline_num = img_h//stride
    x_odd, y_odd = np.meshgrid(
        np.arange(stride//2, img_h, stride*2), np.arange(stride//2, img_w, stride))
    x_even, y_even = np.meshgrid(
        np.arange(stride//2+stride, img_h, stride*2), np.arange(stride, img_w, stride))
    x_u = np.concatenate((x_odd.ravel(), x_even.ravel()))
    y_u = np.concatenate((y_odd.ravel(), y_even.ravel()))
    x_u -= img_h//2
    y_u -= img_w//2

    # Distortion
    r_u = np.sqrt(x_u**2+y_u**2)
    r_d = r_u + dist_coef * r_u**3
    num_d = r_d.size
    if (((r_u-1e-5) < 0) & ((r_u+1e-5) > 0)).any():
        msk = (((r_u-1e-5) < 0) & ((r_u+1e-5) > 0))
        r_u[msk] += 1e-5
    sin_theta = x_u/r_u
    cos_theta = y_u/r_u
    x_d = np.round(r_d * sin_theta + img_h//2 +
                   np.random.normal(0, noise, num_d))
    y_d = np.round(r_d * cos_theta + img_w//2 +
                   np.random.normal(0, noise, num_d))
    idx_mask = (x_d < img_h) & (x_d > 0) & (y_d < img_w) & (y_d > 0)
    x_d = x_d[idx_mask].astype('int')
    y_d = y_d[idx_mask].astype('int')

    spot_mask = np.zeros((img_h, img_w))
    spot_mask[x_d, y_d] = 1
    return spot_mask  # , x_d, y_d

def bilateralFilter(src, d, sigmaColor, sigmaSpace, depth):
    '''
    INPUT:
    src: input image
    d: 	Diameter of each pixel neighborhood that is used during filtering. 
    sigmaColor: Filter sigma in the color space
    sigmaSpace: Filter sigma in the coordinate space.

    OUTPUT:
    dst: return image 
    '''
    # print("Running Bilateral Blur")
    # assert src.dtype == np.uint8
    # src = src.astype(np.int64) # avoid overflow
    src_min, src_max = src.min(), src.max()
    src = (src - src_min) / ((src_max - src_min) + 0.0001)
    ksize = (d, d)
    ret = np.zeros_like(depth)
    H, W = src.shape[:2]
    assert (ksize[0] % 2 == 1 and ksize[0] > 0)
    assert (ksize[1] % 2 == 1 and ksize[1] > 0)
    offsetX, offsetY = np.meshgrid(np.arange(ksize[0]), np.arange(ksize[1]))
    offsetX -= ksize[0] // 2
    offsetY -= ksize[1] // 2
    w1 = np.exp(-(offsetX ** 2 + offsetY ** 2) / (2 * sigmaSpace ** 2))
    # from tqdm import tqdm
    for i in range(0, H):
        for j in range(0, W):
            indY = offsetY + i
            indX = offsetX + j
            indY[indY < 0] = 0
            indY[indY >= H] = H - 1
            indX[indX < 0] = 0
            indX[indX >= W] = W - 1
            cropped_img = src[indY, indX]
            cropped_depth = depth[indY, indX]
            diff = -((cropped_img - src[i, j]) ** 2 / (2 * sigmaColor ** 2))
#             w2 = np.exp(diff / (2 * sigmaColor ** 2))
            w2 = np.exp(diff)
            ret[i, j] = (
                w1 * w2 * cropped_depth).reshape(-1).sum() / (w1 * w2).sum()
#             break
#         break
    return ret

def GenerateSpotMask(img_h, img_w, stride=11, dist_coef=2e-5, noise=0, plt_flag=False):
    '''
    Simulate pincushion distortion:
    --stride: 
    It controls the distance between neighbor spots7
    Suggest stride value:       5/6

    --dist_coef:
    It controls the curvature of the spot pattern
    Larger dist_coef distorts the pattern more.
    Suggest dist_coef value:    0 ~ 5e-5

    --noise:
    standard deviation of the spot shift
    Suggest noise value:        0 ~ 0.5
    '''

    # Generate Grid points
    hline_num = img_h//stride
    x_odd, y_odd = np.meshgrid(
        np.arange(stride//2, img_h, stride*2), np.arange(stride//2, img_w, stride))
    x_even, y_even = np.meshgrid(
        np.arange(stride//2+stride, img_h, stride*2), np.arange(stride, img_w, stride))
    x_u = np.concatenate((x_odd.ravel(), x_even.ravel()))
    y_u = np.concatenate((y_odd.ravel(), y_even.ravel()))
    x_u -= img_h//2
    y_u -= img_w//2

    # Distortion
    r_u = np.sqrt(x_u**2+y_u**2)
    r_d = r_u + dist_coef * r_u**3
    num_d = r_d.size
    if (((r_u-1e-5) < 0) & ((r_u+1e-5) > 0)).any():
        msk = (((r_u-1e-5) < 0) & ((r_u+1e-5) > 0))
        r_u[msk] += 1e-5
    sin_theta = x_u/r_u
    cos_theta = y_u/r_u
    x_d = np.round(r_d * sin_theta + img_h//2 +
                   np.random.normal(0, noise, num_d))
    y_d = np.round(r_d * cos_theta + img_w//2 +
                   np.random.normal(0, noise, num_d))
    idx_mask = (x_d < img_h) & (x_d > 0) & (y_d < img_w) & (y_d > 0)
    x_d = x_d[idx_mask].astype('int')
    y_d = y_d[idx_mask].astype('int')

    spot_mask = np.zeros((img_h, img_w))
    spot_mask[x_d, y_d] = 1
    return spot_mask  # , x_d, y_d

def interp_depth_rgb(sdpt: np.ndarray,
                     ref_img: np.ndarray,
                     speed=1,
                     k=4,
                     **kwargs):
    h, w = sdpt.shape
    lb = 1e-3
    if (sdpt <= lb).all():
        return np.zeros((h, w))

    val_x, val_y = np.where(sdpt > lb)
    inval_x, inval_y = np.where(sdpt <= lb)
    val_pos = np.stack([val_x, val_y], axis=1)
    inval_pos = np.stack([inval_x, inval_y], axis=1)
    ref_img_min = ref_img.min()
    ref_img_max = ref_img.max()
    ref_img = (ref_img - ref_img_min) / ((ref_img_max - ref_img_min) + 0.0001)
    val_color = ref_img[val_x, val_y]
    inval_color = ref_img[inval_x, inval_y]

    if (sdpt != 0).sum() < k:
        k = (sdpt != 0).sum()

    tree = KDTree(val_pos)
    dists, inds = tree.query(inval_pos, k=k)

    try:
        dpt = np.copy(sdpt).reshape(-1)
    except:
        # print(kwargs["frame"])
        import ipdb
        ipdb.set_trace()
    ######################
    if dpt.size == 0:
        import ipdb
        ipdb.set_trace()
    ######################
    if k == 1:
        dpt[inval_x * w +
            inval_y] = sdpt.reshape(-1,)[val_pos[inds][..., 0] * w + val_pos[inds][..., 1]]
    else:
        ######################
        dists = np.where(dists == 0, 1e-10, dists)
        weights = 1 / dists
        weights /= np.sum(weights, axis=1, keepdims=True)
        
        rgb_diff = (inval_color[:, None] - val_color[inds])
        rgb_sim = -rgb_diff * 0.5 + 0.5
        rgb_sim = np.exp(speed*rgb_sim) * 0.01
        rgb_weights = rgb_sim / np.sum(rgb_sim, axis=1, keepdims=True)

        weights = weights * rgb_weights
        # weights = weights
        weights = weights / \
            np.clip(np.sum(weights, axis=1, keepdims=True), 0.01, None)
        try:
            dpt = np.copy(sdpt).reshape(-1)
        except:
            import ipdb
            ipdb.set_trace()

        try:
            nearest_vals = sdpt[val_x[inds], val_y[inds]]
        except:
            print(sdpt.shape, val_x.shape, val_y.shape, inds.shape,
                  weights.shape, dists.shape, (sdpt != 0).sum())

        weighted_avg = np.sum(nearest_vals * weights, axis=1)
        dpt[inval_x * w + inval_y] = weighted_avg

    return dpt.reshape(h, w)
