## Datasets

### Waymo

Download original datas:

```bash
gcloud init
... # follow the instructure
python scripts/waymo/download_waymo.py --scene_ids 3 69 232 495 --source {training, validation}
```

Preprocess datas:

```bash
python scripts/waymo/waymo_converter.py --source {training, validation}
```

It will process all sequences in the root directory (`data/waymo/raw/training`) and save the processed data to the save directory (`data/waymo/processed/training`).

During all data processing stages, camera intrinsics (fx, fy, cx, cy) should be normalized with respect to ORIGINAL_SIZE as follows:

```python
fx, fy = (
    fx / self.ORIGINAL_SIZE[1],
    fy / self.ORIGINAL_SIZE[0],
)
cx, cy = (
    cx / self.ORIGINAL_SIZE[1],
    cy / self.ORIGINAL_SIZE[0],
)
```

Denormalize when use.

# PDAv2 Guassian

## 1 Install

Create environment:

```bash
mamba create -n ADG python=3.10
mamba activate ADG
mamba install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.1 xformers -c pytorch -c nvidia/label/cuda-12.1.0 -c xformers
mamba install nvidia/label/cuda-12.1.0::cuda-toolkit -c nvidia/label/cuda-12.1.0
pip install -r requirements.txt
pip install git+https://github.com/nerfstudio-project/gsplat.git

mamba install gxx=10
pip install submodules/diff-gaussian-rasterization-modified
```

## 2 Train

Train:

```bash
python -m src.main +experiment=pda_hypersim
```

Resume from ckpt:

```bash
python -m src.main +experiment=pda_hypersim output_dir=outputs/pda/2025-07-28/16-22-26 checkpointing.resume=true
```

## 3 Test

Test for testset:

```bash
python -m src.main +experiment=pda_hypersim mode=test checkpointing.load=path/to/ckpt
```

If want to test specific scenes:

```bash
python -m src.main +experiment=pda_hypersim mode=test checkpointing.load=path/to/ckpt dataset.eval_scene_id="['ai_001_002']"

python -m src.main +experiment=pda_waymo mode=test checkpointing.load=path/to/ckpt dataset.eval_scene_id="[2]"
```



submodules      DONE
    diff-gaussian-rasterization  
    diff-gaussian-rasterization-modified  
    diff-gaussian-rasterization_ms  
    GroundingDINO  
    gsplat  
    simple-knn

streetgs    OK 没问题
    commit 5288f7890eea00a744394650b4e55aee2ceebf00 (HEAD, origin/main, origin/HEAD, main-note, main)
    Author: yunzhiy <yanyz@zju.edu.cn>
    Date:   Tue Dec 31 11:11:17 2024 +0800


(base) root@wm-f3-2d83e27983d711f0-all-0:/data/workspace/yhh/feedforward_splat/depthsplat/checkpoints# tree
.
├── dinov2
│   └── dinov2_vitl14_pretrain.pth
├── full_model
│   └── epoch_9-step_48800.ckpt
└── PDAv2
    └── depth_best.ckpt

3 directories, 3 files

