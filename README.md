# 3DPoV: Improving 3D Understanding via Patch Ordering on Videos

**[Ioana Simion](https://scholar.google.com/citations?view_op=list_works&hl=en&user=Su8iPecAAAAJ)\*, [Mohammadreza Salehi](https://scholar.google.com/citations?user=kpT3gcsAAAAJ&hl=en)\*, [Shashanka Venkataramanan](https://scholar.google.co.in/citations?user=CbfH47IAAAAJ&hl=en), [Cees G. M. Snoek](https://www.ceessnoek.info/), [Yuki M. Asano](https://yukimasano.github.io/)**

\* Equal contribution

*Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*

[[Paper]](https://openreview.net/pdf?id=CxcHPeXYWB) [[Code]](https://github.com/Ioana-Simion/3DPoV)

---

## Abstract

Visual foundation models have achieved remarkable progress in scale and versatility, yet understanding the 3D world remains a fundamental challenge. While 2D images contain cues about 3D structure that humans readily interpret, deep models often fail to exploit them, underperforming on tasks such as multiview semantic consistency--crucial for applications including robotics and autonomous driving. We propose a self-supervised approach to enhance the 3D understanding of vision foundation models by (i) introducing a temporal nearest-neighbor consistency loss that finds corresponding points across video frames and enforces consistency between their nearest neighbors, (ii) incorporating reference-guided ordering that requires patch-level features to be not only expressive but also consistently aligned, and (iii) constructing a mixture of video datasets tailored to these objectives, thereby leveraging rich 3D information. Our method, 3DPoV, achieves state-of-the-art performance in keypoint matching under viewpoint variation, as well as in depth and surface normal estimation, and consistently improves a diverse set of backbones, including DINOv3.

---

## Method

<p align="center">
  <img src="figs/3DPoVModel.png" alt="Overview of 3DPoV" width="800"/>
</p>

3DPoV learns temporally consistent dense features from videos via a teacher–student architecture. The student processes video frames independently; the teacher encodes a fixed anchor frame and is updated via EMA. CoTrackerV3 tracks a grid of points across frames, providing aligned patch trajectories. For each frame, cosine similarity rankings with respect to a shared set of reference features are computed and passed through a differentiable sorting module to produce soft permutation matrices. The student is trained to match the teacher's anchor-frame permutations, enforcing viewpoint-invariant patch-level descriptors under motion, occlusion, and appearance changes.

---

## Environment Setup

```bash
# Create a Python 3.12 environment (conda or venv)
conda create -n 3dpov python=3.12
conda activate 3dpov

# Install all dependencies
pip install -r requirements.txt
```

**CoTracker:** clone the [CoTracker repository](https://github.com/facebookresearch/co-tracker) and update the path in [models.py](models.py) (or set `COTRACKER_PATH` before running).

---

## Pretrained Weights

Checkpoints for all reported backbone variants are available on Hugging Face:
**[https://huggingface.co/Ioana-Simion/3DPoV](https://huggingface.co/Ioana-Simion/3DPoV)**

| Checkpoint | Backbone |
|---|---|
| `3DPoV_DINOv2_reg` | DINOv2 ViT-B/14 with Registers |
| `3DPoV_DINOv3` | DINOv3 ViT-B/16 |

To load a checkpoint onto a ViT backbone:

```python
import torch

checkpoint = torch.load("3DPoV_DINOv2_reg", map_location="cpu")
state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

# Keys are stored as module.feature_extractor.<param> — strip the prefix
dino_vit.load_state_dict(
    {".".join(k.split(".")[2:]): v for k, v in state_dict.items()},
    strict=False
)
```

---

## Training

Multi-GPU training uses DeepSpeed. Example launch with 4 GPUs:

```bash
python -m torch.distributed.run --nproc_per_node=4 train_3dpov_multigpu.py \
  --prefix_path /path/to/datasets/ \
  --model_type dinov2 \
  --training_set mixed \
  --mixed_datasets co3d ytvos dl3dv dl3dv_crop \
  --batch_size 32 \
  --frame_sampling_mode regular \
  --regular_step 4 \
  --num_clip_frames 4 \
  --num_clips 1 \
  --num_epochs 50 \
  --num_prototypes 100 \
  --feature_upsampling off \
  --latent_tracking true \
  --grid_size 16 \
  --crop_ratio 0.5 \
  --use_EMA_teacher true \
  --use_hardsoft true \
  --hard_steepness 20 \
  --soft_steepness 3 \
  --nmb_ref 5 \
  --learning_rate 0.000001 \
  --compare_all_frames True \
  --num_workers 24 \
  --checkpoint_name 3dpov_run
```

### Key Parameters

| Parameter | Description |
|---|---|
| `--model_type` | Backbone: `dino`, `dino-b`, `dinov2`, `dinov2-b`, `registers`, `registers-b`, `dinov3` |
| `--training_set` | Dataset name or `mixed` for a blend |
| `--mixed_datasets` | Dataset names when `--training_set mixed` (e.g. `co3d ytvos dl3dv dl3dv_crop`) |
| `--batch_size` | Samples per GPU |
| `--regular_step` | Frame sampling step (step 4 recommended) |
| `--num_clip_frames` | Frames per video clip (4 recommended) |
| `--latent_tracking` | Use latent-space feature resampling (recommended) |
| `--grid_size` | Point grid size for CoTrackerV3 (16 recommended) |
| `--use_EMA_teacher` | Enable EMA teacher |
| `--use_hardsoft` | Use dual sorters with different steepness |
| `--hard_steepness` / `--soft_steepness` | Sorter steepness values (20 / 3 recommended) |
| `--nmb_ref` | Number of reference crops per video (5 recommended) |
| `--learning_rate` | Base LR; feature extractor uses LR/10 |
| `--checkpoint_name` | Suffix for checkpoint filenames |

Training requires ~20 GPU-hours on 4×A100s for the reported configuration.

---

## Evaluation

We evaluate on the [Probe3D](https://github.com/mbanani/probe3d) benchmark across keypoint matching (SPair-71k, Navi), depth estimation, and surface normal estimation. Models are frozen during evaluation; only lightweight DPT heads are fine-tuned for depth.

> **Note:** We will release our adapted evaluation pipeline (including the Navi coordinate-frame fix described in Appendix H of the paper) as a submodule shortly.

### Surface Normal Estimation on NaVi

<p align="center">
  <img src="figs/snorm.png" alt="Surface normal estimation results" width="800"/>
</p>

Angular error maps comparing 3DPoV and the DINOv2-Reg baseline. Red areas indicate where 3DPoV aligns more closely with ground truth; blue areas indicate where the baseline is closer.

### Depth Estimation on NaVi

<p align="center">
  <img src="figs/depth_maps.png" alt="Depth estimation results" width="800"/>
</p>

Predicted depth maps from the DINOv2-Reg baseline and 3DPoV, with ground-truth depth for reference.

---

## Citation

```bibtex
@inproceedings{simion2026_3dpov,
  title     = {3DPoV: Improving 3D Understanding via Patch Ordering on Videos},
  author    = {Simion, Ioana and Salehi, Mohammadreza and Venkataramanan, Shashanka and Snoek, Cees G. M. and Asano, Yuki M.},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```
