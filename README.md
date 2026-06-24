<p align="center">
  <h1 align="center"><em>Whence the Voice?</em> Self-supervised Dual-source Audio-Visual Localisation via Selective Convergence</h1>
  <p align="center">
    <a href=""><strong>Han Hu</strong></a>* ·
    <a href="https://d.lin.2@bham.ac.uk"><strong>Dongheng Lin</strong></a>* ·
    <a href=""><strong>Yuqi Hou</strong></a> ·
    <a href=""><strong>Haotian Li</strong></a> ·
    <a href=""><strong>Hyung Jin Chang</strong></a> ·
    <a href=""><strong>Jianbo Jiao</strong></a>
    <br>
    The MIx Group, University of Birmingham &nbsp;|&nbsp; * Equal contribution
  </p>
  <h3 align="center">
    ECCV 2026 &nbsp;|&nbsp;
    <a href="">📄 Paper</a> &nbsp;|&nbsp;
    <a href="https://rathgrith.github.io/temp.github">🌐 Project Page</a> &nbsp;|&nbsp;
    <a href="https://drive.google.com/drive/folders/1AyAUnO5YeJMECnRutgXqr249KqzpZB4o?usp=sharing">🔗 Checkpoints</a> &nbsp;|&nbsp;
    <a href="https://drive.google.com/file/d/1tYu-MAhG1El1kc8DE9UebSHeF8u9Ss-1/view?usp=sharing">🔗 VGGSound-Duet^Mask Dataset</a>
  </h3>
</p>

---

> Localising multiple simultaneous sound sources is fundamentally challenged by a circular dependency: separation requires knowing locations, while localisation requires separated audio.
> We discover that contrastive audio-visual models naturally exhibit **selective convergence** — gravitating toward the dominant sounding source rather than all sources equally.
> SCAV exploits this phenomenon through a two-stage progressive framework: Stage 1 identifies the dominant source via contrastive learning on the mixed audio; Stage 2 uses this spatial prior to decouple visual and audio features, revealing the subdominant source.
> No manual annotations are required. At inference, both sources are localised in a single forward pass at **43.2 FPS** on a single NVIDIA A100 GPU.

---

## Table of Contents

- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Data preparation](#data-preparation)
- [VGGSound-Duet^Mask Dataset](#vggsound-duetmask-dataset)
- [Pretrained checkpoints](#pretrained-checkpoints)
- [Evaluation with pretrained weights](#evaluation-with-pretrained-weights)
- [Training from scratch](#training-from-scratch)
- [Results](#results)
- [Citation](#citation)

---

## Repository layout

```
scav/
├── stage1_vggss/                  # Stage 1: dominant-source localisation
│   ├── model.py                   #   FlowAttnHardWayModel (ResNet-18 visual/flow/audio + flow attention)
│   ├── dataloader.py
│   ├── train.py
│   ├── eval.py                    #   bounding-box evaluation (CIoU / AUC / CAP)
│   ├── eval_seg.py                #   segmentation-mask evaluation (VGGSound-Duet^Mask)
│   ├── prepare_heatmaps_train.py  #   export Stage-1 heatmaps for train split
│   ├── prepare_heatmaps_test.py   #   export Stage-1 heatmaps for test split
│   └── metadata/
│       ├── vggsound_duet_train.txt
│       ├── vggsound_duet_test.csv
│       └── vggss.json             #   ground-truth bounding boxes (normalised 0–1)
│
├── stage2_vggss/                  # Stage 2: progressive multi-source refinement
│   ├── model.py                   #   ASLNet (PositionalEncoding2D + VisualDecoupler + AudioDecoupler)
│   ├── dataloader.py
│   ├── train.py
│   ├── eval.py
│   ├── eval_seg.py
│   ├── generate_train_csv.py      #   regenerate pairing CSV from Stage-1 H5 output
│   └── metadata/
│       ├── all_mix_vggss.csv      #   train-set pairing file (committed for convenience)
│       ├── vggsound_duet_train.txt
│       ├── vggsound_duet_test.csv
│       └── vggss.json
│
├── preprocess/                    # raw video preprocessing scripts
│
└── utils_func/                    # shared utilities and metadata
```

---

## Requirements

```
Python >= 3.8
PyTorch >= 1.12 (CUDA recommended)
numpy, h5py, opencv-python, scikit-learn, matplotlib, tqdm
ffmpeg          # for audio extraction
wandb           # optional — enable with --use_wandb in Stage 2 training
```

---

## Data preparation

Scripts for extracting frames, audio, and optical flow from raw VGGSound videos are provided in the `preprocess/` folder.

---

## VGGSound-Duet^Mask Dataset

We introduce **VGGSound-Duet^Mask**, a pixel-precise version of the VGGSound-Duet benchmark with SAM-generated segmentation masks across 3,951 dual-source test pairs spanning 220 sound categories.

Download: **[Google Drive](https://drive.google.com/file/d/1tYu-MAhG1El1kc8DE9UebSHeF8u9Ss-1/view?usp=sharing)**

---

## Pretrained checkpoints

Download from Google Drive: **[best-stage1.pth and best-stage2.pth](https://drive.google.com/drive/folders/1AyAUnO5YeJMECnRutgXqr249KqzpZB4o?usp=sharing)**

| File | Stage | Description |
|------|:-----:|-------------|
| `best-stage1.pth` | 1 | FlowAttnHardWayModel — dominant-source localisation |
| `best-stage2.pth` | 2 | ASLNet — progressive dual-source localisation |

---

## Evaluation with pretrained weights

### Stage 1

```bash
# Bounding-box evaluation
python stage1_vggss/eval.py \
    --test_data_path ./data/vggss/ \
    --checkpoint_path ./checkpoints_better_flow/best-stage1.pth

# Segmentation-mask evaluation (VGGSound-Duet^Mask)
python stage1_vggss/eval_seg.py \
    --test_data_path ./data/vggss/ \
    --seg_mask_path ./data/vggss/seg_mask \
    --checkpoint_path ./checkpoints_better_flow/best-stage1.pth
```

### Stage 2

Stage 2 evaluation additionally requires `vggss_test_heatmaps_norm.h5`
(either downloaded alongside the checkpoints or generated from a trained Stage 1 model — see below).

```bash
# Bounding-box evaluation
python stage2_vggss/eval.py \
    --test_data_path ./data/vggss/ \
    --test_heatmap_path ./vggss_test_heatmaps_norm.h5 \
    --checkpoint_path ./checkpoints_s3v6/best-stage2.pth

# Segmentation-mask evaluation (VGGSound-Duet^Mask)
python stage2_vggss/eval_seg.py \
    --test_data_path ./data/vggss/ \
    --test_heatmap_path ./vggss_test_heatmaps_norm.h5 \
    --seg_mask_path ./data/vggss/seg_mask \
    --checkpoint_path ./checkpoints_s3v6/best-stage2.pth
```

---

## Training from scratch

### Step 1 — Train Stage 1

```bash
python stage1_vggss/train.py \
    --data_path ./data/vggss/ \
    --checkpoint_path ./checkpoints_better_flow \
    --epochs 50 --batch_size 256 --lr 1e-3 --freeze_vision 1
```

### Step 2 — Export Stage-1 heatmaps

```bash
python stage1_vggss/prepare_heatmaps_train.py \
    --data_path ./data/vggss/ \
    --checkpoint_path ./checkpoints_better_flow/best-stage1.pth \
    --output_h5 ./vggss_train_heatmaps_norm.h5

python stage1_vggss/prepare_heatmaps_test.py \
    --data_path ./data/vggss/ \
    --checkpoint_path ./checkpoints_better_flow/best-stage1.pth \
    --output_h5 ./vggss_test_heatmaps_norm.h5
```

### Step 3 — (Optional) Regenerate train pairing CSV

Only needed if you re-generated Stage-1 heatmaps:

```bash
python stage2_vggss/generate_train_csv.py \
    --h5_path ./vggss_train_heatmaps_norm.h5 \
    --output_csv ./stage2_vggss/metadata/all_mix_vggss.csv
```

### Step 4 — Train Stage 2

```bash
python stage2_vggss/train.py \
    --train_data_path ./data/vggss/ \
    --train_heatmap_path ./vggss_train_heatmaps_norm.h5 \
    --train_mix_csv_path ./stage2_vggss/metadata/all_mix_vggss.csv \
    --checkpoint_path ./checkpoints_s3v6 \
    --epochs 50 --batch_size 256 --lr 1e-4 --freeze_vision 1
```

Add `--use_wandb` to enable Weights & Biases logging.

---

## Results

### Bounding-box evaluation

| Method | Sup. | MUSIC-Duet CIoU@0.3 | MUSIC-Duet AUC | MUSIC-Duet CAP | VGGSound-Duet CIoU@0.3 | VGGSound-Duet AUC | VGGSound-Duet CAP |
|--------|:----:|:-------------------:|:--------------:|:--------------:|:----------------------:|:-----------------:|:-----------------:|
| DSOL (NeurIPS'20) | Self | 30.1 | 22.3 | — | 22.3 | 21.1 | — |
| Mix-and-Localize (CVPR'22) | Self | 26.5 | 21.5 | 47.5 | 21.1 | 20.5 | 16.3 |
| NoPrior (CVPR'24) | Self | 2.5 | 13.2 | 21.7 | 18.1 | 16.8 | 26.8 |
| **SCAV (Ours)** | **Self** | **47.1** | **28.6** | **47.6** | **53.3** | **32.0** | **53.0** |

### Segmentation-mask evaluation

| Dataset | Method | Sup. | CAP | CIoU@0.1 | CIoU@0.3 | AUC |
|---------|--------|:----:|:---:|:--------:|:--------:|:---:|
| VGGSound-Instruments | Mix-and-Localize (CVPR'22) | Self | 21.5 | 73.2 | — | 15.6 |
| VGGSound-Instruments | **SCAV (Ours)** | **Self** | **32.0** | **76.0** | — | **21.1** |
| VGGSound-Duet^Mask | LVS (CVPR'21) | Self | 18.00 | 31.51 | 9.53 | 10.28 |
| VGGSound-Duet^Mask | EZ-VSL (ECCV'22) | Self | 16.82 | 37.97 | 9.58 | 11.35 |
| VGGSound-Duet^Mask | **SCAV (Ours)** | **Self** | **39.30** | **69.42** | **33.59** | **23.52** |

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hu2026scav,
  title={Whence the Voice? Self-supervised Dual-source Audio-Visual Localisation via Selective Convergence},
  author={Han Hu and Dongheng Lin and Yuqi Hou and Haotian Li and Hyung Jin Chang and Jianbo Jiao},
  booktitle={European Conference on Computer Vision},
  year={2026}
}
```
