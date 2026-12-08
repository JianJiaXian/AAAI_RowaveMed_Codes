# RoWaveMed

Official code for **"RoWaveMed: Rotation-Aware Wavelet Fusion for Efficient Multimodal Medical Segmentation"** (AAAI 2027).

Jia-Xian Jian<sup>1</sup>, Jenq-Neng Hwang<sup>2</sup>, Pau-Choo Chung<sup>1</sup>

<sup>1</sup> Department of Electrical Engineering, National Cheng Kung University  
<sup>2</sup> Department of Electrical and Computer Engineering, University of Washington, Seattle

RoWaveMed is a compact medical image segmentation model (about 1.1M parameters) trained from scratch. It combines three components:

- **Learned canonicalization.** A small scoring network picks one of the four cardinal rotations of the input, the backbone segments that canonical view, and the prediction is rotated back. The whole model is therefore exactly equivariant to 90° rotations, without rotation augmentation. The same wrapper supports the dihedral group D4 (rotations and reflections).
- **Wavelet fusion bottleneck.** A two-level Haar transform splits the bottleneck feature into a low-frequency band, where fusion happens, and high-frequency bands, which keep boundary detail.
- **PRiSS, a partial ring-scan state-space module.** A closed-form scan over concentric rings gives global context that is stable under rotation.

## Repository layout

```
cv_experiment.py              train + evaluate one (model, dataset, fold) run
aggregate_cv.py               mean ± std over folds, paired significance test
scripts/reproduce.py          the exact commands behind every table of the paper
scripts/check_equivariance.py whole-model equivariance error (Table 5)
configs/                      one YAML per dataset
models/
  rowave_med.py               RoWaveMed (encoder-decoder and component switches)
  canonical_stem.py           learned canonicalization over C4 / D4
  wavelet_blocks.py           Haar DWT/IWT and the spectral fusion bottleneck
  ring_scan_ssm.py            PRiSS
  equivariant_conv.py, rotation_aware_conv.py   stems used in the stem ablation
  unet.py, attention_unet.py, mobile_unet.py    from-scratch baselines
  pretrained_seg.py           SegFormer-B2 / EfficientNet-B4 U-Net references
datasets/                     loaders and the fixed 5-fold split
utils/                        losses, metrics, augmentation, parameter/GFLOP counters
data/README.md                how to download and arrange the five datasets
```

## Installation

```bash
git clone https://github.com/JianJiaXian/AAAI_RowavedMed_Codes.git
cd AAAI_RowavedMed_Codes
pip install -r requirements.txt
```

The experiments in the paper were run in the NVIDIA PyTorch 24.02 container on a single NVIDIA H200 GPU. `segmentation-models-pytorch` is only needed for the two ImageNet-pretrained reference models.

## Data

The paper uses five public datasets: Kvasir-SEG, CVC-ClinicDB, ISIC 2018 (Task 1), PH² and BUSI. Put each one under `data/<name>/images` and `data/<name>/masks`; see [data/README.md](data/README.md) for download links and the expected file layout. No data is shipped with this repository.

## Quick start

Check the equivariance guarantee. This needs no data and runs on a CPU in under a minute:

```bash
python scripts/check_equivariance.py
```

Train and evaluate RoWaveMed on Kvasir-SEG, fold 0:

```bash
python cv_experiment.py --config configs/kvasir.yaml --model rowave_med \
  --overrides '{"base_channels": 16, "use_canonical_stem": true, "use_equivariant_stem": false, "use_rotation_stem": false, "prompt_band_gating": false, "gate_mode": "content", "wavelet_levels": 2, "use_ring_ssm": true, "prompt_fusion": "none"}' \
  --aug light --fold 0 --n_folds 5 --seed 0 --epochs 80 --lr 3e-4 \
  --exp_tag main --run_name rowavemed_kvasir_light_f0
```

Each run writes `outputs/<exp_tag>/<run_name>.json` with per-image Dice, IoU and HD95 on the test fold, Dice at 0°/90°/180°/270° and at random non-cardinal angles, and the efficiency measurements. Add `--save_ckpt` to keep the best-validation checkpoint. After all five folds have finished:

```bash
python aggregate_cv.py --exp_tag main --dataset kvasir
```

## Reproducing the paper

`scripts/reproduce.py` prints one command per run. Add `--run` to execute them one after another, or send the printed lines to your own job scheduler.

| Paper | Command | Runs |
|---|---|---|
| Tables 1 and 2 (Kvasir-SEG) | `python scripts/reproduce.py --table 1` | 30 |
| Table 3 (rotation augmentation) | `python scripts/reproduce.py --table 3` | 20 |
| Table 4 (component ablation) | `python scripts/reproduce.py --table 4` | 25 |
| Table 5 (equivariance error) | `python scripts/check_equivariance.py` | no training |
| Table 6 (five datasets) | `python scripts/reproduce.py --table 6` | 150 |

Training protocol, as used for the paper:

- 256×256 inputs, AdamW, weight decay 1e-4, cosine schedule, batch size 16, mixed precision, Dice + BCE loss.
- Models trained from scratch (U-Net, Attention U-Net, MobileNet-U-Net, RoWaveMed): 80 epochs, learning rate 3e-4.
- ImageNet-pretrained references (SegFormer-MiT-B2, EfficientNet-B4 U-Net): 60 epochs, learning rate 1e-4.
- Fixed 5-fold split (split seed 42), training seed 0. The checkpoint with the best validation Dice is evaluated on the held-out fold.
- `--aug light`: flips, rotations within ±15° and mild photometric jitter. `--aug none`: no augmentation. `--aug heavy`: rotations over the full 0–360° range.

Model settings:

| Name in the paper | `--model` | Settings |
|---|---|---|
| RoWaveMed (Tables 1, 2, 3, 6; about 1.1M parameters) | `rowave_med` | `ROWAVEMED` in `scripts/reproduce.py` |
| RoWaveMed, prompt-enabled (Table 4; 1.34M) | `rowave_med` | `ROWAVEMED_PROMPT` |
| U-Net (3.3M), Attention U-Net (3.4M) | `unet`, `attention_unet` | base width 32 |
| MobileNet-U-Net (0.4M) | `mobile_unet` | defaults |
| SegFormer-B2, U-Net (EffB4) | `smp` | `SEGFORMER_B2`, `UNET_EFFB4` |

The U-Net in Table 3 is the width-16 U-Net (0.83M parameters, the same base width as RoWaveMed), not the width-32 U-Net of Table 1.

### Reference results

Dice on Kvasir-SEG, 5-fold mean (Table 1 of the paper):

| Method | Pretrained | Dice | Δ<sub>C4</sub> | Params | GFLOPs |
|---|---|---|---|---|---|
| SegFormer-B2 | yes | 0.909 | 0.000 | 24.7M | 3.48 |
| U-Net (EffB4) | yes | 0.902 | 0.012 | 20.2M | 9.22 |
| MobileNet-U-Net | no | 0.716 | 0.010 | 0.4M | 2.11 |
| Attention U-Net | no | 0.834 | 0.011 | 3.4M | 14.68 |
| U-Net | no | 0.839 | 0.010 | 3.3M | 14.28 |
| RoWaveMed | no | 0.832 | 0.000 | 1.1M | 3.85 |

Δ<sub>C4</sub> is the Dice at 0° minus the mean Dice over the four cardinal orientations. Exact equivariance holds for the discrete groups C4 and D4 only; robustness to other angles is empirical.

Folds are built from the sorted list of image file names, so a different file naming gives a different (equally valid) partition and slightly different numbers. FPS, latency and memory depend on the hardware.

## Citation

```bibtex
@inproceedings{jian2027rowavemed,
  title     = {RoWaveMed: Rotation-Aware Wavelet Fusion for Efficient Multimodal Medical Segmentation},
  author    = {Jian, Jia-Xian and Hwang, Jenq-Neng and Chung, Pau-Choo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was partially supported by the National Science and Technology Council (NSTC), Taiwan, under Grant NSTC 114-2634-F-006-002. We thank the National Center for High-Performance Computing (NCHC), National Institutes of Applied Research (NIAR), Taiwan, for providing computational and storage resources.

The pretrained reference models are built with [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
