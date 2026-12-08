# Data preparation

Only public datasets are used. Each loader expects an `images/` and a `masks/` folder; an image and its mask are paired by file stem. Everything is resized to 256×256 when loaded. The default locations are below; to use other paths, edit `dataset.image_dir` and `dataset.mask_dir` in `configs/<dataset>.yaml`.

```
data/
  Kvasir-SEG/images/     Kvasir-SEG/masks/
  CVC-ClinicDB/images/   CVC-ClinicDB/masks/
  ISIC2018/images/       ISIC2018/masks/
  PH2/images/            PH2/masks/
  BUSI/images/           BUSI/masks/
```

| Dataset | Images used | Source | Notes |
|---|---|---|---|
| Kvasir-SEG | 1000 | https://datasets.simula.no/kvasir-seg/ | Use the `images/` and `masks/` folders as shipped. |
| CVC-ClinicDB | 612 | https://polyp.grand-challenge.org/CVCClinicDB/ | Put the frames in `images/` and the ground truth in `masks/`, with identical file names. |
| ISIC 2018 Task 1 | 2594 | https://challenge.isic-archive.com/data/#2018 | Training input (`ISIC_*.jpg`) and training ground truth (`ISIC_*_segmentation.png`). |
| PH² | 200 | https://www.fc.up.pt/addi/ph2%20database.html | One dermoscopic image and one lesion mask per case, saved under the same stem. |
| BUSI | 647 | https://scholar.cu.edu.eg/?q=afahmy/pages/dataset | Benign and malignant classes only (the normal class has no lesion). If an image has several mask files, merge them with a pixel-wise maximum. |

## File naming

For an image `images/<stem>.<ext>`, the mask is the first file found among `masks/<stem>`, `<stem>_segmentation`, `<stem>_mask`, `<stem>_Segmentation`, `<stem>_anno` and `<stem>_GT` (any common image extension); otherwise the first mask whose name starts with `<stem>`. Images without a mask are skipped. Masks are binarized at load time.

## Splits

The 5-fold split is computed on the fly from the sorted list of image names with a fixed seed (`dataset.split_seed: 42`): fold *k* is the test set, 10% of all images are taken from the remainder for validation, and the rest is used for training. All models share the same folds.

If a dataset folder is missing, the loader raises a `FileNotFoundError` that names the missing directory.

## Optional: faster loading

By default every split is decoded once into memory. If `data/packed/<name>_images.npy`, `<name>_masks.npy` and `<name>_stems.npy` exist (pre-resized `uint8` arrays plus the image stems), they are memory-mapped instead.
