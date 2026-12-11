# Data: Drone vs Bird

## Source and License

| Dataset | Source | License / usage terms |
|---|---|---|
| **A** | Kaggle `stealthknight/bird-vs-drone` (exported from Roboflow). Label = first letter of the file name (`D` = drone, `B` = bird). | CC BY 4.0 |
| **B** | Roboflow detection dataset, workspace `me41006-msyw0`, project `drone-bird-detection-3nl79-7aifq`, version 1 (YOLOv8 export). Label from the YOLO boxes (classes 0 and 2 = drone, classes 1 and 3 = bird); images without boxes or with both a bird and a drone are skipped. | CC BY 4.0 (stated on the Roboflow Universe page of the original project `drone-bird-detection-3nl79`, which says it combines images from the "Project DDrone" dataset, the "Main Birds" dataset and the "Bird Dataset" by Yesmin; our project ID has the same base name) |

Both datasets were downloaded once in `notebooks/01_data_preparation_merging.ipynb`, resized to 128 x 128 RGB, and saved as `clean_dataset.npz` (22,952 images) with the table `clean_manifest.csv`.

The raw images and the `.npz` files are not stored in Git.

## Cleaning and Split (Notebook 01)

- Copies of the same photo (Roboflow made several augmented versions) are found from pixels: 32 x 32 grayscale thumbnails, correlation >= 0.92 (`THRESH`), mirrored copies included.
- Linked images form clusters. Clusters with both a bird and a drone are dropped.
- **Whole clusters are split 70 / 15 / 15** into train / valid / test, stratified by label and dataset (seed 42), so copies of one photo never sit on both sides of the split.
- One image per cluster is kept (setting `DEDUP_TRAIN = True` for the training set as well).
- Training preprocessing and augmentation are done in the training code and never applied to the validation or test images.

## Versions

| | v1 | v2 |
|---|---|---|
| File | `data/dataset_v1.npz` | `data/dataset_v2.npz` |
| Train, source A | 13,002 | 13,002 |
| Train, source B | 0 | 3,064 |
| Valid (A / B) | 2,786 / 657 | 2,786 / 657 |
| Test (A / B) | 2,787 / 656 | 2,787 / 656 |
| Total images | 19,888 | 22,952 |
| Size | 978,092,836 bytes | 1,128,780,356 bytes |
| DVC hash (md5) | `dbfa0bd4174ab09ed3d16dbeff151a57` | `e7812b9042fdc7b1ebb416b1c8c52dd7` |

**What changed from v1 to v2:** 3,064 additional labeled training images from source B (Roboflow), a harder and more varied source than A.

The validation and test sets are **identical** in both versions, so a model trained on v1 and a model trained on v2 are always compared on the same held-out images.

Proof that the held-out sets are identical (SHA-256 of the validation + test images and labels, computed by `ml/make_versions.py` for both versions):

```text
955994ed7186ba44c6f7ccf52490c59cfdcb01be28b0e69b0a79e9839519be59
```

## Which Commit Identifies Each Version

Both DVC pointer files were added in one Git commit:

- Git commit: `8c3b856` (message "Add DVC tracking and dataset v1/v2"; find it with `git log --oneline -- data/dataset_v1.npz.dvc data/dataset_v2.npz.dvc`)
- `data/dataset_v1.npz.dvc` → md5 `dbfa0bd4174ab09ed3d16dbeff151a57`
- `data/dataset_v2.npz.dvc` → md5 `e7812b9042fdc7b1ebb416b1c8c52dd7`

## How to Reproduce

1. Build both versions from `clean_dataset.npz`:

   ```bash
   python ml/make_versions.py
   ```

2. Track them with DVC:

   ```bash
   dvc add data/dataset_v1.npz data/dataset_v2.npz
   ```

3. Share them with DVC:

   ```bash
   dvc push
   ```

   Remote: `myazure`, an Azure Blob Storage container, folder `drone-bird`.

   The storage key is kept in `.dvc/config.local` or in a CI secret, never in Git.

4. Fetch a version on another machine:

   ```bash
   dvc pull data/dataset_v1.npz.dvc
   ```

   Or:

   ```bash
   dvc pull data/dataset_v2.npz.dvc
   ```