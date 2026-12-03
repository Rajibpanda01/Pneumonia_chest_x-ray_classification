# PRAICP-1012: Pneumonia Chest X-Ray Classification

Deep-learning project that classifies chest X-ray images as **NORMAL** or **PNEUMONIA**.
Built as a single Google Colab notebook that runs on the free T4 GPU.

> **Disclaimer:** this is a learning project. It is **not** a medical device and must not be used for diagnosis.

---

## 1. Project Overview

| Item | Details |
|---|---|
| Programme | DataMites Project Mentoring PR-0019, Data Science Project |
| Project code | PRAICP-1012 |
| Business case | Develop a machine learning model that can classify chest X-ray images |
| Goal | Create a model that can detect pneumonia from chest X-ray images |
| Task type | Binary image classification (NORMAL = 0, PNEUMONIA = 1) |
| Deliverable | One notebook: `PRAICP-1012-Pneumonia-Chest-Xray-Classification-Colab-Advanced.ipynb` |

## 2. Dataset

The dataset is downloaded and unzipped automatically by the notebook from the project URL:

```
https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-7-11/Chest-Xray-2.zip
```

Expected folder layout after unzipping:

```
chest_xray 2/
├── train/  (NORMAL, PNEUMONIA)
├── val/    (NORMAL, PNEUMONIA)
└── test/   (NORMAL, PNEUMONIA)
```

The notebook finds the `train` / `test` folders by itself, even if the zip contains extra folder levels.
The dataset belongs to DataMites; do not redistribute it.

## 3. Approach

| Step | What the notebook does |
|---|---|
| Data loading | Downloads and unzips the data, builds one table of all images (split, class, path, patient group, subtype) |
| EDA | Class and subtype distribution, sample images, image sizes, pixel intensity, average image per class |
| Data quality | Drops corrupted files, finds duplicates with MD5 hashes, removes train/val images that are identical to test images |
| Splitting | Merges `train` + `val` and re-splits with a stratified, **patient-grouped** split (the official `val` folder is very small) |
| Pipeline | `tf.data` pipeline with images cached in RAM, mild augmentation (rotation, zoom, shift, contrast; no horizontal flips) |
| Imbalance | Class weights; evaluation with recall, specificity, F1/F2, ROC-AUC and PR-AUC, not accuracy alone |
| Tuning | Small grid search over head learning rate and dropout (validation ROC-AUC) |
| Models | Baseline CNN, MobileNetV2, DenseNet121, EfficientNetV2B0 (transfer learning with fine-tuning), plus ensembles |
| Inference tricks | Test-time augmentation and temperature-scaled (calibrated) probabilities |
| Selection | Final model and thresholds chosen on **validation** data only; the test set is used once for the final report |
| Evaluation | Metrics table, confusion matrix, ROC and precision-recall curves, bootstrap 95% confidence intervals, calibration, subgroup analysis |
| Business view | Threshold table with an adjustable cost for a missed case versus a false alarm |
| Explainability | Grad-CAM heat-maps and a t-SNE plot of the learned features |
| Error analysis | Most confident false negatives and false positives, with Grad-CAM |
| Efficiency | Parameters, size, latency per image and training time for every model |
| Deployment | `predict_xray()` function, auto-generated model card, optional Gradio web demo, zip download of all artefacts |

## 4. How to Run (Google Colab)

1. Open the notebook in Google Colab (upload the `.ipynb` file at colab.research.google.com).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all**.
4. Wait for training. Each model is saved as soon as it finishes; if Colab disconnects, run all cells again and finished models are re-loaded instead of re-trained.
5. At the end, a zip with all artefacts is downloaded.

Tip: set `QUICK_RUN = True` in the configuration cell for a one-epoch smoke test before the full run.

## 5. Configuration

All settings are in the **Configuration** cell (Section 1 of the notebook):

| Setting | Meaning | Default |
|---|---|---|
| `IMG_SIZE`, `BATCH_SIZE` | Input size and batch size | `(224, 224)`, `32` |
| `EPOCHS_CNN`, `EPOCHS_HEAD`, `EPOCHS_FT` | Epochs for the CNN, transfer-learning head, fine-tuning | `30`, `12`, `12` |
| `FT_LAYERS`, `FT_LR` | Layers unfrozen and learning rate during fine-tuning | `40`, `1e-5` |
| `TRANSFER_ARCHS` | Pre-trained backbones to train | MobileNetV2, DenseNet121, EfficientNetV2B0 |
| `RUN_TUNING`, `TUNE_GRID` | Run the quick hyper-parameter search and its grid | `True` |
| `USE_PROVIDED_VAL` | Use the official `val` folder instead of a new patient-grouped split | `False` |
| `USE_TTA` | Test-time augmentation | `True` |
| `COST_FN`, `COST_FP` | Assumed cost of a missed pneumonia case and of a false alarm | `5`, `1` |
| `QUICK_RUN` | Tiny subset and one epoch, only to test the notebook | `False` |
| `RESUME` | Re-load already trained models | `True` |
| `LAUNCH_DEMO` | Start a Gradio web demo at the end | `False` |
| `DOWNLOAD_ARTIFACTS` | Zip and download results at the end | `True` |
| `SAVE_TO_DRIVE` | Save artefacts to Google Drive instead of the Colab disk | `False` |

## 6. Outputs

Everything is written to the `saved_models/` folder (and zipped at the end):

| File | Content |
|---|---|
| `<model>.keras` | Trained model (one per network) |
| `<model>_history.json` | Training curves and training time |
| `final_config.json` | Final model, threshold, temperatures and settings needed for inference |
| `test_results.csv` | Test-set metrics for every model |
| `operating_points.csv` | Thresholds, errors and total cost for different strategies |
| `confidence_intervals.csv` | Bootstrap 95% confidence intervals for the final model |
| `model_card.md` | Purpose, data, performance and limitations of the final model |

## 7. Results

Results depend on your run, so they are not hard-coded here. After running the notebook, copy the numbers from
`test_results.csv`, `confidence_intervals.csv` and the final summary cell (Section 19):

| Metric (test set) | Value | 95% CI |
|---|---|---|
| Accuracy | | |
| Recall (sensitivity) | | |
| Specificity | | |
| Precision | | |
| ROC-AUC | | |

Final model: _(name printed by the notebook)_  |  Decision threshold: _(printed by the notebook)_

## 8. Predicting on a New Image

After running the notebook, call:

```python
label, probability = predict_xray("path/to/chest_xray.jpeg")
print(label, probability)
```

The function resizes the image, averages the final model(s) with test-time augmentation, applies the calibration and
compares the probability with the saved threshold.

## 9. Requirements

Everything below is pre-installed in Google Colab except Gradio (installed automatically when `LAUNCH_DEMO = True`):

- Python 3, TensorFlow 2.x / Keras
- NumPy, pandas, SciPy, scikit-learn
- Matplotlib, seaborn, Pillow

A GPU is strongly recommended; on CPU the notebook is very slow.

## 10. Limitations

- Patient IDs are inferred from file names; real patient metadata would give a stronger split.
- One public dataset only; other hospitals, scanners and populations may behave differently.
- Binary output only (no bacterial vs viral prediction, no other chest findings).
- Needs prospective validation and clinician review before any real-world use.

## 11. Possible Extensions

Multi-class model (bacterial / viral / normal), k-fold cross-validation, larger backbones or vision transformers,
self-supervised pre-training, uncertainty estimation (MC-dropout), and a monitored web API.

## 12. Credits

Project brief and dataset: DataMites Project Mentoring PR-0019 (DataMites Solutions Pvt Ltd).
