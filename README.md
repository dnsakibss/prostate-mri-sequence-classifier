# Why prostate MRI sequence classifiers confuse DWI and ADC across datasets

Code, figures and a demo website for the study *A Controlled Study of Why Prostate MRI Sequence Classifiers Confuse DWI and ADC Across Datasets*.

Nazmus Sakib Sami, Kanij Fatima Bushra, Afroza Amin, Raiyan Yusuf, S M Abdullah Shafi
Department of Computer Science, American International University-Bangladesh

> The paper is not published yet. This work is for research only. The model does not find cancer and must not be used for patient care.

## What we did

We trained a classifier to say if a prostate MRI slice is **T2, DWI or ADC**. We did it in both directions: trained on NCI Prostate-MRI (26 patients) and tested on PI-CAI (150 patients), and trained on PI-CAI and tested on NCI. A third dataset, ProstateX (100 patients), was used only for testing. Inside its own dataset the classifier is almost perfect. Trained on NCI, it fails on data from other hospitals, mostly by calling DWI slices ADC or T2. We tested eight training conditions, with and without AdaBN, to see what causes this and what helps.

AdaBN (adaptive batch normalisation) measures new batch-norm statistics on unlabelled target images. The weights do not change.

ResNet18 trained on NCI, mean ± standard deviation over 5 seeds:

| Test data | Model | Macro-F1 | DWI recall |
|---|---|---|---|
| PI-CAI (150 patients) | Baseline (A) | 0.621 ± 0.022 | 0.247 ± 0.004 |
| | 100 mm crop + zoom + AdaBN (K2) | 0.775 ± 0.017 | 0.515 ± 0.048 |
| ProstateX (100 patients) | Baseline (A) | 0.862 ± 0.092 | 0.770 ± 0.149 |
| | 100 mm crop + zoom + AdaBN (K2) | 0.989 ± 0.007 | 0.987 ± 0.011 |

On PI-CAI the improved model still misses about half of the DWI slices.

In the other direction (trained on PI-CAI, tested on NCI, 3 seeds) the baseline already reaches a macro-F1 of 0.959 ± 0.005, and zoom augmentation alone reaches 0.993 ± 0.004. All numbers are in `results/results_from_notebook.csv`.

The crop is set by the image width. Slices that are not square (for example 168 × 256 mm) are first resized to a square of 128 × 128 pixels, so their crop is 100 mm wide but 83 to 152 mm tall.

We tested the same models again with an exact 100 × 100 mm crop, without new training. ResNet18, mean over 5 seeds:

| Test data | AdaBN | Macro-F1, original crop | Macro-F1, 100 × 100 mm | DWI recall, original crop | DWI recall, 100 × 100 mm |
|---|---|---|---|---|---|
| PI-CAI | No | 0.684 | 0.689 | 0.226 | 0.233 |
| PI-CAI | Yes | 0.776 | 0.785 | 0.517 | 0.532 |
| ProstateX | No | 0.941 | 0.974 | 0.826 | 0.927 |
| ProstateX | Yes | 0.989 | 0.987 | 0.986 | 0.981 |

With AdaBN the results hardly change. Without AdaBN the exact crop is better on ProstateX, so part of that error came from the crop shape. The AdaBN rows were computed again with a new random order of the slices, so the original-crop values differ from the first table by up to 0.002. The standard deviations and DenseNet121 are in `results/crop_shape_check_summary.csv`.

All pictures are shown under [Figures from the paper](#figures-from-the-paper) below.

## What is in this repository

| Folder | Content |
|---|---|
| `notebooks/` | The analysis, in the order to run it |
| `figures/paper/` | The 15 pictures used in the paper, made by `6_Paper_figures`. `Figure_sources.csv` lists them |
| `figures/more/` | The 11 extra pictures made by `6_Paper_figures`, and PNG versions of the three paper figures that are PDF files |
| `results/` | The result tables, read from the notebook outputs |
| `web/` | The demo website |

| Notebook | What it does |
|---|---|
| `1_Prostate_cancer_MRI_CVPR_ProstateX` | Main analysis: data, training on NCI and PI-CAI, AdaBN, crops, segmentation, test on ProstateX |
| `2_Second_network_and_seeds` | DenseNet121, 5 seeds for both networks, statistical tests |
| `3_Shared_patients_check` | Looks for patients that are in both PI-CAI and ProstateX (9 of our 100 ProstateX patients). The same picture in journal quality is `figures/more/Extra11_shared_patients.png` |
| `4_Export_web_model` | Turns two trained models into files for the website |
| `5_Crop_shape_check` | Tests the K2 models again with an exact 100 × 100 mm crop. The results are also in `results/crop_shape_check_summary.csv` |
| `6_Paper_figures` | Saves the 15 paper figures and 11 extra figures in journal quality, from the saved results. No training |

All six notebooks are saved with their results. They run in Google Colab with a T4 GPU and keep their data in a Google Drive folder named `PROSTATE_MRI_CVPR`. The datasets are not in this repository. The two models that the website uses are in `web/model/`; the other trained models are not included.

## Figures from the paper

The pictures are direct outputs of the notebooks. Conditions: A baseline, S intensity augmentation, B broader DWI class, C zoom augmentation, D = B + C, E 192 mm window, K1 100 mm crop, K2 = K1 + C.

### Figure 1. Data and preprocessing

(a) ADC, DWI and T2 slices from NCI (top three rows) and PI-CAI (bottom three rows)

![Figure 1. Data and preprocessing: (a) ADC, DWI and T2 slices from NCI (top three rows) and PI-CAI (bottom three rows)](figures/paper/Fig01a_dataset_examples.png)

(b) The 100 mm wide central crops used for training (K1)

![Figure 1. Data and preprocessing: (b) The 100 mm wide central crops used for training (K1)](figures/paper/Fig01b_100mm_crop.png)

(c) The five NCI diffusion acquisitions, k = 0 to 4, at one slice location. The signal falls with k, so k = 4 is taken as the high-b DWI

![Figure 1. Data and preprocessing: (c) The five NCI diffusion acquisitions, k = 0 to 4, at one slice location. The signal falls with k, so k = 4 is taken as the high-b DWI](figures/paper/Fig01c_NCI_acquisitions.png)

### Figure 2. ProstateX test slices

ADC (top), DWI at b = 800 s/mm² (middle) and T2 (bottom)

![Figure 2. ProstateX test slices: ADC (top), DWI at b = 800 s/mm² (middle) and T2 (bottom)](figures/paper/Fig02_prostatex_examples.png)

### Figure 3. Baseline confusion matrices

ResNet18 on the other dataset, row-normalised, mean over seeds 0 to 2. The red box marks PI-CAI DWI predicted as ADC

![Figure 3. Baseline confusion matrices: ResNet18 on the other dataset, row-normalised, mean over seeds 0 to 2. The red box marks PI-CAI DWI predicted as ADC](figures/more/Fig03_baseline_confusion.png)

### Figure 4. Training conditions and AdaBN (ResNet18, mean over seeds 0 to 2)

(a) The baseline and conditions B to E

![Figure 4. Training conditions and AdaBN (ResNet18, mean over seeds 0 to 2): (a) The baseline and conditions B to E](figures/paper/Fig04a_classification_fixes.png)

(b) Conditions A, C and D without and with AdaBN

![Figure 4. Training conditions and AdaBN (ResNet18, mean over seeds 0 to 2): (b) Conditions A, C and D without and with AdaBN](figures/paper/Fig04b_AdaBN_scale_aug.png)

### Figure 5. Two networks, five seeds

Trained on NCI, without and with AdaBN. Large markers and bars are the mean and standard deviation, small dots are single seeds

![Figure 5. Two networks, five seeds: Trained on NCI, without and with AdaBN. Large markers and bars are the mean and standard deviation, small dots are single seeds](figures/more/Fig05_two_networks.png)

### Figure 6. Results on ProstateX

ResNet18, conditions A, C, K1 and K2, without and with AdaBN (hatched), mean and standard deviation over seeds 0 to 2

![Figure 6. Results on ProstateX: ResNet18, conditions A, C, K1 and K2, without and with AdaBN (hatched), mean and standard deviation over seeds 0 to 2](figures/more/Fig06_prostatex_results.png)

### Figure 7. How the images look

(a) Mean intensity histograms of NCI DWI (k = 0 to 4), NCI ADC, PI-CAI DWI and PI-CAI ADC

![Figure 7. How the images look: (a) Mean intensity histograms of NCI DWI (k = 0 to 4), NCI ADC, PI-CAI DWI and PI-CAI ADC](figures/paper/Fig07a_intensity_histograms.png)

(b) Central crops of each group, 80 mm wide

![Figure 7. How the images look: (b) Central crops of each group, 80 mm wide](figures/paper/Fig07b_80mm_central_crops.png)

### Figure 8. Effect of the 192 mm window (trained on PI-CAI, tested on NCI, seed 0)

(a) Confusion matrices without (left) and with (right) the window.

![Figure 8. Effect of the 192 mm window (trained on PI-CAI, tested on NCI, seed 0): (a) Confusion matrices without (left) and with (right) the window](figures/paper/Fig08a_padding_confusion.png)

(b) Six NCI ADC slices before (top) and after (bottom) the window. All six were predicted as DWI

![Figure 8. Effect of the 192 mm window (trained on PI-CAI, tested on NCI, seed 0): (b) Six NCI ADC slices before (top) and after (bottom) the window. All six were predicted as DWI](figures/paper/Fig08b_padding_slices.png)

### Figure 9. Segmentation case study

(a) PCNN failure before the field-of-view fix

![Figure 9. Segmentation case study: (a) PCNN failure before the field-of-view fix](figures/paper/Fig09a_PCNN_failure.png)

(b) Dice on the held-out centre before and after the field-of-view fix

![Figure 9. Segmentation case study: (b) Dice on the held-out centre before and after the field-of-view fix](figures/paper/Fig09b_segmentation_fov.png)

More pictures are in [figures/more](figures/more/README.md).

## The website

It runs the model in the visitor's browser with ONNX Runtime Web, so images are never uploaded. It reads DICOM (uncompressed), MHA, PNG and JPG files. It comes with 18 example slices, can compare the improved model with the baseline, and has a bright and a dark mode.

- **The model files** are in `web/model/`. They were made with notebook 4.
- **Put it online:** import this repository in [Vercel](https://vercel.com/new) and press Deploy. `vercel.json` already holds the settings. Every push to `main` updates the site.
- **Try it on your computer:** run `python -m http.server 8000 --directory web`, then open `http://localhost:8000`.

The website uses one trained model for each condition (seed 0). Its scores are close to the table above, but not the same.

## Data and licences

| Dataset | Use | Source | Licence |
|---|---|---|---|
| NCI Prostate-MRI | Training and test | [10.7937/K9/TCIA.2016.6046GUDv](https://doi.org/10.7937/K9/TCIA.2016.6046GUDv) | CC BY 3.0 |
| PI-CAI, public training and development set | Training and test | [10.5281/zenodo.6624726](https://doi.org/10.5281/zenodo.6624726) | CC BY-NC 4.0 |
| ProstateX | Test only | [10.7937/K9TCIA.2017.MURS5CL](https://doi.org/10.7937/K9TCIA.2017.MURS5CL) | CC BY 3.0 |

Some pictures here show slices from these datasets. They were resized and their brightness was scaled. Pictures with PI-CAI slices may not be used commercially.

The authors have not chosen a licence for the code yet. Please ask before you reuse it. The software in `web/vendor/` and the font in `web/fonts/` keep their own licences, which are in the same folders.
