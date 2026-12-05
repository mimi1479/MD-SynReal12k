# Notebooks

Run in Google Colab.

| # | Notebook | Content |
|---|---|---|
| 01 | `01_data_check.ipynb` | Quick first look at the raw dataset (replaced by 02) |
| 02 | `02_preprocessing.ipynb` | Full data step: download, corrupted / duplicate / leakage checks, validation split, resize to 224 × 224, same JPEG quality, statistics and figures |
| 03 | `03_svm.ipynb` | Colour histogram, HOG and FFT features + SVM, kernel ablation |
| 04 | `04_cnn_scratch.ipynb` | CNN from scratch (cosine learning rate, best validation epoch): optimizer × learning rate, filter size, epochs and seed ablation |
| 05 | `05_resnet50.ipynb` | ResNet50 transfer learning: learning rate and optimizer ablation |
| 06 | `06_cnn_svm.ipynb` | ResNet50 features + SVM, kernel ablation |
| 07 | `07_comparison.ipynb` | Final comparison table and confusion matrices |

**Rules**

- Load the data as shown in `data/README.md`, so everyone uses the same train / val / test.
- Evaluate with `src/evaluate.py` and use the model names `SVM`, `CNN`, `ResNet50`, `CNN-SVM`.
- Choose the best setting by **validation** accuracy. Use test only for the final numbers.
- Put the result JSON files and figures in `results/`.
