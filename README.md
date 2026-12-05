# AI-Generated vs Real Image Detection

**AIEN302 Machine Learning: Term Project, Fall 2026–2027**
Cyprus International University

## Team

| Student No | Name |
|---|---|
| 22314265 | Maryam Ahmadi |
| 22214471 | Romina Sonboldoust |
| 22010507 | Amir Mohammadi |
| 22305913 | Oumaima Nakrimi |

## Project

Binary classification of images as **Real** or **AI-generated**, comparing classical machine learning models with deep learning models.

## Dataset

**MD-SynReal12K: A Multi-Domain Benchmark Dataset for AI-Generated and Authentic Image Forensics**

- Source: Mendeley Data, https://data.mendeley.com/datasets/pjd7shvdgr (DOI: 10.17632/pjd7shvdgr.1)
- Published: 2 November 2026
- Size: 12,000 images (6,000 real, 6,000 AI-generated)
- Domains: human faces, fauna and wildlife, structured objects
- Resolution: 512 × 512, RGB
- Splits: Train / Test (80 / 20); we make validation from Train
- Licence: CC BY 4.0

## Preprocessing

Done once by `notebooks/02_preprocessing.ipynb` (see `data/README.md`):

- 43 images removed: 34 exact duplicates and 9 that were in both Train and Test
- Validation set made from 15% of the official Train set (stratified by class and domain); the official Test set is unchanged
- Final split: train 8,128 / validation 1,435 / test 2,394
- Resized to 224 × 224 RGB and re-saved with the same JPEG quality, because the original fake images had higher JPEG quality than the real ones
- Normalization when loading (each model uses its own)

## Models

Updated after the instructor's feedback (K-NN and Naive Bayes removed):

- **SVM** on hand-crafted features (colour histogram, HOG, FFT)
- **CNN** trained from scratch
- **ResNet50** with transfer learning (ImageNet weights)
- **Hybrid CNN-SVM**: ResNet50 features + SVM

## Evaluation

On the test set, for every model:

- Accuracy, precision, recall, F1-score (positive class: AI-generated)
- Confusion matrix
- Training / validation accuracy and loss curves, number of learnable parameters (CNN models)

Ablation studies:

- CNN and ResNet50: learning rate 0.01 / 0.001 with Adam and SGD, number of epochs, filter sizes (CNN)
- SVM and CNN-SVM: kernel (linear, RBF, polynomial) and C

Everyone uses `src/evaluate.py`, so all metrics are computed the same way. Results go in `results/`.
