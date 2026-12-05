# Data

The images are **not** stored in this repository (too large for Git). They are in Google Drive.

## Original dataset (Mendeley)

https://data.mendeley.com/datasets/pjd7shvdgr/1

```
MD-SynReal12K/
├── Train/
│   ├── REAL/  Faces/  Nature_Animals/  Objects/
│   └── FAKE/  Faces/  Nature_Animals/  Objects/
└── Test/
    ├── REAL/  Faces/  Nature_Animals/  Objects/
    └── FAKE/  Faces/  Nature_Animals/  Objects/
```

All files are JPEG, 512 × 512. There is no validation folder.

## Processed dataset (made by `notebooks/02_preprocessing.ipynb`)

```
MD-SynReal12K_224/
├── train/  real/  fake/     8,128 images
├── val/    real/  fake/     1,435 images: 15% of the official Train set (stratified by class and domain, seed 42)
└── test/   real/  fake/     2,394 images: the official Test set, unchanged
```

- 12,000 images checked, none corrupted; 43 removed (34 exact duplicates, 9 Train/Test leaks)
- RGB, 224 × 224, all saved as JPEG with the same quality (95). The originals were not equal: median JPEG quality 95 for fake and 86 for real, so a model could have learned the compression instead of the content
- Labels: `real = 0`, `fake (AI-generated) = 1`
- Normalization is done when loading (below)

Also in the shared Drive folder: `manifest.csv` (every image, its split and why it was removed), `dataset_stats.json`, `split_counts.csv` and figures for the report.

## Load it in Colab

```python
!gdown 1VnoD5xcGOnlV57Hdc9qFrl-SlVmsWWJ_ -O data.zip -q
!unzip -q data.zip -d /content/data
DATA = '/content/data/MD-SynReal12K_224'
```

**SVM (hand-crafted features):** extract features image by image.

```python
import glob, numpy as np
from PIL import Image
CLASSES = ['real', 'fake']

def iter_split(split):
    for label, cls in enumerate(CLASSES):
        for p in sorted(glob.glob(f'{DATA}/{split}/{cls}/*.jpg')):
            img = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0   # [0, 1]
            yield img, label, p
```

**ResNet50 / CNN-SVM:**

```python
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

def make_ds(split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        f'{DATA}/{split}', labels='inferred', label_mode='binary', class_names=['real', 'fake'],
        image_size=(224, 224), batch_size=32, shuffle=shuffle, seed=42)
    return ds.map(lambda x, y: (preprocess_input(x), y)).prefetch(tf.data.AUTOTUNE)
```

Everyone uses the same `train / val / test`. Never train or tune on `test`.

## Evaluate

```python
!wget -q https://raw.githubusercontent.com/mimi1479/MD-SynReal12k/main/src/evaluate.py
from evaluate import evaluate, plot_history, keras_predict, count_params

# scikit-learn model (SVM, CNN-SVM)
evaluate(y_test, clf.predict(X_test), 'SVM', 'rbf_C10', params={'kernel': 'rbf', 'C': 10})

# Keras model (CNN, ResNet50)
y_true, y_pred, y_score = keras_predict(model, test_ds)
evaluate(y_true, y_pred, 'ResNet50', 'adam_lr0.001', params={'optimizer': 'adam', 'lr': 0.001},
         y_score=y_score, n_params=count_params(model))
plot_history(history, 'ResNet50', 'adam_lr0.001')
```
