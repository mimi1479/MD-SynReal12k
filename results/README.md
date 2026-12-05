# Results

One folder per model (`cnn/`, `svm/`, `resnet50/`, `cnn_svm/`) and `data/` for the dataset statistics.

Every run saved by `src/evaluate.py`:

- `<model>__<run>.json`: test accuracy, precision, recall, F1, ROC-AUC, confusion matrix, hyperparameters, parameters, training time
- `history_<model>__<run>.json`: training curves (CNN models)
- `figures/cm_<model>__<run>.png`: confusion matrix
- `figures/curves_<model>__<run>.png`: training and validation accuracy / loss

Load everything as one table:

```python
from evaluate import results_table
results_table('results/cnn')            # all CNN runs (ablation study)
```

## Final comparison (best setting of each model, chosen on validation)

| Model | Input | Accuracy | Precision | Recall | F1-score | Learnable parameters |
|---|---|---|---|---|---|---|
| SVM | Hist + HOG + FFT | | | | | – |
| CNN (from scratch) | 128 × 128 image | 0.9591 | 0.9584 | 0.9600 | 0.9592 | 389,153 |
| ResNet50 (transfer learning) | 224 × 224 image | | | | | |
| CNN-SVM | ResNet50 features | | | | | |

CNN: best setting chosen on validation = 3 × 3 kernels, Adam, learning rate 0.001, 15 epochs. Over 3 seeds the test accuracy is 0.9564 ± 0.0028. Full ablation: `cnn/cnn_ablation_table.csv`.
