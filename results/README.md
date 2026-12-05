# Results

Every run saved by `src/evaluate.py`:

- `<model>__<run>.json`: test accuracy, precision, recall, F1, ROC-AUC, confusion matrix, hyperparameters, parameters, training time
- `history_<model>__<run>.json`: training curves (CNN models)
- `figures/cm_<model>__<run>.png`: confusion matrix
- `figures/curves_<model>__<run>.png`: training and validation accuracy / loss

Load everything as one table:

```python
from evaluate import results_table
results_table('results')               # all runs
results_table('results', model='CNN')  # one ablation study
```

## Final comparison (best setting of each model, chosen on validation)

| Model | Input | Accuracy | Precision | Recall | F1-score | Learnable parameters |
|---|---|---|---|---|---|---|
| SVM | Hist + HOG + FFT | | | | | – |
| CNN (from scratch) | 128 × 128 image | | | | | |
| ResNet50 (transfer learning) | 224 × 224 image | | | | | |
| CNN-SVM | ResNet50 features | | | | | |
