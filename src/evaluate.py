"""Shared evaluation for the MD-SynReal12K project.

Everyone uses these functions, so all models are measured the same way.
Labels: real = 0, fake (AI-generated) = 1. The positive class is fake.

In Colab:
    !wget -q https://raw.githubusercontent.com/mimi1479/MD-SynReal12k/main/src/evaluate.py
    from evaluate import evaluate, plot_history, keras_predict, count_params, results_table

Use these model names so the comparison table groups them correctly:
    'SVM', 'CNN', 'ResNet50', 'CNN-SVM'
"""
import json
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

CLASS_NAMES = ['real', 'fake']


def _safe(name):
    return re.sub(r'[^A-Za-z0-9._=-]+', '_', str(name)).strip('_')


def plot_confusion(cm, title='', path=None, show=True):
    """Confusion matrix with counts and row percentages."""
    cm = np.asarray(cm)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() / 2
            ax.text(j, i, f'{cm[i, j]}\n{pct[i, j]:.1f}%', ha='center', va='center',
                    color='white' if dark else 'black', fontsize=10)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def evaluate(y_true, y_pred, model, run='default', params=None, y_score=None,
             n_params=None, train_time_s=None, extra=None, out_dir='results', show=True):
    """Test-set metrics for one run. Saves:
        <out_dir>/<model>__<run>.json
        <out_dir>/figures/cm_<model>__<run>.png

    y_true, y_pred : 0/1 labels (real = 0, fake = 1)
    model          : 'SVM', 'CNN', 'ResNet50' or 'CNN-SVM'
    run            : short name of this setting, e.g. 'adam_lr0.001' or 'rbf_C10'
    params         : dict of the hyperparameters of this run (goes into the ablation table)
    y_score        : optional probability / decision score for 'fake' (adds ROC-AUC)
    n_params       : number of learnable parameters (CNN models)
    train_time_s   : training time in seconds
    extra          : optional dict of other numbers to keep, e.g. {'val_accuracy': 0.91}
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f'y_true has {len(y_true)} labels but y_pred has {len(y_pred)}')
    if not set(np.unique(np.concatenate([y_true, y_pred]))) <= {0, 1}:
        raise ValueError('Labels must be 0 (real) and 1 (fake)')

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    res = {
        'model': model,
        'run': run,
        'params': params or {},
        'n_test': int(len(y_true)),
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 4),
        'precision': round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        'f1': round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        'roc_auc': None,
        'confusion_matrix': cm.tolist(),
        'n_params': None if n_params is None else int(n_params),
        'train_time_s': None if train_time_s is None else round(float(train_time_s), 1),
        'extra': extra or {},
        'date': time.strftime('%Y-%m-%d %H:%M'),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        res['roc_auc'] = round(float(roc_auc_score(y_true, np.asarray(y_score).ravel())), 4)

    name = _safe(f'{model}__{run}')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    with open(os.path.join(out_dir, f'{name}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    plot_confusion(cm, title=f'{model} ({run})',
                   path=os.path.join(out_dir, 'figures', f'cm_{name}.png'), show=show)

    print(f"{model} [{run}]  acc {res['accuracy']:.4f} | prec {res['precision']:.4f} | "
          f"rec {res['recall']:.4f} | F1 {res['f1']:.4f}"
          + (f" | AUC {res['roc_auc']:.4f}" if res['roc_auc'] is not None else ''))
    return res


def plot_history(history, model, run='default', out_dir='results', show=True):
    """Training / validation accuracy and loss curves. Accepts a Keras History or its .history dict."""
    h = getattr(history, 'history', history)
    epochs = range(1, len(h['loss']) + 1)
    acc_key = next((k for k in ('accuracy', 'acc', 'binary_accuracy') if k in h), None)
    fig, axes = plt.subplots(1, 2 if acc_key else 1, figsize=(9 if acc_key else 4.5, 3.4))
    axes = np.atleast_1d(axes)
    panels = ([(acc_key, 'accuracy')] if acc_key else []) + [('loss', 'loss')]
    for ax, (key, label) in zip(axes, panels):
        ax.plot(epochs, h[key], label='train')
        if f'val_{key}' in h:
            ax.plot(epochs, h[f'val_{key}'], label='validation')
        ax.set_xlabel('epoch')
        ax.set_ylabel(label)
        ax.legend()
    fig.suptitle(f'{model} ({run})', fontsize=10)
    fig.tight_layout()
    name = _safe(f'{model}__{run}')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(out_dir, 'figures', f'curves_{name}.png'), dpi=150)
    with open(os.path.join(out_dir, f'history_{name}.json'), 'w') as f:
        json.dump({k: [float(v) for v in vals] for k, vals in h.items()}, f)
    if show:
        plt.show()
    plt.close(fig)


def keras_predict(model, ds, threshold=0.5):
    """y_true, y_pred, y_score from a Keras model with one sigmoid output and a tf.data dataset."""
    y_true, y_score = [], []
    for x, y in ds:
        y_true.append(np.asarray(y).ravel())
        y_score.append(np.asarray(model.predict(x, verbose=0)).ravel())
    y_true = np.concatenate(y_true).astype(int)
    y_score = np.concatenate(y_score)
    return y_true, (y_score >= threshold).astype(int), y_score


def count_params(model):
    """Number of learnable (trainable) parameters of a Keras model."""
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def results_table(out_dir='results', model=None):
    """All saved runs as one table (best F1 first). Pass model='CNN' to see one ablation study."""
    import pandas as pd
    rows = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith('.json') and not fn.startswith('history_'):
            with open(os.path.join(out_dir, fn)) as f:
                r = json.load(f)
            if 'model' not in r or (model and r['model'] != model):
                continue
            row = {'model': r['model'], 'run': r['run']}
            row.update(r.get('params', {}))
            row.update(r.get('extra', {}))
            for k in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'n_params', 'train_time_s'):
                row[k] = r.get(k)
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(['model', 'f1'], ascending=[True, False]).reset_index(drop=True)
