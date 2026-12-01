from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

METRICS = ('auroc', 'auprc', 'accuracy', 'precision', 'sensitivity', 'specificity', 'f1')


def classification_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    prediction = p > .5
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    ratio = lambda a, b: float(a / b) if b else 0.
    return {'auroc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'auprc': float(average_precision_score(y, p)) if y.sum() else None,
            'accuracy': ratio(tp + tn, len(y)), 'precision': ratio(tp, tp + fp),
            'sensitivity': ratio(tp, tp + fn), 'specificity': ratio(tn, tn + fp),
            'f1': ratio(2 * tp, 2 * tp + fp + fn), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'n': int(len(y)), 'threshold': .5}
