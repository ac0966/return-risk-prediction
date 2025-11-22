
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, brier_score_loss
from .utils import cost_curve
from .config import COST_RETURN, COST_INTERVENTION

def summarize(y_true, proba):
    ap = float(average_precision_score(y_true, proba))
    brier = float(brier_score_loss(y_true, proba))
    return {'average_precision': ap, 'brier': brier}

def plot_pr(y_true, proba):
    prec, rec, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(rec, prec)
    ax.set_xlabel('recall')
    ax.set_ylabel('precision')
    ax.set_title('Precision recall curve')
    plt.show()

def choose_threshold(y_true, proba, cost_return=COST_RETURN, cost_intervention=COST_INTERVENTION):
    cc = cost_curve(y_true, proba, cost_return=cost_return, cost_intervention=cost_intervention)
    best_t = float(cc.loc[cc['net_benefit'].idxmax(), 'threshold'])
    return best_t, cc
