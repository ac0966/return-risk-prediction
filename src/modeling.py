
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from .config import RANDOM_STATE, TEST_SIZE, CALIBRATION_FOLDS

def make_preprocessor(num_features, cat_features):
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(handle_unknown='ignore'))]), cat_features)
    ])

def make_estimator(y):
    pos = max(1, int((y == 1).sum()))
    neg = max(1, int((y == 0).sum()))
    spw = max(1.0, neg / pos)
    return XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, eval_metric='logloss',
        tree_method='hist', random_state=RANDOM_STATE, n_jobs=-1,
        scale_pos_weight=spw
    )

def train_calibrated(X, y, num_features, cat_features):
    pre = make_preprocessor(num_features, cat_features)
    gbm = make_estimator(y)
    pipe = Pipeline([('pre', pre), ('gbm', gbm)])
    calibrated = CalibratedClassifierCV(pipe, method='isotonic', cv=CALIBRATION_FOLDS)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    calibrated.fit(X_tr, y_tr)
    return calibrated, (X_tr, X_te, y_tr, y_te)
