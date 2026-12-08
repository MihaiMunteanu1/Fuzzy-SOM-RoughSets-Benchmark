"""Shared helpers for Research 2 (Students' Dropout, UCI 697).

Used by all notebooks so that every method sees exactly the same data,
the same 80/20 train/test split and the same evaluation measures.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

DATA_PATH = "data/students_dropout.csv"
SPLIT_PATH = "results/split.csv"
TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
SEED = 42

# Feature types (from the UCI variable table)
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
           "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International"]


def load_data():
    """Return the features (DataFrame) and the class labels (array of strings)."""
    data = pd.read_csv(DATA_PATH)
    data.columns = [c.strip().lstrip("﻿") for c in data.columns]
    X = data.drop(columns=[TARGET])
    y = np.array(data[TARGET].tolist())          # plain numpy array of strings
    return X, y


def numeric_columns(X):
    return [c for c in X.columns if c not in NOMINAL and c not in BINARY]


def load_split():
    """True for the 20% test students, False for the 80% training students (created once in 00_data_exploration)."""
    return pd.read_csv(SPLIT_PATH)["test"].values.astype(bool)


def group_rare(train_col, test_col, min_share=0.01):
    """Codes seen in less than 1% of the training students are merged into one 'other' code (-1)."""
    shares = train_col.value_counts(normalize=True)
    keep = set(shares[shares >= min_share].index)
    return train_col.where(train_col.isin(keep), -1), test_col.where(test_col.isin(keep), -1)


def encode_for_distance(X_train, X_test, return_columns=False):
    """Numeric version of the data for the distance-based methods (fuzzy k-NN and SOM).

    Nominal codes (e.g. Course = 9254) are not numbers, so they are one-hot encoded
    (rare codes grouped first) and kept as 0/1. Numeric and binary features are standardised
    with the training mean and std. (Standardising the one-hot columns too would blow up rare codes:
    a code seen in 1% of the students would get the value ~10 and dominate every distance.)
    """
    tr, te = X_train.copy(), X_test.copy()
    for c in NOMINAL:
        tr[c], te[c] = group_rare(tr[c], te[c])
    scaled = [c for c in tr.columns if c not in NOMINAL]
    mean, std = tr[scaled].mean(), tr[scaled].std().replace(0, 1)
    tr[scaled], te[scaled] = (tr[scaled] - mean) / std, (te[scaled] - mean) / std
    tr = pd.get_dummies(tr, columns=NOMINAL, dtype=float)
    te = pd.get_dummies(te, columns=NOMINAL, dtype=float).reindex(columns=tr.columns, fill_value=0.0)
    out = tr.values, te.values
    return (*out, list(tr.columns)) if return_columns else out


def g_mean(y_true, y_pred):
    recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return float(np.prod(recalls) ** (1 / len(recalls)))


def scores(y_true, y_pred):
    """All measures for one fold."""
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    row = {"Accuracy": accuracy_score(y_true, y_pred),
           "F1 macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
           "G-mean": g_mean(y_true, y_pred)}
    for c, f, r in zip(CLASSES, per_class, recalls):
        row[f"F1 {c}"] = f
        row[f"Recall {c}"] = r
    return row


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=CLASSES)


def result_table(row, metrics=("Accuracy", "F1 macro", "G-mean")):
    """The main measures on the test set, as a one-row table."""
    return pd.DataFrame({m: [round(row[m], 3)] for m in metrics})
