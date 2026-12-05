"""Gaussian Naive Bayes (thuat toan bo sung). Chay: python train_naive_bayes.py"""
from sklearn.naive_bayes import GaussianNB
from extra_common import run


def make(strategy, params):
    kw = dict(var_smoothing=1e-9)
    kw.update(params)
    return GaussianNB(**kw)


GRID = [{"var_smoothing": v} for v in (1e-9, 1e-7, 1e-5, 1e-3, 1e-1)]

if __name__ == "__main__":
    # GaussianNB khong co class_weight nen chi thu SMOTE va undersampling
    run("NaiveBayes", make, GRID, scaled=True, strategies=("smote", "undersampling"))
