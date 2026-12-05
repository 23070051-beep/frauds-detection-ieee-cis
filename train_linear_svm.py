"""SVM tuyen tinh (SGD, loss modified_huber) - thuat toan bo sung. Chay: python train_linear_svm.py"""
from sklearn.linear_model import SGDClassifier
from train_models import SEED
from extra_common import run


def make(strategy, params):
    kw = dict(loss="modified_huber", alpha=1e-4, max_iter=1000, tol=1e-3,
              class_weight="balanced" if strategy == "class_weight" else None,
              random_state=SEED)
    kw.update(params)
    return SGDClassifier(**kw)


GRID = [{"alpha": a} for a in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)]

if __name__ == "__main__":
    run("LinearSVM", make, GRID, scaled=True)
