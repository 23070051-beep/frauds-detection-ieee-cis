"""Decision Tree (thuat toan bo sung). Chay: python train_decision_tree.py"""
from sklearn.tree import DecisionTreeClassifier
from train_models import SEED
from extra_common import run


def make(strategy, params):
    kw = dict(max_depth=8, min_samples_leaf=50,
              class_weight="balanced" if strategy == "class_weight" else None,
              random_state=SEED)
    kw.update(params)
    return DecisionTreeClassifier(**kw)


GRID = [{"max_depth": d, "min_samples_leaf": l} for d in (6, 8, 12, 16) for l in (20, 50, 100)]

if __name__ == "__main__":
    run("DecisionTree", make, GRID, scaled=False)
