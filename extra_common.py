"""
Ham chung cho cac thuat toan bo sung (Decision Tree, Naive Bayes, SVM tuyen tinh).

KHONG sua train_models.py: file nay chi import lai load_data, apply_imbalance_strategy,
evaluate, SEED, REPORT, MODEL_DIR tu train_models.py (file do co if __name__ == "__main__"
nen import khong chay lai thi nghiem cu).

Quy trinh giong nhom da lam o train_models.py:
  1. Chay baseline voi tung chien luoc xu ly mat can bang, chon chien luoc tot nhat theo AUC-ROC tren VAL
  2. Fine-tune tham so tren VAL
  3. Danh gia mot lan tren TEST
  4. Luu xac suat du doan (val, test) de lam buoc cost-sensitive

Dau ra:
  reports/models/extra_<ten>_baseline.csv, extra_<ten>_tuning.csv, extra_<ten>_test.csv
  reports/models/<ten>_val_prob.npy, <ten>_test_prob.npy
  models/extra__<ten>.pkl   (ten file KHONG chua '__tuned__' de khong lam nhieu train_models.py)
"""
import pickle
import time
import numpy as np
import pandas as pd

from train_models import (
    load_data, apply_imbalance_strategy, evaluate, SEED, REPORT, MODEL_DIR,
)


def run(name, make, grid, scaled, strategies=("class_weight", "smote", "undersampling")):
    """
    name       : ten thuat toan (dung dat ten file ket qua)
    make       : ham make(strategy, params) -> mo hinh chua huan luyen
    grid       : danh sach dict tham so de fine-tune
    scaled     : True neu thuat toan can du lieu da scale (dung *_scaled.parquet)
    strategies : cac chien luoc mat can bang duoc thu
    """
    data = load_data()
    suffix = "lr" if scaled else "tree"
    X_tr, y_tr = data[f"train_{suffix}"]
    X_va, y_va = data[f"val_{suffix}"]
    X_te, y_te = data[f"test_{suffix}"]
    print(f"[{name}] train={X_tr.shape} | du lieu {'scaled' if scaled else 'khong scale'}")

    # 1) Baseline: thu tung chien luoc mat can bang
    base_rows, best_s, best_auc, best_data = [], None, -1.0, None
    for s in strategies:
        X_res, y_res = apply_imbalance_strategy(X_tr, y_tr, s)
        t0 = time.time()
        model = make(s, {}).fit(X_res, y_res)
        m = evaluate(model, X_va, y_va, label=f"{name}__{s} (Val)")
        base_rows.append({"model": name, "strategy": s, "auc_roc": m["auc_roc"], "auc_pr": m["auc_pr"],
                          "f1_macro": m["f1_macro"], "train_time_s": round(time.time() - t0, 1)})
        if m["auc_roc"] > best_auc:
            best_auc, best_s, best_data = m["auc_roc"], s, (X_res, y_res)
    pd.DataFrame(base_rows).to_csv(REPORT / f"extra_{name}_baseline.csv", index=False)
    print(f"[{name}] chien luoc tot nhat: {best_s} (AUC-ROC val = {best_auc:.4f})")

    # 2) Fine-tune tren VAL (dung lai du lieu da resample)
    X_res, y_res = best_data
    tune_rows, best_model, best_params, best_tune_auc = [], None, None, -1.0
    for i, p in enumerate(grid):
        t0 = time.time()
        model = make(best_s, p).fit(X_res, y_res)
        m = evaluate(model, X_va, y_va, label=f"[{i + 1}/{len(grid)}] {p} (Val)")
        tune_rows.append({"model": name, "strategy": best_s, "params": str(p), "auc_roc": m["auc_roc"],
                          "auc_pr": m["auc_pr"], "f1_macro": m["f1_macro"],
                          "train_time_s": round(time.time() - t0, 1)})
        if m["auc_roc"] > best_tune_auc:
            best_tune_auc, best_model, best_params = m["auc_roc"], model, p
    pd.DataFrame(tune_rows).to_csv(REPORT / f"extra_{name}_tuning.csv", index=False)
    print(f"[{name}] BEST: AUC-ROC val = {best_tune_auc:.4f} | params = {best_params}")

    # 3) Danh gia cuoi cung tren TEST (nguong mac dinh 0.5, giong train_models.py)
    t = evaluate(best_model, X_te, y_te, label=f"TEST {name}")
    tn, fp, fn, tp = t["confusion_matrix"].ravel()
    row = {"model": name, "strategy": best_s, "params": str(best_params),
           "auc_roc": t["auc_roc"], "auc_pr": t["auc_pr"],
           "f1_macro": t["f1_macro"], "f1_weighted": t["f1_weighted"],
           "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    pd.DataFrame([row]).to_csv(REPORT / f"extra_{name}_test.csv", index=False)

    # 4) Luu xac suat + mo hinh
    np.save(REPORT / f"{name}_val_prob.npy", best_model.predict_proba(X_va)[:, 1])
    np.save(REPORT / f"{name}_test_prob.npy", t["y_prob"])
    with open(MODEL_DIR / f"extra__{name}.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print(f"[{name}] da luu ket qua vao {REPORT}")
    return row
