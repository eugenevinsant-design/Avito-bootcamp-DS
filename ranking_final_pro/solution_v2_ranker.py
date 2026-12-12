"""
Solution v2: Learning-to-rank with LightGBM lambdarank.

Changes vs v1:
  - Lower learning_rate (0.02) + longer patience (200) -> stable best_iter
  - 3-seed bagging per fold -> lower variance
  - OOF-based blend with pctr (per-group rank normalization) -> uses
    complementary signal, validated on the actual metric
  - Writes submission_v2.csv + packs submission-v2-top10.txt

Run:
    python -u solution_v2_ranker.py
"""
import os
import subprocess
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
N_FOLDS = 5
SEEDS = [42, 7, 2024]

# LightGBM lambdarank requires contiguous labels 0..K-1.
# Original gains are {0,1,3}; label_gain is indexed by the (contiguous) label.
LABEL_MAP = {0: 0, 1: 1, 3: 2}


# ============================================================
# Metric
# ============================================================
def ndcg_at_k(y_true, y_pred, groups, item_ids, k=10):
    df = pd.DataFrame({"g": groups, "y": y_true, "p": y_pred, "it": item_ids})
    ranked = df.sort_values(["g", "p", "it"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby("g").cumcount() + 1
    top = ranked[ranked["rank"] <= k]
    dcg = top.groupby("g").apply(
        lambda x: (x["y"] / np.log2(x["rank"] + 1)).sum(), include_groups=False
    )

    ideal = df.sort_values(["g", "y", "it"], ascending=[True, False, True])
    ideal["rank"] = ideal.groupby("g").cumcount() + 1
    itop = ideal[ideal["rank"] <= k]
    idcg = itop.groupby("g").apply(
        lambda x: (x["y"] / np.log2(x["rank"] + 1)).sum(), include_groups=False
    )

    has_action = df.groupby("g")["y"].max() > 0
    eval_groups = idcg.index[has_action.values]
    if len(eval_groups) == 0:
        return 0.0
    d = dcg.reindex(eval_groups).fillna(0.0)
    i = idcg.reindex(eval_groups).replace(0, np.nan)
    return float((d / i).fillna(0.0).mean())


# ============================================================
# Per-group rank normalization (scale-free blending)
# ============================================================
def group_rank_norm(scores, groups):
    """Map scores to [0,1] percentile within each group."""
    s = pd.Series(np.asarray(scores, dtype=float))
    g = pd.Series(np.asarray(groups))
    return s.groupby(g).rank(method="average", pct=True).to_numpy()


# ============================================================
# Feature engineering (same as v1)
# ============================================================
def make_features(df):
    out = df.copy()

    q = out["query"].fillna("")
    t = out["title"].fillna("")
    out["query_len"] = q.str.len()
    out["title_len"] = t.str.len()
    out["query_has_text"] = (q.str.strip() != "") & (q != "[скрыто]")
    out["title_has_text"] = (t.str.strip() != "") & (t != "[скрыто]")
    out["query_is_short"] = out["query_len"] < 5

    hist_cols = [
        "user_item_hours_since_view",
        "user_logcat_view_share_7d",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
    ]
    for c in hist_cols:
        out[f"{c}_is_null"] = out[c].isna().astype(int)

    out["has_item_view"] = out["user_item_hours_since_view"].notna().astype(int)
    out["has_logcat_view"] = out["user_logcat_hours_since_view"].notna().astype(int)
    out["user_item_hours_since_view"] = out["user_item_hours_since_view"].fillna(-1.0)
    out["user_logcat_hours_since_view"] = out["user_logcat_hours_since_view"].fillna(-1.0)

    for c in [
        "user_logcat_view_share_7d",
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
    ]:
        out[c] = out[c].fillna(-1.0)

    out["log_price"] = np.log1p(out["price"].clip(lower=0))
    out["log_views"] = np.log1p(out["user_views_7d"].fillna(0))
    out["log_item_views"] = np.log1p(out["user_item_views_7d"].fillna(0))
    out["log_logcat_views"] = np.log1p(out["user_logcat_views_7d"].fillna(0))
    out["item_view_ratio"] = out["log_item_views"] / (out["log_logcat_views"] + 1e-6)

    out["price_x_pctr"] = out["log_price"] * out["pctr"]
    out["age_x_price"] = out["item_age_days"].fillna(-1) * out["log_price"]

    out["user_known"] = out["user_known"].fillna(0)
    out["user_history_present"] = out["user_history_present"].fillna(0)
    out["known_and_history"] = (
        (out["user_known"] == 1) & (out["user_history_present"] == 1)
    ).astype(int)

    out["group_size"] = out.groupby("search_id", sort=False)["item_id"].transform("size")
    out["group_price_mean"] = out.groupby("search_id", sort=False)["price"].transform("mean")
    out["group_pctr_mean"] = out.groupby("search_id", sort=False)["pctr"].transform("mean")
    out["group_pctr_max"] = out.groupby("search_id", sort=False)["pctr"].transform("max")
    out["price_vs_group_mean"] = out["log_price"] - np.log1p(out["group_price_mean"].clip(lower=0))

    out["pctr_rank_in_group"] = (
        out.groupby("search_id", sort=False)["pctr"]
        .rank(ascending=False, method="first")
        .astype(int)
    )

    out["cat_mean_price"] = out.groupby("category", sort=False)["price"].transform("mean")
    out["cat_mean_pctr"] = out.groupby("category", sort=False)["pctr"].transform("mean")
    out["loc_mean_price"] = out.groupby("location_id", sort=False)["price"].transform("mean")
    out["loc_mean_pctr"] = out.groupby("location_id", sort=False)["pctr"].transform("mean")

    return out


def sort_by_group(df, group_col="search_id"):
    return df.sort_values(group_col, kind="mergesort").reset_index(drop=True)


# ============================================================
# Main
# ============================================================
def main():
    print("Loading data...")
    train = pd.read_csv("train.csv.gz")
    test = pd.read_csv("test.csv.gz")
    submission = pd.read_csv("sample_submission.csv")
    print(f"Train: {train.shape}, Test: {test.shape}, Submission: {submission.shape}")

    print("\nFeature engineering...")
    train = make_features(train)
    test = make_features(test)

    drop_cols = {"search_id", "item_id", "day", "target", "query", "title"}
    feature_cols = [c for c in train.columns if c not in drop_cols]
    for c in ["category", "location_id"]:
        train[c] = train[c].astype("category")
        test[c] = test[c].astype("category")
    print(f"Features: {len(feature_cols)}")

    train_sorted = sort_by_group(train, "search_id")
    test_sorted = sort_by_group(test, "search_id")

    y = train_sorted["target"].to_numpy(dtype=np.int32)
    groups = train_sorted["search_id"].to_numpy()
    item_ids = train_sorted["item_id"].to_numpy()
    X = train_sorted[feature_cols]

    X_test = test_sorted[feature_cols]
    test_search_ids = test_sorted["search_id"].to_numpy()
    test_item_ids = test_sorted["item_id"].to_numpy()
    test_pctr = test_sorted["pctr"].to_numpy(dtype=float)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "label_gain": [0, 1, 3],
        "boosting_type": "gbdt",
        "n_estimators": 5000,
        "learning_rate": 0.02,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "verbose": -1,
        "n_jobs": -1,
    }

    gkf = GroupKFold(n_splits=N_FOLDS)
    oof_preds = np.zeros(len(train_sorted), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)
    fold_ndcgs = []
    best_iters = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
        tr_df = train_sorted.iloc[tr_idx].sort_values("search_id", kind="mergesort").reset_index(drop=True)
        va_df = train_sorted.iloc[va_idx].sort_values("search_id", kind="mergesort").reset_index(drop=True)

        X_tr = tr_df[feature_cols]
        y_tr = tr_df["target"].map(LABEL_MAP).to_numpy(dtype=np.int32)
        g_tr = tr_df.groupby("search_id", sort=False).size().to_numpy()

        X_va = va_df[feature_cols]
        y_va_mapped = va_df["target"].map(LABEL_MAP).to_numpy(dtype=np.int32)
        g_va = va_df.groupby("search_id", sort=False).size().to_numpy()

        va_pred_bag = np.zeros(len(va_df), dtype=np.float64)
        test_pred_bag = np.zeros(len(X_test), dtype=np.float64)

        for seed in SEEDS:
            p = dict(params)
            p["random_state"] = seed
            model = lgb.LGBMRanker(**p)
            model.fit(
                X_tr, y_tr, group=g_tr,
                eval_set=[(X_va, y_va_mapped)],
                eval_group=[g_va],
                eval_at=[10],
                callbacks=[
                    lgb.early_stopping(200, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
            best_iters.append(int(model.best_iteration_ or p["n_estimators"]))
            va_pred_bag += model.predict(X_va) / len(SEEDS)
            test_pred_bag += model.predict(X_test) / len(SEEDS)

        oof_preds[va_idx] = va_pred_bag
        test_preds += test_pred_bag / N_FOLDS

        fold_ndcg = ndcg_at_k(
            va_df["target"].to_numpy(dtype=np.float64),
            va_pred_bag,
            va_df["search_id"].to_numpy(),
            va_df["item_id"].to_numpy(),
            k=10,
        )
        fold_ndcgs.append(fold_ndcg)
        print(f"  Fold {fold}: NDCG@10 = {fold_ndcg:.6f}  (bagged)")

    # --- OOF evaluation: ranker, pctr, blends ---
    y_orig = train_sorted["target"].to_numpy(dtype=np.float64)
    pctr_train = train_sorted["pctr"].to_numpy(dtype=float)

    ranker_norm = group_rank_norm(oof_preds, groups)
    pctr_norm = group_rank_norm(pctr_train, groups)

    print("\n--- OOF NDCG@10 comparison ---")
    print(f"fold mean (ranker)     : {np.mean(fold_ndcgs):.6f}")
    print(f"pooled ranker          : {ndcg_at_k(y_orig, oof_preds, groups, item_ids):.6f}")
    print(f"pooled pctr            : {ndcg_at_k(y_orig, pctr_train, groups, item_ids):.6f}")

    best_w, best_ndcg = None, -1.0
    for w in [0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        blended = w * ranker_norm + (1.0 - w) * pctr_norm
        s = ndcg_at_k(y_orig, blended, groups, item_ids)
        print(f"blend w_ranker={w:.2f}      : {s:.6f}")
        if s > best_ndcg:
            best_ndcg, best_w = s, w

    print(f"\nBest blend: w_ranker={best_w:.2f}  OOF NDCG@10={best_ndcg:.6f}")
    print(f"Best iters (all seeds): {sorted(set(best_iters))}")

    # --- Apply blend to test ---
    print("\nGenerating submission...")
    test_ranker_norm = group_rank_norm(test_preds, test_search_ids)
    test_pctr_norm = group_rank_norm(test_pctr, test_search_ids)
    test_blended = best_w * test_ranker_norm + (1.0 - best_w) * test_pctr_norm

    pred_df = pd.DataFrame(
        {"search_id": test_search_ids, "item_id": test_item_ids, "score": test_blended}
    )
    out = submission[["search_id", "item_id"]].merge(
        pred_df, on=["search_id", "item_id"], how="left", validate="one_to_one"
    )
    if out["score"].isna().any():
        raise RuntimeError("Missing predictions after merge")

    out["score"] = out["score"].round(6)
    out.to_csv("submission_v2.csv", index=False)
    print(f"submission_v2.csv saved: {out.shape}")

    packed_out = "submission-v2-top10.txt"
    if os.path.exists(packed_out):
        os.remove(packed_out)
    result = subprocess.run(
        ["python", "pack_submission.py", "submission_v2.csv",
         "--candidates", "test.csv.gz", "--output", packed_out],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    print(f"Done. Packed: {packed_out}")


if __name__ == "__main__":
    main()
