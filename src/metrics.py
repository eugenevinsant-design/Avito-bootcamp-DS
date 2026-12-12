import numpy as np
import pandas as pd

KEY = ['search_id', 'item_id']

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


def group_rank_norm(scores, groups):
    """Map scores to [0,1] percentile within each group."""
    s = pd.Series(np.asarray(scores, dtype=float))
    g = pd.Series(np.asarray(groups))
    return s.groupby(g).rank(method="average", pct=True).to_numpy()


def group_sizes(df):
    return df.groupby('search_id', sort=False).size().to_numpy(dtype=np.int32)


def rank_metric(y_true, y_pred, weight=None, group=None):
    # Labels in LightGBM are 0,1,2; original gains are 0,1,3.
    y = np.array([0., 1., 3.])[np.asarray(y_true, dtype=np.int32)]
    sizes = np.asarray(group, dtype=np.int64)
    gid = np.repeat(np.arange(len(sizes)), sizes)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    pos = np.arange(len(y)) - start[gid] + 1
    discount = np.where(pos <= 10, 1 / np.log2(pos + 1), 0.)
    # Rows are sorted by item_id within each search, so index breaks score ties.
    order = np.lexsort((np.arange(len(y)), -np.asarray(y_pred), gid))
    ideal = np.lexsort((np.arange(len(y)), -y, gid))
    dcg = np.bincount(gid, weights=y[order] * discount, minlength=len(sizes))
    idcg = np.bincount(gid, weights=y[ideal] * discount, minlength=len(sizes))
    good = idcg > 0
    score = float(np.mean(dcg[good] / idcg[good])) if good.any() else 0.
    return 'ndcg_action10', score, True


def labels(df):
    return df['target'].map({0:0, 1:1, 3:2}).to_numpy(dtype=np.int32)


def evaluate(df, preds):
    return rank_metric(labels(df), preds, group=group_sizes(df))[1]


def ordered(df):
    return df.sort_values(KEY, kind='stable').reset_index(drop=True)


def gain_target(df):
    y = df.target.to_numpy(dtype=np.float64)
    sizes = group_sizes(df).astype(np.int64)
    gid = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.arange(len(y)) - np.repeat(np.r_[0, np.cumsum(sizes)[:-1]], sizes) + 1
    order = np.lexsort((np.arange(len(y)), -y, gid))
    discount = np.where(pos <= 10, 1 / np.log2(pos + 1), 0.)
    idcg = np.bincount(gid, weights=y[order] * discount, minlength=len(sizes))[gid]
    return np.divide(y, idcg, out=np.zeros_like(y), where=idcg > 0)

