import re
import unicodedata
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from src.metrics import KEY

DROP = set(KEY + ['day', 'target', 'query', 'title'])
# Avoid across-search, same-day aggregate features in the temporal experiment.
DROP.update(['cat_mean_price', 'cat_mean_pctr', 'loc_mean_price', 'loc_mean_pctr'])
TOKEN = re.compile(r'[^\W_]+', re.UNICODE)
NUM = re.compile(r'\d+')
TEXT_NAMES = ['word_jaccard', 'query_coverage', 'title_coverage', 'exact_text',
              'query_phrase', 'numeric_coverage', 'query_words', 'title_words',
              'prefix_coverage']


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


def normalize(x):
    s = unicodedata.normalize('NFKC', str(x)).casefold().replace('ё', 'е')
    if s.strip() in ('[скрыто]', ''):
        return ''
    return ' '.join(TOKEN.findall(s))


@lru_cache(maxsize=100000)
def query_info(q):
    words = frozenset(q.split())
    return words, frozenset(NUM.findall(q)), frozenset(w[:4] for w in words if len(w) >= 4)


def lexical(q, t):
    a, an, ap = query_info(q)
    b = set(t.split())
    bn = set(NUM.findall(t))
    bp = {w[:4] for w in b if len(w) >= 4}
    common = len(a & b)
    return (common / max(1, len(a | b)), common / max(1, len(a)),
            common / max(1, len(b)), float(bool(q) and q == t),
            float(bool(q) and (' ' + q + ' ') in (' ' + t + ' ')),
            len(an & bn) / max(1, len(an)), len(a), len(b),
            len(ap & bp) / max(1, len(ap)))


def add_text(out, raw, batch=40000):
    n = len(raw)
    vals = np.empty((n, len(TEXT_NAMES) + 2), dtype=np.float32)
    vecs = [HashingVectorizer(analyzer='word', token_pattern=r'(?u)\b\w+\b',
                              ngram_range=(1, 2), n_features=2**20,
                              alternate_sign=False, dtype=np.float32, norm='l2'),
            HashingVectorizer(analyzer='char', ngram_range=(3, 5), n_features=2**20,
                              alternate_sign=False, dtype=np.float32, norm='l2')]
    for start in range(0, n, batch):
        end = min(start + batch, n)
        q = [normalize(x) for x in raw['query'].iloc[start:end].fillna('')]
        t = [normalize(x) for x in raw['title'].iloc[start:end].fillna('')]
        vals[start:end, :len(TEXT_NAMES)] = np.asarray([lexical(a,b) for a,b in zip(q,t)], dtype=np.float32)
        for j, v in enumerate(vecs):
            x, y = v.transform(q), v.transform(t)
            vals[start:end, len(TEXT_NAMES)+j] = np.asarray(x.multiply(y).sum(axis=1)).ravel()
    names = TEXT_NAMES + ['word_hash_cosine', 'char_hash_cosine']
    for j, name in enumerate(names):
        out[name] = vals[:, j]
    for name in ['query_coverage', 'word_hash_cosine', 'char_hash_cosine', 'word_jaccard']:
        g = out.groupby('search_id', sort=False)[name]
        out[name + '_rank'] = g.rank(pct=True, method='average').astype('float32')
        out[name + '_gap'] = (g.transform('max') - out[name]).astype('float32')
    return out


def prepare(raw):
    raw = raw.sort_values(KEY, kind='stable').reset_index(drop=True)
    out = make_features(raw)
    base = [c for c in out.columns if c not in DROP]
    add_text(out, raw)
    full = [c for c in out.columns if c not in DROP]
    out = out[KEY + ['day'] + (['target'] if 'target' in out else []) + full].copy()
    for c in full:
        if c in ('category', 'location_id'):
            out[c] = out[c].astype('category')
        else:
            out[c] = out[c].astype('float32')
    return out, base, full

