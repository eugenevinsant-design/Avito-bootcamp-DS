import numpy as np

def add_context(df, cols):
    cols = list(cols)
    def add(name, values):
        df[name] = np.asarray(values, dtype=np.float32)
        cols.append(name)
    fields = ['pctr', 'log_price', 'item_age_days', 'user_item_views_7d',
              'user_logcat_views_7d', 'query_coverage', 'word_hash_cosine',
              'char_hash_cosine']
    for c in fields:
        g = df.groupby('search_id', sort=False)[c]
        mean = g.transform('mean')
        std = g.transform('std')
        add(c + '_ctx_z', (df[c] - mean) / (std + 1e-6))
        add(c + '_ctx_rank', g.rank(pct=True, method='average'))
        add(c + '_ctx_gap', g.transform('max') - df[c])
    med = df.groupby('search_id', sort=False)['log_price'].transform('median')
    add('price_abs_group_median', (df.log_price - med).abs())
    hist = df['price_vs_user_logcat_median_7d'].where(df['price_vs_user_logcat_median_7d_is_null'] == 0)
    add('price_abs_user_deviation', hist.abs())
    add('price_user_cheaper', (hist < 0).where(hist.notna()))
    add('pctr_x_text', df.pctr * df.word_hash_cosine)
    add('pctr_x_coverage', df.pctr * df.query_coverage)
    add('price_match_x_pctr', np.exp(-hist.abs()) * df.pctr)
    add('item_view_share', df.user_item_views_7d / (1 + df.user_views_7d))
    return cols

