"""
features.py - hand-built profile features from a user's click history, used by
the GBDT profiler (train_gbdt.py) and, later, the stealth detector.

Split into two blocks so the interest model can use user-only features:

  user features (num_categories + 3 columns)
      category share of history (one column per category, sums to <=1)
      category entropy of history
      history length (non-padding clicks)
      repeat-click rate (fraction of clicks that repeat an earlier article)

  candidate features (4 columns)
      candidate category label (categorical)
      share of the user's history in the candidate's category
      cosine similarity of candidate embedding to the user's mean history embedding
      candidate popularity (log1p train click count)

Processed in chunks so MINDlarge-sized arrays do not blow up memory
(the mean-history-embedding step alone is N x H x D floats if done at once).
"""
import numpy as np

USER_EXTRA = 3        # entropy, history length, repeat rate
CAND_COLS = 4         # cand category, cand share, cand sim, cand popularity


def build_features(hist, cand, emb, cat_label, num_categories, popularity, chunk=20_000):
    """
    hist:        (N, H) int64, news-embedding row indices, 0 = padding
    cand:        (N,)   int64, candidate row index
    emb:         (R, D) float32 news embeddings (row 0 = padding)
    cat_label:   (R,)   int64 category label per row
    popularity:  (R,)   float32 log1p train click count per row
    Returns (user_X (N, C+3), cand_X (N, 4)) as float32.
    """
    n = hist.shape[0]
    C = num_categories
    user_X = np.zeros((n, C + USER_EXTRA), dtype=np.float32)
    cand_X = np.zeros((n, CAND_COLS), dtype=np.float32)

    for s in range(0, n, chunk):
        h = hist[s:s + chunk]
        c = cand[s:s + chunk]
        valid = h != 0
        hlen = valid.sum(axis=1)
        denom = np.maximum(hlen, 1).astype(np.float32)

        cats = cat_label[h]                                              # (B, H)
        counts = np.stack([((cats == k) & valid).sum(axis=1) for k in range(C)], axis=1)
        share = counts / denom[:, None]                                  # (B, C)
        entropy = -(share * np.log(share + 1e-12)).sum(axis=1)

        # repeat rate: distinct non-padding ids after sorting; zeros (padding) sort first
        sh = np.sort(h, axis=1)
        is_new = np.ones_like(sh, dtype=bool)
        is_new[:, 1:] = sh[:, 1:] != sh[:, :-1]
        distinct = (is_new & (sh != 0)).sum(axis=1)
        repeat = np.where(hlen > 0, 1.0 - distinct / denom, 0.0)

        user_X[s:s + chunk, :C] = share
        user_X[s:s + chunk, C] = entropy
        user_X[s:s + chunk, C + 1] = hlen
        user_X[s:s + chunk, C + 2] = repeat

        # mean history embedding and candidate similarity
        hmean = (emb[h] * valid[..., None]).sum(axis=1) / denom[:, None]  # (B, D)
        cvec = emb[c]
        cos = (hmean * cvec).sum(axis=1) / (
            np.linalg.norm(hmean, axis=1) * np.linalg.norm(cvec, axis=1) + 1e-8)

        cc = cat_label[c]
        cand_X[s:s + chunk, 0] = cc
        cand_X[s:s + chunk, 1] = share[np.arange(len(c)), cc]
        cand_X[s:s + chunk, 2] = cos
        cand_X[s:s + chunk, 3] = popularity[c]

    return user_X, cand_X
