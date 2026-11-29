"""
attack_gbdt.py - query-based refinement for the GBDT attacker (used by attack.py).

Trees are not differentiable, so the GBDT attacker cannot be guided by gradients.
Instead, each accepted fake history is refined by greedy local search that
queries the attacker's own interest model:

  repeat up to `steps` times:
    - propose variants: replace one slot of the current history with an article,
      drawn from target-category articles (raises target share) or from non-target
      popularity-sampled articles (lowers it). `n_moves` of each kind per slot.
    - score all variants in one batch with the attacker's interest model and
      compute P(target | user features) for each;
    - keep only variants that pass the stealth check (all four profile features
      inside the real [lo, hi] range);
    - move to the best such variant if it beats the current P(target); else stop.

The interest model only sees user-level features (category shares, category
entropy, history length, repeat rate), so the search is effectively a search over
category composition under the stealth bounds. Article identity matters only
through its category.

User features come from features.build_features so the attacker sees exactly the
features it was trained on.
"""
import numpy as np
import xgboost as xgb

from features import build_features


class GBDTInterestOracle:
    def __init__(self, prefix, num_categories, emb, cat_label):
        import json
        with open(f"{prefix}_meta.json") as f:
            meta = json.load(f)
        self.best_iter = meta["interest_best_iteration"]
        self.booster = xgb.Booster()
        self.booster.load_model(f"{prefix}_interest.json")
        self.C = num_categories
        self.emb = emb
        self.cat_label = cat_label
        self.pop = np.zeros(emb.shape[0], dtype=np.float32)

    def user_features(self, hist_batch):
        """(V, H) padded histories -> (V, C+3) user features, identical to training."""
        dummy_cand = np.zeros(len(hist_batch), dtype=np.int64)
        user_X, _ = build_features(hist_batch, dummy_cand, self.emb, self.cat_label,
                                   self.C, self.pop)
        return user_X

    def stealth_features(self, user_X, t):
        """Reorder user features to the detector's (hist_len, entropy, repeat, target_share)."""
        C = self.C
        return np.stack([user_X[:, C + 1], user_X[:, C], user_X[:, C + 2], user_X[:, t]], axis=1)

    def p_target(self, user_X, t):
        dm = xgb.DMatrix(user_X)
        probs = self.booster.predict(dm, iteration_range=(0, self.best_iter + 1))
        return probs[:, t]


def refine_history(hist_pad, oracle, t, lo, hi, target_rows, nontarget_rows, p_fill_nt_nt,
                   rng, steps=10, n_moves=10, max_len=50):
    """
    hist_pad: (max_len,) padded history (left-padded, 0 = padding) that already
              passes the stealth check.
    Returns (refined_history, p_before, p_after).
    """
    cur = hist_pad.copy()
    cur_X = oracle.user_features(cur[None, :])
    p_cur = float(oracle.p_target(cur_X, t)[0])
    p_before = p_cur
    filled = np.flatnonzero(cur != 0)
    if len(filled) == 0:
        return cur, p_before, p_before

    for _ in range(steps):
        variants = []
        for slot in filled:
            tgt = rng.choice(target_rows, size=n_moves, replace=True)
            non = rng.choice(nontarget_rows, size=n_moves, replace=True, p=p_fill_nt_nt)
            for art in np.concatenate([tgt, non]):
                v = cur.copy()
                v[slot] = art
                variants.append(v)
        V = np.stack(variants)
        vX = oracle.user_features(V)
        ok = np.all((oracle.stealth_features(vX, t) >= lo) &
                    (oracle.stealth_features(vX, t) <= hi), axis=1)
        if not ok.any():
            break
        p_v = oracle.p_target(vX, t)
        p_v = np.where(ok, p_v, -np.inf)
        best = int(np.argmax(p_v))
        if p_v[best] <= p_cur + 1e-6:
            break
        cur = V[best]
        p_cur = float(p_v[best])
        filled = np.flatnonzero(cur != 0)
    return cur, p_before, p_cur
