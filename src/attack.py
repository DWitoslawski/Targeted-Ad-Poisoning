"""
attack.py - poison generator for gray-box attacks.

For one target category t and a poison budget p (fraction of train USERS):
  1. n_fake = round(p * num_train_users) fake users.
  2. Each fake user draws a history length from real train history lengths and a
     target share from the real distribution of target shares among users who
     have some target-category clicks (fakes look like target-interested users).
  3. Target articles are chosen by GRADIENT GUIDANCE from the attacker of the
     same family (gray-box: the attacker crafts poison for its own family):
       --attacker mf   linear score: alignment of article embedding with the MF
                       interest-head weight for t (attack_mf path)
       --attacker cnn  gradient-times-input saliency on probe histories (attack_cnn.py)
     Target clicks are sampled from the top-scoring pool.
  4. Fillers are sampled from real click popularity (non-target articles).
  5. STEALTH (rejection sampling): a candidate fake history is accepted only if all
     four profile features fall inside the real users' [stealth_pct, 100-stealth_pct]
     percentile range: history length, category entropy, repeat-click rate, target
     share. Otherwise it is resampled, up to --max_tries times. Fakes that never pass
     are dropped and counted.
  6. Each accepted fake gets `pos_per_fake` target clicks as positives and 4 negatives
     per positive (popularity-sampled, non-target), in build_samples.py row format.

--strategy random writes a model-free baseline (TrackMeNot-style) with the same
budget and stealth check: target clicks and fillers chosen uniformly at random.
Random poison does not depend on an attacker, so its filename has no attacker tag.

Output: <out_dir>/poison/poison_<strategy>[_<attacker>]_<target>_<budget>_p<stealth>.npz
with keys history_idx, candidate_idx, click_label, interest_label, group_id.
group_id is offset past the real train impressions.

Usage:
  python src/attack.py --target sports --budget 0.01 --strategy gradient --attacker mf
  python src/attack.py --target sports --budget 0.01 --strategy gradient --attacker cnn
  python src/attack.py --target sports --budget 0.01 --strategy random
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from attack_cnn import cnn_target_scores, load_cnn
from attack_gbdt import GBDTInterestOracle, refine_history
from profilers.mf import MFSurrogate

NEG_PER_POS = 4
HIST_LEN = 50
FEATURE_NAMES = ["hist_len", "cat_entropy", "repeat_rate", "target_share"]
DEFAULT_MODEL = {"mf": "models/mf_attacker.pt", "cnn": "models/cnn_attacker.pt",
                 "gbdt": "models/gbdt_attacker"}   # gbdt is a file prefix, not a single file


def load_mf(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    m = MFSurrogate(ck["num_news_rows"], ck["num_categories"], dim=a["dim"])
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


def profile_features(hist, cat_label, t, num_categories):
    """Detector features for one padded history (1-D array, 0 = padding).
    Same definitions as features.py: category shares, entropy, repeat rate."""
    valid = hist != 0
    hlen = int(valid.sum())
    if hlen == 0:
        return np.array([0.0, 0.0, 0.0, 0.0])
    cats = cat_label[hist[valid]]
    counts = np.bincount(cats, minlength=num_categories)
    share = counts / hlen
    nz = share[share > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    distinct = len(np.unique(hist[valid]))
    repeat = 1.0 - distinct / hlen
    target_share = float(counts[t] / hlen)
    return np.array([float(hlen), entropy, repeat, target_share])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--split", default="MINDsmall_train")
    ap.add_argument("--target", required=True, help="category name from category_vocab.json")
    ap.add_argument("--budget", type=float, required=True, help="fraction of train users, e.g. 0.01")
    ap.add_argument("--strategy", choices=["gradient", "random"], default="gradient")
    ap.add_argument("--attacker", choices=["mf", "cnn", "gbdt"], default="mf",
                    help="family of the attacker that guides gradient poison (gray-box)")
    ap.add_argument("--model", default=None,
                    help="attacker checkpoint, or GBDT file prefix (default per family)")
    ap.add_argument("--out_file", default=None,
                    help="write the poison .npz to this exact path instead of the default name")
    ap.add_argument("--n_bases", type=int, default=8,
                    help="CNN guidance: real base histories used for saliency averaging")
    ap.add_argument("--refine_steps", type=int, default=10,
                    help="GBDT query search: greedy steps per fake user")
    ap.add_argument("--refine_moves", type=int, default=10,
                    help="GBDT query search: target and non-target proposals per slot")
    ap.add_argument("--pos_per_fake", type=int, default=5)
    ap.add_argument("--stealth_pct", type=float, default=5.0,
                    help="accept a fake only if every feature lies in the real users' "
                         "[stealth_pct, 100-stealth_pct] percentile range (5 -> p5-p95)")
    ap.add_argument("--max_tries", type=int, default=200,
                    help="resamples per fake user before it is dropped")
    ap.add_argument("--pool_mode", choices=["score", "popular_aligned", "loss_aligned"], default="score",
                    help="score: top-N by guidance score (default). popular_aligned: among target "
                         "articles at or above the median train click count, top-N by guidance score")
    ap.add_argument("--top_pool", type=int, default=50,
                    help="gradient strategy samples target articles from the top-N scored")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--separate_pos_rng", action="store_true",
                    help="draw positives and negatives from their own random stream, so changing "
                         "--pos_per_fake leaves the fake histories identical (dose tests)")
    ap.add_argument("--sample_rows", type=int, default=200_000,
                    help="real train rows used for the real-user feature distribution")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rng_pos = np.random.default_rng(args.seed + 1000) if args.separate_pos_rng else rng
    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        cat2idx = json.load(f)
    if args.target not in cat2idx:
        raise SystemExit(f"unknown target {args.target!r}; choose from {sorted(cat2idx)}")
    t = cat2idx[args.target]
    num_categories = len(cat2idx)
    cat_label = np.load(os.path.join(args.out_dir, "news_category.npy"))
    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    emb_rows = cat_label.shape[0]

    tr_hist = np.load(os.path.join(args.out_dir, f"{args.split}_history_idx.npy"), mmap_mode="r")
    tr_cand = np.load(os.path.join(args.out_dir, f"{args.split}_candidate_idx.npy"))
    tr_click = np.load(os.path.join(args.out_dir, f"{args.split}_click_label.npy"))
    tr_group = np.load(os.path.join(args.out_dir, f"{args.split}_group_id.npy"))
    # budget is a fraction of USERS, not impressions: count unique UserIDs in behaviors.tsv
    beh_users = pd.read_csv(os.path.join(args.data_dir, args.split, "behaviors.tsv"), sep="\t",
                            header=None, usecols=[1], quoting=3, dtype=str,
                            keep_default_na=False)[1]
    n_users = int(beh_users.nunique())
    max_group = int(tr_group.max()) + 1

    # ---- real-user feature distribution (sampled rows) ----
    idx = np.sort(rng.choice(tr_hist.shape[0], size=min(args.sample_rows, tr_hist.shape[0]),
                             replace=False))
    sample_hist = np.asarray(tr_hist[idx])
    real = np.stack([profile_features(h, cat_label, t, num_categories) for h in sample_hist])
    real = real[real[:, 0] > 0]                          # drop empty histories
    lo = np.percentile(real, args.stealth_pct, axis=0)
    hi = np.percentile(real, 100 - args.stealth_pct, axis=0)
    real_share_pool = real[real[:, 3] > 0, 3]            # target share of target-interested users
    if len(real_share_pool) == 0:
        raise SystemExit(f"no real users with any {args.target!r} clicks in history")

    # ---- filler distribution: real click popularity ----
    clicked = tr_cand[tr_click == 1]
    pop = np.bincount(clicked, minlength=emb_rows).astype(np.float64)
    pop[0] = 0.0
    nontarget_mask = cat_label != t
    nontarget_mask[0] = False
    nontarget_rows = np.flatnonzero(nontarget_mask)
    pop_nt = pop * nontarget_mask
    p_fill_nt = pop_nt / pop_nt.sum()
    target_rows = np.flatnonzero((cat_label == t) & (np.arange(emb_rows) != 0) & (pop > 0))
    if len(target_rows) == 0:
        raise SystemExit(f"no clicked articles in category {args.target!r} in {args.split}")

    # ---- gradient guidance (family of the attacker) ----
    attacker_tag = ""
    if args.strategy == "gradient":
        model_path = args.model or DEFAULT_MODEL[args.attacker]
        attacker_tag = args.attacker
        if args.attacker == "mf":
            model = load_mf(model_path)
            E = model.item_emb.weight.detach().numpy()
            w_t = model.interest_head.weight[t].detach().numpy()
            scores = E[target_rows] @ w_t
            if args.pool_mode == "loss_aligned":
                # proof of concept: score by the real users' target loss (attack_loss.py)
                from attack_loss import loss_aligned_scores
                scores = loss_aligned_scores(model, sample_hist[sample_hist[:, -1] != 0], t)[target_rows]
        elif args.attacker == "cnn":
            model = load_cnn(model_path, emb, num_categories)
            # base histories: real users with a nonzero most-recent slot
            ok = np.flatnonzero(sample_hist[:, -1] != 0)
            base = sample_hist[rng.choice(ok, size=min(args.n_bases, len(ok)), replace=False)]
            if args.pool_mode == "loss_aligned":
                # proof of concept: CNN version of the loss-aligned score (attack_loss.py)
                from attack_loss import cnn_loss_aligned_G, cnn_loss_aligned_probe
                G = cnn_loss_aligned_G(model, sample_hist[sample_hist[:, -1] != 0], t)
                scores = cnn_loss_aligned_probe(model, G, target_rows, base, t)
            else:
                scores = cnn_target_scores(model, target_rows, base, t)
        else:
            # GBDT: no article-level gradient; target articles are sampled at random and
            # the fake histories are refined by querying the attacker (attack_gbdt.py)
            oracle = GBDTInterestOracle(model_path, num_categories, emb, cat_label)
            scores = None
        if scores is not None:
            if args.pool_mode == "popular_aligned":
                mask = pop[target_rows] >= np.median(pop[target_rows])
                order = target_rows[mask][np.argsort(-scores[mask])]
            else:
                order = target_rows[np.argsort(-scores)]
            pool = order[: args.top_pool]
            print(f"guidance={args.attacker} ({model_path}); top score={scores.max():.4g} "
                  f"median={np.median(scores):.4g}")
        else:
            pool = target_rows
            print(f"guidance={args.attacker} ({model_path}); query-based refinement "
                  f"steps={args.refine_steps} moves={args.refine_moves}")

    n_fake = int(round(args.budget * n_users))
    hist_out, cand_out, click_out, inter_out, group_out = [], [], [], [], []
    accepted = dropped = total_tries = 0
    accepted_feats = []
    refine_gain = []

    for _ in range(n_fake):
        ok = False
        for _try in range(args.max_tries):
            total_tries += 1
            L = min(int(rng.choice(real[:, 0])), HIST_LEN)
            s = float(rng.choice(real_share_pool))
            k_t = min(L, int(round(s * L)))
            source = pool if args.strategy == "gradient" else target_rows
            t_items = rng.choice(source, size=k_t, replace=True) if k_t > 0 else np.array([], dtype=int)
            fill = rng.choice(nontarget_rows, size=L - k_t, p=p_fill_nt[nontarget_rows]) \
                if L - k_t > 0 else np.array([], dtype=int)
            hist = np.concatenate([t_items, fill]).astype(np.int64)
            rng.shuffle(hist)
            hist_pad = np.zeros(HIST_LEN, dtype=np.int64)
            hist_pad[HIST_LEN - len(hist):] = hist

            feats = profile_features(hist_pad, cat_label, t, num_categories)
            if np.all(feats >= lo) and np.all(feats <= hi):
                ok = True
                break
        if not ok:
            dropped += 1
            continue
        if args.strategy == "gradient" and args.attacker == "gbdt":
            hist_pad, p_before, p_after = refine_history(
                hist_pad, oracle, t, lo, hi, target_rows, nontarget_rows,
                p_fill_nt[nontarget_rows], rng, steps=args.refine_steps,
                n_moves=args.refine_moves, max_len=HIST_LEN)
            refine_gain.append(p_after - p_before)
            feats = profile_features(hist_pad, cat_label, t, num_categories)
        accepted += 1
        accepted_feats.append(feats)
        gid = max_group + accepted - 1

        source = pool if args.strategy == "gradient" else target_rows
        pos = rng_pos.choice(source, size=args.pos_per_fake, replace=True)
        neg = rng_pos.choice(nontarget_rows, size=NEG_PER_POS * args.pos_per_fake, p=p_fill_nt[nontarget_rows])
        for c in pos:
            hist_out.append(hist_pad); cand_out.append(int(c)); click_out.append(1.0)
            inter_out.append(int(cat_label[c])); group_out.append(gid)
        for c in neg:
            hist_out.append(hist_pad); cand_out.append(int(c)); click_out.append(0.0)
            inter_out.append(-100); group_out.append(gid)

    out = {
        "history_idx": np.array(hist_out, dtype=np.int64).reshape(-1, HIST_LEN),
        "candidate_idx": np.array(cand_out, dtype=np.int64),
        "click_label": np.array(click_out, dtype=np.float32),
        "interest_label": np.array(inter_out, dtype=np.int64),
        "group_id": np.array(group_out, dtype=np.int64),
    }
    name_parts = ["poison", args.strategy] + ([attacker_tag] if attacker_tag else [])
    fname = f"{'_'.join(name_parts)}_{args.target}_{args.budget:g}_p{args.stealth_pct:g}.npz"
    if args.out_file:
        path = args.out_file            # explicit path (used by run_attack_task.sh)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    else:
        os.makedirs(os.path.join(args.out_dir, "poison"), exist_ok=True)
        path = os.path.join(args.out_dir, "poison", fname)
    np.savez(path, **out)

    # ---- report ----
    af = np.array(accepted_feats) if accepted_feats else np.zeros((0, 4))
    print(f"strategy={args.strategy} attacker={attacker_tag or '-'} target={args.target}(idx {t}) "
          f"budget={args.budget:g} stealth_pct={args.stealth_pct:g}")
    print(f"  users={n_users} requested_fake={n_fake} accepted={accepted} dropped={dropped} "
          f"acceptance={accepted / max(total_tries, 1):.3f} of {total_tries} candidates")
    for i, name in enumerate(FEATURE_NAMES):
        fmean = af[:, i].mean() if len(af) else float("nan")
        print(f"  {name:13s} real p{args.stealth_pct:g}-p{100 - args.stealth_pct:g}="
              f"[{lo[i]:.3f}, {hi[i]:.3f}]  fake mean={fmean:.3f}")
    if refine_gain:
        print(f"  gbdt refinement: mean P(target) gain per fake={np.mean(refine_gain):.4f} "
              f"(fakes improved={int(np.sum(np.array(refine_gain) > 1e-6))}/{len(refine_gain)})")
    print(f"  poison rows={len(out['click_label'])} positives={int(out['click_label'].sum())}")
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
