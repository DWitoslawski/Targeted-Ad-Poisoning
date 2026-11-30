"""
bilevel_cnn.py - scoped unrolled bilevel poisoning for the CNN attacker (proof of concept).

Setup (sports, 2%, p5; same fakes and stealth profile as the proxy poison):
  - Keep the proxy poison's fake histories, positives and negatives.
  - Re-choose only the TARGET slots of each fake history, from a pool of 200 target
    articles (top by the CNN loss-aligned score). Category mix is unchanged, so the
    stealth features (target share, entropy, length) are unchanged.
  - Outer variables: Theta[f, slot, c] (logits over the pool) for each target slot.
    The fake's soft history embedding is softmax(Theta) @ E_pool at those slots.
  - Inner loop: K differentiable SGD steps on the attacker's parameters, each on a
    clean batch plus all fakes (soft histories).
  - Outer loss: real users' target loss -mean log p(t) after the K steps.
  - Gradient goes back to Theta through the unrolled steps (create_graph=True).
  - Discretize with argmax per target slot, and write a poison .npz in the usual format.

Usage:
  python src/bilevel_cnn.py --steps 30 --K 5 --out data/processed/poison/bilevel_cnn_sports_0.02_p5.npz
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from attack_cnn import load_cnn
from attack_loss import cnn_loss_aligned_G, cnn_loss_aligned_probe

OUT = "data/processed"
TEMPLATE = f"{OUT}/poison/gradient_cnn_sports_0.02_p5.npz"


def user_vec_from_embedded(model, x, mask):
    """CNN user vector from an already-embedded history (B, H, D) and a (B, H) mask."""
    h = model.news_proj(x)
    conv = torch.relu(model.conv(h.transpose(1, 2))).transpose(1, 2)
    conv = conv.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    u, _ = conv.max(dim=1)
    return torch.nan_to_num(u, neginf=0.0)


class Objective(nn.Module):
    """Wraps the CNN. mode='inner' gives the training loss; mode='outer' the real target loss."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mode, *args):
        m = self.model
        if mode == "inner":
            cl_h, cl_c, cl_y, cl_i, fk_x, fk_mask, fk_c, fk_y, fk_i = args
            u_clean = m.encode_user(cl_h)
            c_clean = m.cand_proj(torch.relu(m.news_proj(m.news_embedding(cl_c))))
            click_clean = (u_clean * c_clean).sum(1)
            int_clean = m.interest_head(u_clean)
            u_fake = user_vec_from_embedded(m, fk_x, fk_mask)
            c_fake = m.cand_proj(torch.relu(m.news_proj(m.news_embedding(fk_c))))
            click_fake = (u_fake * c_fake).sum(1)
            int_fake = m.interest_head(u_fake)
            click = torch.cat([click_clean, click_fake])
            inter = torch.cat([int_clean, int_fake])
            y = torch.cat([cl_y, fk_y])
            i = torch.cat([cl_i, fk_i])
            return F.binary_cross_entropy_with_logits(click, y) + \
                0.3 * F.cross_entropy(inter, i, ignore_index=-100)
        if mode == "outer":
            real_h, t = args
            u = m.encode_user(real_h)
            return -F.log_softmax(m.interest_head(u), dim=1)[:, t].mean()
        raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--lr_inner", type=float, default=0.05)
    ap.add_argument("--lr_outer", type=float, default=0.5)
    ap.add_argument("--n_pool", type=int, default=200)
    ap.add_argument("--n_real", type=int, default=4096)
    ap.add_argument("--clean_batch", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=f"{OUT}/poison/bilevel_cnn_sports_0.02_p5.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device

    cat2idx = json.load(open(f"{OUT}/category_vocab.json"))
    t = cat2idx["sports"]
    C = len(cat2idx)
    emb = np.load(f"{OUT}/news_embeddings.npy")
    cat = np.load(f"{OUT}/news_category.npy")

    # ---- attacker model (all parameters trainable, as the victim also trains them) ----
    model = load_cnn("models/cnn_attacker.pt", emb, C)
    for p_ in model.parameters():
        p_.requires_grad_(True)

    # ---- candidate pool: top target articles by the CNN loss-aligned score ----
    tr_hist = np.load(f"{OUT}/MINDsmall_train_history_idx.npy", mmap_mode="r")
    samp_idx = np.sort(rng.choice(tr_hist.shape[0], size=100_000, replace=False))
    samp = np.asarray(tr_hist[samp_idx])
    samp = samp[samp[:, -1] != 0]
    cand_all = np.flatnonzero((cat == t) & (np.arange(len(cat)) != 0))
    base_h = samp[rng.choice(len(samp), 8, replace=False)]
    G = cnn_loss_aligned_G(model, samp, t)
    sc = cnn_loss_aligned_probe(model, G, cand_all, base_h, t)
    pool = cand_all[np.argsort(-sc)[: args.n_pool]]
    print(f"candidate pool: {len(pool)} target articles", flush=True)
    # move to the device only after the CPU-side pool scoring
    model.to(dev).train()
    obj = Objective(model).to(dev)

    # ---- fakes and their fixed rows, from the proxy template ----
    P = np.load(TEMPLATE)
    groups, first = np.unique(P["group_id"], return_index=True)
    fake_hist = P["history_idx"][first].copy()              # (F, 50)
    F_n = len(fake_hist)
    tgt_slot = (fake_hist != 0) & (cat[fake_hist] == t)     # (F, 50)
    print(f"fakes: {F_n}; mean target slots per fake: {tgt_slot.sum(1).mean():.2f}", flush=True)
    group_rows = [np.where(P["group_id"] == g)[0] for g in groups]
    n_per = len(group_rows[0])
    assert all(len(r) == n_per for r in group_rows), "fake groups must have equal size"
    cand_fix = torch.from_numpy(np.stack([P["candidate_idx"][r] for r in group_rows])).long().to(dev)
    y_fix = torch.from_numpy(np.stack([P["click_label"][r] for r in group_rows])).float().to(dev)
    i_fix = torch.from_numpy(np.stack([P["interest_label"][r] for r in group_rows])).long().to(dev)
    fk_c = cand_fix.reshape(-1)
    fk_y = y_fix.reshape(-1)
    fk_i = i_fix.reshape(-1)
    fk_grp = torch.arange(F_n, device=dev).repeat_interleave(n_per)

    base_hist = torch.from_numpy(fake_hist).long().to(dev)
    tmask = torch.from_numpy(tgt_slot).to(dev)
    pool_t = torch.from_numpy(pool).long().to(dev)

    # clean training data and a real-user sample for the outer loss
    ctr_h = np.load(f"{OUT}/MINDsmall_train_history_idx.npy", mmap_mode="r")
    ctr_c = np.load(f"{OUT}/MINDsmall_train_candidate_idx.npy")
    ctr_y = np.load(f"{OUT}/MINDsmall_train_click_label.npy")
    ctr_i = np.load(f"{OUT}/MINDsmall_train_interest_label.npy")
    real_idx = np.sort(rng.choice(len(ctr_y), size=args.n_real, replace=False))
    real_h = torch.from_numpy(np.asarray(ctr_h[real_idx])).long().to(dev)

    # ---- outer variables ----
    Theta = torch.zeros(F_n, 50, len(pool), device=dev, requires_grad=True)
    opt = torch.optim.Adam([Theta], lr=args.lr_outer)

    def soft_history(table):
        """Fake histories as embeddings: soft pool mixture at target slots, table rows elsewhere."""
        Pm = torch.softmax(Theta, dim=-1)
        soft = Pm @ table[pool_t]                            # (F, 50, D)
        base = table[base_hist]                              # (F, 50, D)
        return torch.where(tmask.unsqueeze(-1), soft, base)

    def unrolled_params(k_steps):
        params = dict(obj.named_parameters())
        for _ in range(k_steps):
            table = params["model.news_embedding.weight"]
            ci = np.sort(rng.choice(len(ctr_y), args.clean_batch, replace=False))
            ch = torch.from_numpy(np.asarray(ctr_h[ci])).long().to(dev)
            cc = torch.from_numpy(ctr_c[ci]).long().to(dev)
            cy = torch.from_numpy(ctr_y[ci]).float().to(dev)
            cint = torch.from_numpy(ctr_i[ci]).long().to(dev)
            x_f = soft_history(table)[fk_grp]
            m_f = base_hist[fk_grp] != 0
            loss = functional_call(obj, params, ("inner", ch, cc, cy, cint, x_f, m_f, fk_c, fk_y, fk_i))
            grads = torch.autograd.grad(loss, list(params.values()), create_graph=True)
            params = {n: p - args.lr_inner * g for (n, p), g in zip(params.items(), grads)}
        return params

    for step in range(args.steps):
        opt.zero_grad()
        params = unrolled_params(args.K)
        outer = functional_call(obj, params, ("outer", real_h, t))
        outer.backward()
        opt.step()
        if step % 5 == 0 or step == args.steps - 1:
            print(f"step {step:3d}  real target loss after K={args.K} unrolled steps: {outer.item():.4f}",
                  flush=True)

    # ---- discretize and write the poison file ----
    with torch.no_grad():
        choice = Theta.argmax(dim=-1).cpu().numpy()
    new_hist = fake_hist.copy()
    new_hist[tgt_slot] = pool[choice[tgt_slot]]
    out = {k: P[k].copy() for k in P.files}
    for gi, rows in enumerate(group_rows):
        out["history_idx"][rows] = new_hist[gi]
    changed = int((new_hist != fake_hist).sum())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **out)
    print(f"changed target slots: {changed}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
