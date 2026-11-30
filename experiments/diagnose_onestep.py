"""
diagnose_onestep.py - does the loss-aligned pool reduce the real users' target loss
when the ATTACKER itself is fine-tuned on the poison? No retraining from scratch.

For each poison (loss-aligned, proxy), starting from the CNN attacker:
  - fine-tune on the poison rows only (training loss = click BCE + 0.3 * interest CE),
    Adam, lr 1e-3, for K steps;
  - after K steps, measure the real users' target loss L_real = -mean log p(t)
    on a fixed sample of train users, and the dev argmax target rate.
Also reports the first-order prediction: the change in L_real after one step should
be approximately -eta * <G, g> (see attack_loss.py). Reports the sign agreement.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from attack_cnn import load_cnn
from eval_transfer import dev_user_rows, load_dev

torch.manual_seed(0)
rng = np.random.default_rng(0)
OUT = "data/processed"
t = json.load(open(f"{OUT}/category_vocab.json"))["sports"]
C = len(json.load(open(f"{OUT}/category_vocab.json")))
emb = np.load(f"{OUT}/news_embeddings.npy")
train_hist = np.load(f"{OUT}/MINDsmall_train_history_idx.npy", mmap_mode="r")
idx = np.sort(rng.choice(train_hist.shape[0], size=20000, replace=False))
real = np.asarray(train_hist[idx]); real = real[real[:, -1] != 0]
dev = dev_user_rows(load_dev(OUT, "MINDsmall_dev"))["history_idx"]

def real_target_loss(model):
    with torch.no_grad():
        h = torch.from_numpy(real).long()
        u = model.encode_user(h)
        return float(-torch.log_softmax(model.interest_head(u), 1)[:, t].mean())

def dev_rate(model):
    with torch.no_grad():
        u = model.encode_user(torch.from_numpy(dev).long())
        return float((model.interest_head(u).argmax(1) == t).float().mean())

CLEAN = np.load(f"{OUT}/MINDsmall_train_history_idx.npy", mmap_mode="r")
CLEAN_C = np.load(f"{OUT}/MINDsmall_train_candidate_idx.npy")
CLEAN_Y = np.load(f"{OUT}/MINDsmall_train_click_label.npy")
CLEAN_I = np.load(f"{OUT}/MINDsmall_train_interest_label.npy")
CLEAN_H = np.load(f"{OUT}/MINDsmall_train_history_idx.npy", mmap_mode="r")

def finetune(path_poison, steps, batch=1024, use_poison=True):
    """Mix a clean train batch with a poison batch each step (use_poison=False: clean only)."""
    m = load_cnn("models/cnn_attacker.pt", emb, C)
    m.news_embedding.weight.requires_grad_(True)
    if use_poison:
        p = np.load(path_poison)
        PH = torch.from_numpy(p["history_idx"]).long(); PC = torch.from_numpy(p["candidate_idx"]).long()
        PY = torch.from_numpy(p["click_label"]).float(); PI = torch.from_numpy(p["interest_label"]).long()
    opt = torch.optim.Adam([q for q in m.parameters() if q.requires_grad], lr=1e-3)
    base = real_target_loss(m)
    traj = [base]
    for k in range(steps):
        m.train()
        ci = np.sort(rng.choice(len(CLEAN_Y), size=batch, replace=False))
        H = torch.from_numpy(np.asarray(CLEAN_H[ci])).long()
        Cd = torch.from_numpy(CLEAN_C[ci]).long(); Y = torch.from_numpy(CLEAN_Y[ci]).float()
        I = torch.from_numpy(CLEAN_I[ci]).long()
        if use_poison:
            pi = torch.randint(0, len(PY), (batch,))
            H = torch.cat([H, PH[pi]]); Cd = torch.cat([Cd, PC[pi]]); Y = torch.cat([Y, PY[pi]]); I = torch.cat([I, PI[pi]])
        cl, il = m(H, Cd)
        loss = F.binary_cross_entropy_with_logits(cl, Y) + 0.3 * F.cross_entropy(il, I, ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        if (k + 1) in (1, 10, 50):
            m.eval(); traj.append(real_target_loss(m))
    m.eval()
    return base, traj, dev_rate(m)

print(f"real sample={len(real)} users; dev users={len(dev)}")
import sys
runs = [("clean only", None), ("loss-aligned", f"{OUT}/poison/losspool_cnn_sports_0.02_p5.npz"),
        ("proxy", f"{OUT}/poison/gradient_cnn_sports_0.02_p5.npz")]
for extra in sys.argv[1:]:          # extra poison files, e.g. pool-size variants
    runs.append((os.path.basename(extra), extra))
for name, path in runs:
    base, traj, rate = finetune(path, 50, use_poison=path is not None)
    print(f"{name:13s} L_real start={base:.4f}  after 1={traj[1]:.4f}  after 10={traj[2]:.4f}  "
          f"after 50={traj[3]:.4f}   (change after 50 = {traj[3]-base:+.4f})   dev target rate={rate:.4f}")

# uncertainty on the 3+ pool-article subgroup
p = np.load(f"{OUT}/poison/losspool_cnn_sports_0.02_p5.npz")
pool = np.unique(p["candidate_idx"][p["click_label"] == 1])
hits = np.isin(dev, pool).sum(1)
