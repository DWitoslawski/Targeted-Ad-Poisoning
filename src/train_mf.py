"""
train_mf.py - trains the MF profiler (src/profilers/mf.py) with the same loss,
per-impression AUC evaluation, best-checkpoint tracking and early stopping
as train_cnn.py (the CNN surrogate). Reuses MindDataset / evaluate from train_cnn.py.

Attacker / victim pair (gray-box: same family, different config and seed):
    python src/train_mf.py --dim 64  --seed 0 --checkpoint models/mf_attacker.pt
    python src/train_mf.py --dim 128 --seed 1 --lr 5e-4 --checkpoint models/mf_victim.pt
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from profilers.mf import MFSurrogate
from train_cnn import MindDataset, group_auc


def to_tensors(ds, device):
    """Dataset arrays as device tensors (int64 indices, float labels)."""
    return {
        "hist": torch.from_numpy(ds.hist).to(device),
        "cand": torch.from_numpy(ds.cand).to(device),
        "click": torch.from_numpy(ds.click).to(device),
        "interest": torch.from_numpy(ds.interest).to(device),
        "group": ds.group,
    }


@torch.no_grad()
def fast_evaluate(model, D, device, batch_size):
    """Same metrics as train_cnn.evaluate (per-impression AUC, interest accuracy),
    but batched by index on device-resident tensors."""
    model.eval()
    scores, correct, total = [], 0, 0
    n = len(D["click"])
    for s in range(0, n, batch_size):
        hist = D["hist"][s:s + batch_size]
        cand = D["cand"][s:s + batch_size]
        click_logit, interest_logit = model(hist, cand)
        scores.append(torch.sigmoid(click_logit).cpu().numpy())
        interest = D["interest"][s:s + batch_size]
        mask = interest != -100
        if mask.any():
            pred = interest_logit[mask].argmax(dim=1)
            correct += (pred == interest[mask]).sum().item()
            total += mask.sum().item()
    scores = np.concatenate(scores)
    labels = D["click"].cpu().numpy()
    auc = group_auc(scores, labels, D["group"])
    return auc, (correct / total if total else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--train_split", default="MINDsmall_train")
    ap.add_argument("--dev_split", default="MINDsmall_dev")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--interest_weight", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint", default="models/mf_surrogate.pt")
    ap.add_argument("--poison", default=None,
                    help="optional .npz of poison rows appended to the training set")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        num_categories = len(json.load(f))

    # Arrays are moved to the device once and batched by index. The per-sample
    # DataLoader was the bottleneck (about 2.6x slower per step on CPU, more on GPU).
    train_ds = MindDataset(args.out_dir, args.train_split, poison=args.poison)
    dev_ds = MindDataset(args.out_dir, args.dev_split)
    T = to_tensors(train_ds, args.device)
    D = to_tensors(dev_ds, args.device)
    n_train = len(T["click"])

    # emb rows = number of news articles + 1 (padding row); only the count is used,
    # the MF item embeddings are learned from scratch, not initialized from Doc2Vec.
    model = MFSurrogate(emb.shape[0], num_categories, dim=args.dim).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce = torch.nn.BCEWithLogitsLoss()
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)

    best_auc, best_epoch, best_state, stale = -float("inf"), 0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        perm = torch.randperm(n_train, device=args.device)
        for s in range(0, n_train, args.batch_size):
            idx = perm[s:s + args.batch_size]
            hist, cand = T["hist"][idx], T["cand"][idx]
            click, interest = T["click"][idx], T["interest"][idx]
            click_logit, interest_logit = model(hist, cand)
            loss = bce(click_logit, click) + args.interest_weight * ce(interest_logit, interest)
            opt.zero_grad()
            loss.backward()
            opt.step()
            # no per-step .item(): a sync every step leaves the GPU idle between launches
            total_loss += loss.detach() * len(idx)

        auc, interest_acc = fast_evaluate(model, D, args.device, args.batch_size)
        improved = auc > best_auc
        print(f"epoch {epoch:02d}  train_loss={float(total_loss) / len(train_ds):.4f}  "
              f"dev_AUC={auc:.4f}  dev_interest_acc={interest_acc:.4f}"
              f"{'  (best)' if improved else ''}", flush=True)
        if improved:
            best_auc, best_epoch, stale = auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"No dev_AUC improvement for {args.patience} epochs; "
                      f"stopping early after epoch {epoch}.")
                break

    torch.save({"model_state": best_state, "args": vars(args), "num_news_rows": emb.shape[0],
                "num_categories": num_categories, "best_epoch": best_epoch,
                "best_dev_auc": best_auc}, args.checkpoint)
    print(f"Saved BEST checkpoint (epoch {best_epoch}, dev_AUC={best_auc:.4f}) to {args.checkpoint}")


if __name__ == "__main__":
    main()
