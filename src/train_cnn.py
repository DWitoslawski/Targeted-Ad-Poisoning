"""
train_cnn.py - trains the CNN surrogate (src/profilers/cnn.py) and evaluates click AUC +
interest accuracy on the dev split.

Quick sanity check on a login node / CPU (small batch, 1 epoch):
    python src/train_cnn.py --out_dir data/processed --epochs 1 --batch_size 512 --device cpu

Real run (via slurm, see sbatch_cnn.sh):
    python src/train_cnn.py --out_dir data/processed --epochs 50 --batch_size 1024 --device cuda
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

from profilers.cnn import CNNSurrogate


SAMPLE_KEYS = ["history_idx", "candidate_idx", "click_label", "interest_label", "group_id"]


def load_samples(out_dir, split, poison=None):
    """Load the training arrays for a split, optionally appending poison rows
    (an .npz written by attack_mf.py with the same keys). Poison rows are
    appended after the clean rows; their group_ids are already offset past the
    clean impressions, so per-impression metrics stay well-defined."""
    arrays = {k: np.load(os.path.join(out_dir, f"{split}_{k}.npy")) for k in SAMPLE_KEYS}
    if poison:
        p = np.load(poison)
        for k in SAMPLE_KEYS:
            arrays[k] = np.concatenate([arrays[k], p[k].astype(arrays[k].dtype)])
    return arrays


class MindDataset(Dataset):
    def __init__(self, out_dir, split, poison=None):
        arr = load_samples(out_dir, split, poison)
        self.hist = arr["history_idx"]
        self.cand = arr["candidate_idx"]
        self.click = arr["click_label"]
        self.interest = arr["interest_label"]
        self.group = arr["group_id"]

    def __len__(self):
        return len(self.click)

    def __getitem__(self, i):
        return self.hist[i], self.cand[i], self.click[i], self.interest[i], self.group[i]


def group_auc(scores, labels, groups):
    """Mean per-impression AUC (the standard MIND ranking metric). An
    impression with only one label value (all clicks or no clicks) is
    skipped, since AUC is undefined for it."""
    order = np.argsort(groups, kind="stable")
    scores, labels, groups = scores[order], labels[order], groups[order]
    aucs = []
    start = 0
    for end in range(1, len(groups) + 1):
        if end == len(groups) or groups[end] != groups[start]:
            y, s = labels[start:end], scores[start:end]
            if 0 < y.sum() < len(y):
                aucs.append(roc_auc_score(y, s))
            start = end
    return float(np.mean(aucs)) if aucs else float("nan")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_scores, all_labels, all_groups = [], [], []
    correct, total_interest = 0, 0
    for hist, cand, click, interest, group in loader:
        hist, cand = hist.to(device), cand.to(device)
        click_logit, interest_logit = model(hist, cand)
        all_scores.append(torch.sigmoid(click_logit).cpu().numpy())
        all_labels.append(click.numpy())
        all_groups.append(group.numpy())

        mask = interest != -100
        if mask.any():
            pred = interest_logit[mask].argmax(dim=1).cpu()
            correct += (pred == interest[mask]).sum().item()
            total_interest += mask.sum().item()

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    groups = np.concatenate(all_groups)
    auc = group_auc(scores, labels, groups)
    interest_acc = correct / total_interest if total_interest else float("nan")
    return auc, interest_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--train_split", default="MINDsmall_train",
                     help="must match the --train_name used in build_samples.py "
                          "(use MINDlarge_train for the full dataset)")
    ap.add_argument("--dev_split", default="MINDsmall_dev",
                     help="must match the --dev_name used in build_samples.py "
                          "(use MINDlarge_dev for the full dataset)")
    ap.add_argument("--epochs", type=int, default=50,
                     help="upper bound; early stopping (--patience) normally ends training first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filters", type=int, default=128,
                     help="Conv1d output channels (attacker 128, victim 64 in the gray-box pair)")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--interest_weight", type=float, default=0.3,
                     help="weight of the interest-classification loss relative to click loss")
    ap.add_argument("--freeze_embeddings", action=argparse.BooleanOptionalAction, default=True,
                     help="Keep the Doc2Vec news embeddings fixed (default) or fine-tune them "
                          "jointly with the rest of the model (--no-freeze_embeddings).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint", default="models/cnn_attacker.pt")
    ap.add_argument("--poison", default=None,
                    help="optional .npz of poison rows (from attack_mf.py) appended to the "
                         "training set; the dev set is never poisoned")
    ap.add_argument("--num_workers", type=int, default=0,
                     help="DataLoader worker processes. Default 0: the dataset is already "
                          "in memory, so extra workers add multiprocessing overhead (and can "
                          "hit the cluster's open-file limit) without speeding anything up.")
    ap.add_argument("--save_last", action="store_true",
                     help="save the final-epoch model instead of the best-dev-AUC model "
                          "(fixed-epoch robustness check)")
    ap.add_argument("--patience", type=int, default=5,
                     help="stop early if dev_AUC hasn't improved for this many epochs")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    emb = np.load(os.path.join(args.out_dir, "news_embeddings.npy"))
    with open(os.path.join(args.out_dir, "category_vocab.json")) as f:
        num_categories = len(json.load(f))

    train_ds = MindDataset(args.out_dir, args.train_split, poison=args.poison)
    dev_ds = MindDataset(args.out_dir, args.dev_split)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    model = CNNSurrogate(emb, num_categories, filters=args.filters,
                         freeze_embeddings=args.freeze_embeddings).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss()
    ce = torch.nn.CrossEntropyLoss(ignore_index=-100)

    best_auc = -float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for hist, cand, click, interest, _ in train_loader:
            hist, cand = hist.to(args.device), cand.to(args.device)
            click, interest = click.to(args.device), interest.to(args.device)

            click_logit, interest_logit = model(hist, cand)
            loss = bce(click_logit, click) + args.interest_weight * ce(interest_logit, interest)

            opt.zero_grad()
            loss.backward()
            opt.step()
            # no per-step .item(): a sync every step leaves the GPU idle between launches
            total_loss += loss.detach() * len(click)

        auc, interest_acc = evaluate(model, dev_loader, args.device)
        improved = auc > best_auc
        print(f"epoch {epoch:02d}  train_loss={float(total_loss) / len(train_ds):.4f}  "
              f"dev_AUC={auc:.4f}  dev_interest_acc={interest_acc:.4f}"
              f"{'  (best)' if improved else ''}")

        if improved:
            best_auc = auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"No dev_AUC improvement for {args.patience} epochs; "
                      f"stopping early after epoch {epoch}.")
                break
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if args.save_last:
        best_state, best_epoch, best_auc = last_state, epoch, auc
    torch.save({"model_state": best_state, "args": vars(args),
                "best_epoch": best_epoch, "best_dev_auc": best_auc}, args.checkpoint)
    print(f"Saved BEST checkpoint (epoch {best_epoch}, dev_AUC={best_auc:.4f}) to {args.checkpoint}")


if __name__ == "__main__":
    main()
