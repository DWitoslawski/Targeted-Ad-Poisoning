"""
attack_loss.py - loss-aligned pool scores for the MF attacker (proof of concept).

Proxy used by the main sweep (attack.py, MF): score(a) = E[a] · w_t, which ignores
how real users use article a. This module scores each article by its effect on the
REAL users' target loss, to first order:

  L_real(θ) = -mean over real users of log p(t | user)          (we want this lower)
  A fake user who clicks article a (labelled t) takes a training step that moves
  E[a] by  -η/L * d,  where  d = W_tᵀ (p - e_t)  for the fake's current prediction p.
  To first order, the real-user loss changes by  -η/L * <dL_real/dE[a], d>.
  So articles with a LARGE POSITIVE <dL_real/dE[a], d> are the ones whose poisoning
  lowers the real users' target loss the most.

Articles that no real user has in their history have zero real-user gradient, so
they score zero and cannot enter the pool. That is the intended difference from the
proxy. Head terms (∂ℓ/∂W) are ignored; that is part of the first-order approximation.

Real-user histories come from the TRAIN split (the attacker has the same data;
dev is never used to craft poison).
"""
import numpy as np
import torch


def loss_aligned_scores(model, hist, t, chunk=8192):
    """
    model: MFSurrogate (eval mode is fine; no dropout).
    hist:  (N, H) int64 real-user histories (train split).
    t:     target category index.
    Returns (R,) float array; higher = poisoning this article lowers the real target loss more.
    """
    model.eval()
    E = model.item_emb.weight
    W = model.interest_head.weight.detach()          # (C, D)
    n = len(hist)

    # mean predicted distribution over real users -> p̄
    probs_sum = torch.zeros(W.shape[0])
    with torch.no_grad():
        for s in range(0, n, chunk):
            h = torch.from_numpy(np.asarray(hist[s:s + chunk])).long()
            u = model.encode_user(h)
            probs_sum += torch.softmax(model.interest_head(u), dim=1).sum(dim=0)
    pbar = probs_sum / n
    e_t = torch.zeros_like(pbar)
    e_t[t] = 1.0
    d = W.T @ (pbar - e_t)                           # (D,)

    # gradient of the real users' target loss wrt the item embedding table
    grad_acc = torch.zeros_like(E, dtype=torch.float32)
    for s in range(0, n, chunk):
        h = torch.from_numpy(np.asarray(hist[s:s + chunk])).long()
        u = model.encode_user(h)
        logp_t = torch.log_softmax(model.interest_head(u), dim=1)[:, t]
        loss = -logp_t.sum() / n
        grad_acc += torch.autograd.grad(loss, E)[0].detach()

    scores = (grad_acc @ d).numpy().astype(np.float64)
    return scores


def cnn_loss_aligned_G(model, hist, t, chunk=4096):
    """G = dL_real/dE for the CNN embedding table, with L_real = -mean log p(t) over
    real users. Returned as a (R, D) tensor. Step 1 of the CNN loss-aligned score.
    The CNN was loaded with frozen embeddings, so the table is re-enabled for autograd."""
    model.eval()
    E = model.news_embedding.weight
    E.requires_grad_(True)
    n = len(hist)
    G = torch.zeros_like(E, dtype=torch.float32)
    for s in range(0, n, chunk):
        h = torch.from_numpy(np.asarray(hist[s:s + chunk])).long()
        u = model.encode_user(h)
        logp_t = torch.log_softmax(model.interest_head(u), dim=1)[:, t]
        loss = -logp_t.sum() / n
        G += torch.autograd.grad(loss, E)[0].detach()
    return G


def cnn_loss_aligned_probe(model, G, target_rows, base_hists, t, chunk=4096):
    """Step 2: score(a) = <G[a], dℓ_fake/de_a> at a probe slot, averaged over base histories.
    G comes from cnn_loss_aligned_G. Returns (len(target_rows),) scores."""
    from attack_cnn import interest_logits_from_embedded
    E = model.news_embedding.weight.detach()
    target_rows = np.asarray(target_rows, dtype=np.int64)
    scores = np.zeros(len(target_rows), dtype=np.float64)
    base_hists = np.asarray(base_hists, dtype=np.int64)
    for b in base_hists:
        base = torch.from_numpy(b)
        for s in range(0, len(target_rows), chunk):
            rows = torch.from_numpy(target_rows[s:s + chunk])
            B = len(rows)
            hist = base.unsqueeze(0).repeat(B, 1)
            hist[:, -1] = rows
            mask = hist != 0
            x = E[hist].clone().requires_grad_(True)
            logits = interest_logits_from_embedded(model, x, mask)
            ce = -torch.log_softmax(logits, dim=1)[:, t].sum()     # ℓ_fake = CE(target)
            g_last = torch.autograd.grad(ce, x)[0][:, -1, :]        # dℓ/de_a at the probe slot
            with torch.no_grad():
                scores[s:s + B] += (g_last * G[rows]).sum(dim=1).double().numpy()
    return scores / max(len(base_hists), 1)
