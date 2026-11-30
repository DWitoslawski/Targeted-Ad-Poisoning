"""
attack_cnn.py - gradient guidance for the CNN attacker (used by attack.py).

The MF user vector is a plain mean of item embeddings, so its guidance score is
linear: adding article a moves the user vector along (e_a - h), and the gain in
the target logit is w_t . e_a. The CNN is not linear (conv + max-pool), so the
guidance here is gradient-times-input saliency on probe histories:

  For each base history (a real user's recent clicks, nonzero last position) and
  each candidate target article a:
    - build the probe history = base with its most recent slot replaced by a;
    - compute g_a = d log p(t | probe) / d e_probe_last   (gradient at that slot);
    - score_a += g_a . e_a   (gradient x input, averaged over base histories).
  High score = articles whose presence most increases the attacker's log-probability
  of the target category, in the way the CNN actually reads histories.

The forward pass is replicated from CNNSurrogate.encode_user, but starts from the
embedded input tensor so the gradient can be taken with respect to each slot.
"""
import numpy as np
import torch
import torch.nn.functional as F

from profilers.cnn import CNNSurrogate


def load_cnn(path, emb, num_categories):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CNNSurrogate(emb, num_categories, filters=ck["args"]["filters"], freeze_embeddings=True)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m


def interest_logits_from_embedded(model, x, mask):
    """x: (B, H, D) embedded history; mask: (B, H) bool (True = real click)."""
    h = model.news_proj(x)                                   # (B, H, D)
    conv_out = torch.relu(model.conv(h.transpose(1, 2)))     # (B, F, H)
    conv_out = conv_out.transpose(1, 2)                      # (B, H, F)
    conv_out = conv_out.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    user_vec, _ = conv_out.max(dim=1)
    user_vec = torch.nan_to_num(user_vec, neginf=0.0)
    return model.interest_head(user_vec)


def cnn_target_scores(model, target_rows, base_hists, t, chunk=4096):
    """
    target_rows: (T,) candidate article row indices (nonzero).
    base_hists:  (K, H) real padded histories with nonzero last position.
    t:           target category index.
    Returns (T,) guidance scores (higher = more target-increasing).
    """
    with torch.no_grad():
        E = model.news_embedding.weight.detach()             # (R, D), fine-tuned table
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
            with torch.no_grad():
                x = E[hist]                                  # (B, H, D)
            x = x.clone().requires_grad_(True)
            logits = interest_logits_from_embedded(model, x, mask)
            logp_t = F.log_softmax(logits, dim=1)[:, t].sum()  # probes are independent
            logp_t.backward()
            g_last = x.grad[:, -1, :]                        # (B, D)
            with torch.no_grad():
                scores[s:s + B] += (g_last * E[rows]).sum(dim=1).double().numpy()
    return scores / max(len(base_hists), 1)
