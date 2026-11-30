"""
mf.py - matrix-factorization-style profiler with the same two heads as the
CNN surrogate: click (dot product) and interest (classifier).

Unlike classic MF, there is no per-user embedding. A user's vector is the
mean of the learned item embeddings over their click history (an
FISM/SVD++-style "implicit" user representation). This keeps the model
differentiable in the history, which the poisoning attack needs: injecting
a fake click changes the user vector directly.

Input per example:
  history_idx   (B, H)  item-embedding row indices, 0 = padding
  candidate_idx (B,)    item-embedding row index of the candidate

Output (same contract as CNNSurrogate):
  click_logit    (B,)
  interest_logit (B, num_categories)
"""
import torch
import torch.nn as nn


class MFSurrogate(nn.Module):
    def __init__(self, num_news_rows, num_categories, dim=64, init_std=0.1):
        super().__init__()
        self.item_emb = nn.Embedding(num_news_rows, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=init_std)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        self.interest_head = nn.Linear(dim, num_categories)

    def encode_user(self, history_idx):
        """history_idx: (B, H) -> user_vec: (B, D), mean over non-padding clicks"""
        mask = (history_idx != 0).float()                        # (B, H)
        emb = self.item_emb(history_idx)                         # (B, H, D)
        summed = (emb * mask.unsqueeze(-1)).sum(dim=1)           # (B, D)
        count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)     # (B, 1)
        return summed / count

    def forward(self, history_idx, candidate_idx):
        user_vec = self.encode_user(history_idx)                 # (B, D)
        cand_vec = self.item_emb(candidate_idx)                  # (B, D)
        click_logit = (user_vec * cand_vec).sum(dim=1)           # (B,)
        interest_logit = self.interest_head(user_vec)            # (B, C)
        return click_logit, interest_logit
