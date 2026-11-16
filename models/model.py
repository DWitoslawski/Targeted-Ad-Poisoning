"""
model.py - CNN surrogate with two heads: click-through-rate (CTR) and
interest/category classification.

Design: each article is a single Doc2Vec vector (trained in prep_news.py).
A user's history is a sequence of those vectors; a Conv1d run across the
history positions (not across words -- the title is already collapsed by
Doc2Vec) produces a user representation, following the HARPO-style
surrogate described in the proposal.

Input per example:
  history_idx   (B, HIST_LEN)  news-embedding row indices, 0 = padding
  candidate_idx (B,)           news-embedding row index of the candidate

Output:
  click_logit    (B,)                 -- feed to BCEWithLogitsLoss
  interest_logit (B, num_categories)  -- feed to CrossEntropyLoss(ignore_index=-100)
"""
import torch
import torch.nn as nn


class CNNSurrogate(nn.Module):
    def __init__(self, pretrained_embeddings, num_categories,
                 filters=128, kernel_size=3, freeze_embeddings=True):
        super().__init__()
        emb_weight = torch.tensor(pretrained_embeddings, dtype=torch.float32)
        self.news_embedding = nn.Embedding.from_pretrained(
            emb_weight, freeze=freeze_embeddings, padding_idx=0)
        dim = emb_weight.shape[1]

        self.news_proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.conv = nn.Conv1d(in_channels=dim, out_channels=filters,
                               kernel_size=kernel_size, padding=kernel_size // 2)
        self.cand_proj = nn.Linear(dim, filters)
        self.interest_head = nn.Linear(filters, num_categories)

    def encode_user(self, history_idx):
        """history_idx: (B, H) -> user_vec: (B, filters)"""
        mask = (history_idx != 0)                               # (B, H)
        hist_emb = self.news_embedding(history_idx)              # (B, H, D)
        hist_emb = self.news_proj(hist_emb)                      # (B, H, D)
        conv_in = hist_emb.transpose(1, 2)                       # (B, D, H)
        conv_out = torch.relu(self.conv(conv_in))                # (B, F, H)
        conv_out = conv_out.transpose(1, 2)                      # (B, H, F)

        conv_out = conv_out.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        user_vec, _ = conv_out.max(dim=1)                         # (B, F)
        # users with an entirely empty history produce -inf everywhere; zero them instead
        user_vec = torch.nan_to_num(user_vec, neginf=0.0)
        return user_vec

    def forward(self, history_idx, candidate_idx):
        user_vec = self.encode_user(history_idx)                 # (B, F)
        cand_emb = self.news_embedding(candidate_idx)             # (B, D)
        cand_vec = self.cand_proj(torch.relu(self.news_proj(cand_emb)))  # (B, F)

        click_logit = (user_vec * cand_vec).sum(dim=1)            # (B,)
        interest_logit = self.interest_head(user_vec)             # (B, C)
        return click_logit, interest_logit
