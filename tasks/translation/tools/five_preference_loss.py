"""Compute a paired translation fidelity penalty beside supervised token loss."""

import torch
from torch.nn import functional as F


def loss_with_preferences(network, input_ids, labels, attention_mask, positive_count, paired, weight):
    hidden = network.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    shifted = labels[:, 1:]
    supervised = shifted.ne(-100)
    logits = network.lm_head(hidden[:, :-1][supervised]).float()
    losses = F.cross_entropy(logits, shifted[supervised], reduction="none")

    sequence_ids = torch.arange(len(labels), device=labels.device)[:, None].expand_as(shifted)[supervised]
    positive_tokens = sequence_ids < positive_count
    supervised_loss = losses[positive_tokens].mean()
    totals = losses.new_zeros(len(labels)).scatter_add(0, sequence_ids, losses)
    counts = supervised.sum(dim=1)
    mean_loss = totals / counts

    preferred_ids = torch.tensor(paired, device=labels.device)
    preferred, alternatives = mean_loss[preferred_ids], mean_loss[positive_count:]
    penalty = F.relu(0.25 + preferred - alternatives).mean()
    return supervised_loss + weight * penalty
