"""BIO-constrained linear-chain CRF shared by both neural taggers."""

import numpy as np
import torch
from torch import nn

from .entities import BIO_LABELS


class LinearChainCRF(nn.Module):
    def __init__(self):
        super().__init__()
        size = len(BIO_LABELS)
        self.start = nn.Parameter(torch.zeros(size))
        self.end = nn.Parameter(torch.zeros(size))
        self.transitions = nn.Parameter(torch.zeros(size, size))
        self.register_buffer("valid_start", torch.tensor([
            not tag.startswith("I-") for tag in BIO_LABELS
        ]), persistent=False)
        self.register_buffer("valid_transition", torch.tensor([
            [not tag.startswith("I-") or previous[2:] == tag[2:] for tag in BIO_LABELS]
            for previous in BIO_LABELS
        ]), persistent=False)

    def transition_scores(self):
        return self.start.masked_fill(~self.valid_start, -torch.inf), self.transitions.masked_fill(
            ~self.valid_transition, -torch.inf
        )

    def forward(self, emissions: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Sum sequence negative log-likelihoods. Mask is a nonempty prefix per row."""
        emissions = emissions.float()
        start, transitions = self.transition_scores()
        labels = labels.masked_fill(~mask, 0)
        local = emissions.gather(2, labels.unsqueeze(-1)).squeeze(-1)
        edges = transitions[labels[:, :-1], labels[:, 1:]]
        last = labels.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
        gold = (start[labels[:, 0]] + self.end[last] + local.masked_fill(~mask, 0).sum(1)
                + edges.masked_fill(~mask[:, 1:], 0).sum(1))

        alpha = start + emissions[:, 0]
        for position in range(1, emissions.shape[1]):
            candidates = alpha.unsqueeze(2) + transitions
            next_alpha = torch.logsumexp(candidates, dim=1) + emissions[:, position]
            alpha = torch.where(mask[:, position, None], next_alpha, alpha)
        normalizer = torch.logsumexp(alpha + self.end, dim=1)
        return (normalizer - gold).sum()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, lengths: list[int]) -> list[list[int]]:
        """Find the highest scoring legal BIO sequence for each sentence."""
        start, transitions = self.transition_scores()
        transition = transitions.cpu().numpy()
        emissions = emissions.detach().float().cpu().numpy()
        lengths_array = np.asarray(lengths)
        scores = start.cpu().numpy() + emissions[:, 0]
        predecessors = []
        for position in range(1, emissions.shape[1]):
            candidates = scores[:, :, None] + transition
            choice = candidates.argmax(axis=1)
            best = np.take_along_axis(candidates, choice[:, None, :], axis=1).squeeze(1)
            scores = np.where((position < lengths_array)[:, None], best + emissions[:, position], scores)
            predecessors.append(choice)
        last = (scores + self.end.detach().cpu().numpy()).argmax(axis=1)
        paths = []
        for row, length in enumerate(lengths):
            tag = int(last[row])
            path = [tag]
            for position in range(length - 2, -1, -1):
                tag = int(predecessors[position][row, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths
