"""Phase-local, patch-weighted routing statistics for SEER."""
import math

import torch


class RoutingStats:
    """DataParallel replicas share this object but only update their own device."""

    def __init__(self, num_experts, detailed):
        self.num_experts = num_experts
        self.detailed = detailed
        self.histograms = {}
        self.selections = {}
        self.probabilities = {}
        self.losses = {}
        self.entropies = {}

    def record_selections(self, selected):
        device = selected.device
        if device not in self.histograms:
            self.histograms[device] = torch.zeros(
                self.num_experts + 1, device=device, dtype=torch.long
            )
            if self.detailed:
                self.selections[device] = torch.zeros(
                    self.num_experts, device=device, dtype=torch.long
                )
        counts = selected.sum(dim=1)
        self.histograms[device].scatter_add_(0, counts, torch.ones_like(counts))
        if self.detailed:
            self.selections[device].add_(selected.sum(dim=0))

    def record_metrics(self, probs, importance, load, balance, aux):
        device = probs.device
        if device not in self.losses:
            self.probabilities[device] = torch.zeros(
                self.num_experts, device=device, dtype=torch.float64
            )
            self.losses[device] = torch.zeros(4, device=device, dtype=torch.float64)
            self.entropies[device] = torch.zeros((), device=device, dtype=torch.float64)

        # Reduce on device. Only fixed-size totals survive the current batch.
        self.probabilities[device].add_(probs.sum(dim=0))
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
        self.entropies[device].add_(entropy.sum())
        losses = torch.stack([value.reshape(()) for value in (importance, load, balance, aux)])
        self.losses[device].add_(losses.double(), alpha=probs.shape[0])

    def summary(self):
        histogram = torch.zeros(self.num_experts + 1, dtype=torch.long)
        for counts in self.histograms.values():
            histogram += counts.cpu()
        tokens = int(histogram.sum())
        row = {"tokens": tokens}
        if not tokens:
            return row

        active = histogram.nonzero().flatten()
        assignments = int((histogram * torch.arange(self.num_experts + 1)).sum())
        row.update(
            mean_active_experts=assignments / tokens,
            min_active_experts=int(active[0]),
            max_active_experts=int(active[-1]),
        )
        for count in range(1, self.num_experts + 1):
            row[f"active_{count}_ratio"] = int(histogram[count]) / tokens
        if not self.detailed:
            return row

        losses = sum(value.cpu() for value in self.losses.values()) / tokens
        loss_names = ("importance_loss", "load_loss", "xcpd_balance_loss", "aux_loss")
        row.update(zip(loss_names, losses.tolist()))
        entropy = sum(value.item() for value in self.entropies.values()) / tokens
        row["entropy"] = entropy
        row["normalized_entropy"] = (
            entropy / math.log(self.num_experts) if self.num_experts > 1 else 0.0
        )
        hits = sum(value.cpu() for value in self.selections.values())
        probabilities = sum(value.cpu() for value in self.probabilities.values()) / tokens
        for i in range(self.num_experts):
            count = int(hits[i])
            row[f"expert_{i}_count"] = count
            row[f"expert_{i}_frequency"] = count / tokens
            row[f"expert_{i}_activation_share"] = count / assignments if assignments else 0.0
            row[f"expert_{i}_mean_probability"] = float(probabilities[i])
        return row
