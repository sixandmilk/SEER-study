import math

import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from ..layers.linear_pattern_extractor import Linear_extractor as expert
from ..layers.distributional_router_encoder import encoder
from ..layers.RevIN import RevIN
from einops import rearrange


def xcpd_balance_loss(router_probs, eps=1e-8):
    """Equation (13): average the per-patch CV over all leading dimensions."""
    probs = router_probs.float().reshape(-1, router_probs.shape[-1])
    mean = probs.mean(dim=-1)
    std = probs.std(dim=-1, unbiased=False)
    return (std / (mean + eps)).mean()


class SparseDispatcher(object):
    """Helper for implementing a mixture of experts.
    The purpose of this class is to create input mini-batches for the
    experts and to combine the results of the experts to form a unified
    output tensor.
    There are two functions:
    dispatch - take an input Tensor and create input Tensors for each expert.
    combine - take output Tensors from each expert and form a combined output
      Tensor.  Outputs from different experts for the same batch element are
      summed together, weighted by the provided "gates".
    The class is initialized with a "gates" Tensor, which specifies which
    batch elements go to which experts, and the weights to use when combining
    the outputs.  Batch element b is sent to expert e iff gates[b, e] != 0.
    The inputs and outputs are all two-dimensional [batch, depth].
    Caller is responsible for collapsing additional dimensions prior to
    calling this class and reshaping the output to the original shape.
    See common_layers.reshape_like().
    Example use:
    gates: a float32 `Tensor` with shape `[batch_size, num_experts]`
    inputs: a float32 `Tensor` with shape `[batch_size, input_size]`
    experts: a list of length `num_experts` containing sub-networks.
    dispatcher = SparseDispatcher(num_experts, gates)
    expert_inputs = dispatcher.dispatch(inputs)
    expert_outputs = [experts[i](expert_inputs[i]) for i in range(num_experts)]
    outputs = dispatcher.combine(expert_outputs)
    The preceding code sets the output for a particular example b to:
    output[b] = Sum_i(gates[b, i] * experts[i](inputs[b]))
    This class takes advantage of sparsity in the gate matrix by including in the
    `Tensor`s for expert i only the batch elements assigned to that expert.
    """

    def __init__(self, num_experts, gates, selected=None):
        """Create a SparseDispatcher."""

        self._gates = gates
        self._num_experts = num_experts
        if selected is None:
            selected = gates > 0
        assignments = selected.transpose(0, 1).nonzero()
        self._expert_index = assignments[:, :1]
        self._batch_index = assignments[:, 1]
        self._part_sizes = selected.sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        """Create one input Tensor for each expert.
        The `Tensor` for an expert `i` contains the slices of `inp` corresponding
        to the batch elements assigned to expert i.
        Args:
          inp: a `Tensor` of shape "[batch_size, <extra_input_dims>]`
        Returns:
          a list of `num_experts` `Tensor`s with shapes
            `[expert_batch_size_i, <extra_input_dims>]`.
        """

        # assigns samples to experts whose gate is nonzero

        # expand according to batch index so we can just split by _part_sizes
        inp_exp = inp[self._batch_index].squeeze(1)
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(self, expert_out, multiply_by_gates=True):
        """Sum together the expert output, weighted by the gates.
        The slice corresponding to a particular batch element `b` is computed
        as the sum over all experts `i` of the expert output, weighted by the
        corresponding gate values.  If `multiply_by_gates` is set to False, the
        gate values are ignored.
        Args:
          expert_out: a list of `num_experts` `Tensor`s, each with shape
            `[expert_batch_size_i, <extra_output_dims>]`.
          multiply_by_gates: a boolean
        Returns:
          a `Tensor` with shape `[batch_size, <extra_output_dims>]`.
        """
        # apply exp to expert outputs, so we are not longer in log space
        stitched = torch.cat(expert_out, 0)
        if multiply_by_gates:
            # stitched = stitched.mul(self._nonzero_gates)
            stitched = torch.einsum("i...,ij->i...", stitched, self._nonzero_gates)

        shape = list(expert_out[-1].shape)
        shape[0] = self._gates.size(0)
        zeros = torch.zeros(*shape, requires_grad=True, device=stitched.device)
        # Sum the selected experts' contributions for each token.
        combined = zeros.index_add(0, self._batch_index, stitched.float())
        return combined

    def expert_to_gates(self):
        """Gate values corresponding to the examples in the per-expert `Tensor`s.
        Returns:
          a list of `num_experts` one-dimensional `Tensor`s with type `tf.float32`
              and shapes `[expert_batch_size_i]`
        """
        # split nonzero gates for each expert
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class Linear_extractor_cluster(nn.Module):
    """Call a Sparsely gated mixture of experts layer with 1-layer Feed-Forward networks as experts.
    Args:
    input_size: integer - size of the input
    output_size: integer - size of the input
    num_experts: an integer - number of experts
    hidden_size: an integer - hidden size of the experts
    noisy_gating: a boolean
    k: an integer - how many experts to use for each batch element
    """

    def __init__(self, config):
        super(Linear_extractor_cluster, self).__init__()
        self.noisy_gating = config.noisy_gating
        self.num_experts = config.num_experts
        self.input_size = config.seq_len
        self.k = config.k
        # instantiate experts
        self.experts = nn.ModuleList([expert(config) for _ in range(self.num_experts)])
        self.W_h = nn.Parameter(torch.eye(self.num_experts))
        self.gate = encoder(config)
        self.noise = encoder(config)

        self.n_vars = config.enc_in
        self.CI = config.CI
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        self.routing_mode = getattr(config, "routing_mode", "topk")
        self.top_p = getattr(config, "top_p", 0.9)
        if self.routing_mode not in ("topk", "topp"):
            raise ValueError("routing_mode must be topk or topp")
        if self.routing_mode == "topk" and not 1 <= self.k <= self.num_experts:
            raise ValueError("k must be between 1 and num_experts")
        if self.routing_mode == "topp" and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        self.moe_balance_type = getattr(config, "moe_balance_type", "original")
        self.xcpd_balance_weight = getattr(config, "xcpd_balance_weight", 1.0)
        self.xcpd_balance_eps = getattr(config, "xcpd_balance_eps", 1e-8)
        if self.moe_balance_type not in ("original", "xcpd"):
            raise ValueError("moe_balance_type must be original or xcpd")
        if not math.isfinite(self.xcpd_balance_weight) or self.xcpd_balance_weight < 0:
            raise ValueError("xcpd_balance_weight must be finite and nonnegative")
        if not math.isfinite(self.xcpd_balance_eps) or self.xcpd_balance_eps <= 0:
            raise ValueError("xcpd_balance_eps must be finite and positive")
        self.routing_stats = None

    def cv_squared(self, x):
        """The squared coefficient of variation of a sample.
        Useful as a loss to encourage a positive distribution to be more uniform.
        Epsilons added for numerical stability.
        Returns 0 for an empty Tensor.
        Args:
        x: a `Tensor`.
        Returns:
        a `Scalar`.
        """
        eps = 1e-10
        # if only num_experts = 1

        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def _gates_to_load(self, gates):
        """Compute the true load per expert, given the gates.
        The load is the number of examples for which the corresponding gate is >0.
        Args:
        gates: a `Tensor` of shape [batch_size, n]
        Returns:
        a float32 `Tensor` of shape [n]
        """
        return (gates > 0).sum(0)

    def _prob_in_top_k(
        self, clean_values, noisy_values, noise_stddev, noisy_top_values
    ):
        """Helper function to NoisyTopKGating.
        Computes the probability that value is in top k, given different random noise.
        This gives us a way of backpropagating from a loss that balances the number
        of times each expert is in the top k experts per example.
        In the case of no noise, pass in None for noise_stddev, and the result will
        not be differentiable.
        Args:
        clean_values: a `Tensor` of shape [batch, n].
        noisy_values: a `Tensor` of shape [batch, n].  Equal to clean values plus
          normally distributed noise with standard deviation noise_stddev.
        noise_stddev: a `Tensor` of shape [batch, n], or None
        noisy_top_values: a `Tensor` of shape [batch, m].
           "values" Output of tf.top_k(noisy_top_values, m).  m >= k+1
        Returns:
        a `Tensor` of shape [batch, n].
        """
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()

        threshold_positions_if_in = (
            torch.arange(batch, device=clean_values.device) * m + self.k
        )
        threshold_if_in = torch.unsqueeze(
            torch.gather(top_values_flat, 0, threshold_positions_if_in), 1
        )
        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.unsqueeze(
            torch.gather(top_values_flat, 0, threshold_positions_if_out), 1
        )
        # is each value currently in the top k.
        normal = Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)
        prob = torch.where(is_in, prob_if_in, prob_if_out)
        return prob

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        gates, load, _ = self._route(x, train, noise_epsilon)
        return gates, load

    def _route(self, x, train, noise_epsilon=1e-2):
        gates, load, selected, _ = self._route_with_probs(x, train, noise_epsilon)
        return gates, load, selected

    def _route_with_probs(self, x, train, noise_epsilon=1e-2):
        """Route patches using top-k or top-p, with optional training noise.
        See paper: https://arxiv.org/abs/1701.06538.
        Args:
          x: input Tensor with shape [batch_size, input_size]
          train: a boolean - we only add noise at training time.
          noise_epsilon: a float
        Returns:
          gates: a Tensor with shape [batch_size, num_experts]
          load: a Tensor with shape [num_experts]
          selected: a boolean assignment mask with the same shape as gates
          router_probs: full float32 probabilities before truncation
        """
        clean_logits = self.gate(x)

        if self.noisy_gating and train:
            raw_noise_stddev = self.noise(x)
            noise_stddev = self.softplus(raw_noise_stddev) + noise_epsilon
            noise = torch.randn_like(clean_logits)
            noisy_logits = clean_logits + (noise * noise_stddev)
            router_logits = noisy_logits
        else:
            router_logits = clean_logits

        # Keep selection in its original precision. Both paths use the same noise.
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        selection_probs = router_probs
        if router_logits.dtype != torch.float32:
            selection_probs = self.softmax(router_logits)
        if self.routing_mode == "topp":
            sorted_probs, indices = selection_probs.sort(dim=1, descending=True)
            cumulative = sorted_probs.cumsum(dim=1)
            keep = torch.ones_like(sorted_probs, dtype=torch.bool)
            if self.top_p < 1:
                keep[:, 1:] = cumulative[:, :-1] < self.top_p
            weights = sorted_probs.masked_fill(~keep, 0)
            weights = weights / weights.sum(dim=1, keepdim=True)
            gates = torch.zeros_like(selection_probs).scatter(1, indices, weights)
            selected = torch.zeros_like(keep).scatter(1, indices, keep)
            return gates, selected.sum(0), selected, router_probs

        # The extra entry supplies the noisy top-k load estimator's threshold.
        top_logits, top_indices = selection_probs.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits = top_logits[:, : self.k]
        top_k_indices = top_indices[:, : self.k]
        top_k_gates = top_k_logits / (
            top_k_logits.sum(1, keepdim=True) + 1e-6
        )  # normalization

        zeros = torch.zeros_like(selection_probs, requires_grad=True)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)

        if self.noisy_gating and self.k < self.num_experts and train:
            # E4 reports the legacy estimate but does not optimize it.
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.moe_balance_type == "original"):
                load = self._prob_in_top_k(
                    clean_logits, noisy_logits, noise_stddev, top_logits
                ).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load, gates > 0, router_probs

    def forward(self, x, loss_coef=1):
        """Args:
        x: tensor shape [batch_size, input_size]
        train: a boolean scalar.
        loss_coef: a scalar - multiplier on load-balancing losses

        Returns:
        y: a tensor with shape [batch_size, output_size].
        extra_training_loss: a scalar.  This should be added into the overall
        training loss of the model.  The backpropagation of this loss
        encourages all experts to be approximately equally used across a batch.
        """
        gates, load, selected, router_probs = self._route_with_probs(x, self.training)
        importance = gates.sum(0)
        importance_loss = self.cv_squared(importance)
        if self.moe_balance_type == "original":
            load_loss = self.cv_squared(load)
            penalty = load_loss
        else:
            balance_loss = xcpd_balance_loss(router_probs, self.xcpd_balance_eps)
            penalty = self.xcpd_balance_weight * balance_loss
        loss = (importance_loss + penalty) * loss_coef

        if self.routing_stats is not None:
            with torch.no_grad():
                self.routing_stats.record_selections(selected)
                if self.routing_stats.detailed:
                    if self.moe_balance_type == "original":
                        balance_loss = xcpd_balance_loss(router_probs, self.xcpd_balance_eps)
                    else:
                        load_loss = self.cv_squared(load)
                    self.routing_stats.record_metrics(
                        router_probs, importance_loss, load_loss, balance_loss, loss
                    )

        dispatcher = SparseDispatcher(self.num_experts, gates, selected)
        expert_inputs = dispatcher.dispatch(x)

        expert_outputs = [
            self.experts[i](expert_inputs[i]) for i in range(self.num_experts)
        ]
        y = dispatcher.combine(expert_outputs)

        return y, loss
