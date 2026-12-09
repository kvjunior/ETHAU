"""Bayesian linear layer (Bayes by Backprop).

Blundell et al., "Weight Uncertainty in Neural Networks", ICML 2015. Every weight
has a Gaussian variational posterior ``N(mu, sigma^2)`` with
``sigma = softplus(rho)``; the prior is the scale mixture
``pi N(0, sigma1^2) + (1 - pi) N(0, sigma2^2)``.

Whether weights are sampled is decided by the caller through the ``sample``
argument of :meth:`BayesianLinear.forward`, not by the training flag of the
module. Sampling therefore works in evaluation mode, which is what Monte Carlo
inference needs.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional

__all__ = ["BayesianLinear"]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _log_normal(value: Tensor, mean: Tensor | float, sigma: Tensor | float) -> Tensor:
    """Element-wise log density of ``N(mean, sigma^2)``."""
    sigma_tensor = torch.as_tensor(sigma, dtype=value.dtype, device=value.device)
    return -_LOG_SQRT_2PI - torch.log(sigma_tensor) - 0.5 * ((value - mean) / sigma_tensor) ** 2


class BayesianLinear(nn.Module):
    """Linear layer with a factorised Gaussian posterior over weights and bias.

    Args:
        in_features: Input size.
        out_features: Output size.
        prior_pi: Weight of the first component of the scale-mixture prior.
        prior_sigma1: Standard deviation of the first prior component.
        prior_sigma2: Standard deviation of the second prior component.
        rho_init: Initial value of ``rho``; the default gives an initial posterior
            standard deviation of ``softplus(-5) = 0.0067``.

    Attributes:
        kl: Single-sample estimate of ``KL(q || p)`` from the most recent sampled
            forward pass, summed over all weights; zero after a pass that used
            the posterior mean.
    """

    kl: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_pi: float = 0.5,
        prior_sigma1: float = 1.0,
        prior_sigma2: float = 0.1,
        rho_init: float = -5.0,
    ) -> None:
        super().__init__()
        if not 0.0 < prior_pi <= 1.0 or prior_sigma1 <= 0.0 or prior_sigma2 <= 0.0:
            raise ValueError("invalid scale-mixture prior")
        self.in_features = in_features
        self.out_features = out_features
        self.prior_pi = prior_pi
        self.prior_sigma1 = prior_sigma1
        self.prior_sigma2 = prior_sigma2
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), rho_init))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), rho_init))
        nn.init.normal_(self.weight_mu, mean=0.0, std=1.0 / math.sqrt(in_features))
        self.register_buffer("kl", torch.zeros(()), persistent=False)

    def _log_prior(self, value: Tensor) -> Tensor:
        first = math.log(self.prior_pi) + _log_normal(value, 0.0, self.prior_sigma1)
        if self.prior_pi == 1.0:
            return first.sum()
        second = math.log1p(-self.prior_pi) + _log_normal(value, 0.0, self.prior_sigma2)
        return torch.logaddexp(first, second).sum()

    def forward(self, inputs: Tensor, sample: bool) -> Tensor:
        """Apply the layer.

        Args:
            inputs: Tensor of shape ``[..., in_features]``.
            sample: If true, draw one set of weights from the posterior (shared
                by all rows of ``inputs``) and store the KL estimate in
                :attr:`kl`; if false, use the posterior mean.
        """
        if not sample:
            self.kl = torch.zeros((), device=inputs.device, dtype=inputs.dtype)
            return functional.linear(inputs, self.weight_mu, self.bias_mu)
        weight_sigma = functional.softplus(self.weight_rho)
        bias_sigma = functional.softplus(self.bias_rho)
        weight = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        bias = self.bias_mu + bias_sigma * torch.randn_like(self.bias_mu)
        log_posterior = (
            _log_normal(weight, self.weight_mu, weight_sigma).sum()
            + _log_normal(bias, self.bias_mu, bias_sigma).sum()
        )
        self.kl = log_posterior - self._log_prior(weight) - self._log_prior(bias)
        return functional.linear(inputs, weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"
