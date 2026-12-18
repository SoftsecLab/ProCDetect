"""
Divergence metrics module.
Implements distributional term Delta_D, numerical difference Delta_N, and JS divergence.
"""
import torch
import numpy as np
from typing import List


class DivergenceMetrics:
    """Prediction divergence metrics for heterogeneous models."""

    @staticmethod
    def distributional_difference(
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> float:
        """
        Compute distributional difference (consistent with Delta_D in the paper):
        Delta_d = -p1 · log(p2)

        Args:
            p1: Probability distribution of Model1 (shape: [vocab_size])
            p2: Probability distribution of Model2 (shape: [vocab_size])

        Returns:
            Distributional difference value
        """
        # Avoid log(0)
        p2_safe = torch.clamp(p2, min=1e-10)
        delta_d = -torch.sum(p1 * torch.log(p2_safe))
        return delta_d.item()

    @staticmethod
    def numerical_difference(
        logprob1: float,
        logprob2: float,
    ) -> float:
        """
        Compute numerical difference (consistent with Delta_N in the paper):
        Delta_n = |log p1 - log p2|

        Args:
            logprob1: Token log-probability from Model1
            logprob2: Token log-probability from Model2

        Returns:
            Numerical difference value
        """
        return abs(logprob1 - logprob2)

    @staticmethod
    def js_divergence(
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> float:
        """
        Jensen-Shannon divergence (optional metric):
        JS(p1||p2) = 0.5*KL(p1||m) + 0.5*KL(p2||m)
        where m = 0.5*(p1+p2)

        Args:
            p1: Probability distribution of Model1
            p2: Probability distribution of Model2

        Returns:
            JS divergence value
        """
        m = 0.5 * (p1 + p2)

        # Avoid log(0)
        p1_safe = torch.clamp(p1, min=1e-10)
        p2_safe = torch.clamp(p2, min=1e-10)
        m_safe = torch.clamp(m, min=1e-10)

        kl1 = torch.sum(p1_safe * torch.log(p1_safe / m_safe))
        kl2 = torch.sum(p2_safe * torch.log(p2_safe / m_safe))

        return 0.5 * (kl1 + kl2).item()

    @staticmethod
    def aggregate_token_divergences(
        token_divergences: List[float],
        method: str = "mean"
    ) -> float:
        """
        Aggregate token-level divergences to the text level.

        Args:
            token_divergences: List of token-level divergence values
            method: Aggregation method ("mean", "median", or "max")

        Returns:
            Aggregated text-level divergence value
        """
        if not token_divergences:
            return 0.0

        divs = np.array(token_divergences)

        if method == "mean":
            return float(np.mean(divs))
        elif method == "median":
            return float(np.median(divs))
        elif method == "max":
            return float(np.max(divs))
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
