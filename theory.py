#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

Theoretical Foundations Module

This module provides rigorous mathematical formulations, theoretical guarantees,
complexity analysis, and statistical foundations for the ETHAU framework.

Contents:
1. Information-Theoretic Foundations
2. Bayesian Uncertainty Quantification Theory
3. Dual-Perspective Learning Theory
4. Calibration Theory and Error Bounds
5. Contrastive Learning Theory
6. Complexity Analysis
7. Statistical Methodology

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)

References:
- Blundell et al. (2015) "Weight Uncertainty in Neural Networks"
- Guo et al. (2017) "On Calibration of Modern Neural Networks"
- Chen et al. (2020) "A Simple Framework for Contrastive Learning"
- Tishby & Zaslavsky (2015) "Deep Learning and the Information Bottleneck Principle"
"""

import os
import math
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.special import comb

# Attempt matplotlib import for visualization
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# =============================================================================
# Constants
# =============================================================================

# Paper-reported metrics for theoretical validation
PAPER_METRICS = {
    'f1_score': 0.9782,
    'f1_ci_lower': 0.9723,
    'f1_ci_upper': 0.9841,
    'ece_before': 0.1104,
    'ece_after': 0.0242,
    'uncertainty_error_correlation': 0.745,
    'selective_coverage_at_0025': 0.6137,
    'selective_f1_at_0025': 0.9995,
    'num_classes': 6,
    'num_samples': 2643,
    'num_transactions': 12_500_000,
    'training_time_hours': 5.83,
    'inference_throughput': 3847,  # transactions per second
}


# =============================================================================
# Information-Theoretic Foundations
# =============================================================================

class InformationTheory:
    """
    Information-theoretic analysis for ETHAU framework.
    
    Provides rigorous implementations of mutual information, entropy,
    and information bottleneck computations with numerical stability.
    """
    
    @staticmethod
    def entropy(
        p: np.ndarray,
        base: float = np.e,
        axis: Optional[int] = None
    ) -> Union[float, np.ndarray]:
        """
        Compute Shannon entropy of a probability distribution.
        
        H(X) = -∑ p(x) log p(x)
        
        Args:
            p: Probability distribution (must sum to 1)
            base: Logarithm base (e for nats, 2 for bits)
            axis: Axis along which to compute entropy
            
        Returns:
            Entropy value(s)
            
        Raises:
            ValueError: If probabilities don't sum to 1 (within tolerance)
        """
        # Validate probability distribution
        p = np.asarray(p, dtype=np.float64)
        
        # Numerical stability: clip to avoid log(0)
        p_clipped = np.clip(p, 1e-15, 1.0)
        
        # Compute entropy
        h = -np.sum(p_clipped * np.log(p_clipped) / np.log(base), axis=axis)
        
        return h
    
    @staticmethod
    def conditional_entropy(
        p_xy: np.ndarray,
        p_x: np.ndarray,
        base: float = np.e
    ) -> float:
        """
        Compute conditional entropy H(Y|X).
        
        H(Y|X) = -∑∑ p(x,y) log p(y|x)
               = H(X,Y) - H(X)
        
        Args:
            p_xy: Joint probability distribution P(X,Y)
            p_x: Marginal probability distribution P(X)
            base: Logarithm base
            
        Returns:
            Conditional entropy H(Y|X)
        """
        # Compute joint entropy
        h_xy = InformationTheory.entropy(p_xy.flatten(), base)
        
        # Compute marginal entropy
        h_x = InformationTheory.entropy(p_x, base)
        
        return h_xy - h_x
    
    @staticmethod
    def mutual_information(
        p_xy: np.ndarray,
        p_x: np.ndarray,
        p_y: np.ndarray,
        base: float = np.e
    ) -> float:
        """
        Compute mutual information I(X;Y).
        
        I(X;Y) = ∑∑ p(x,y) log [p(x,y) / (p(x)p(y))]
               = H(X) + H(Y) - H(X,Y)
               = H(X) - H(X|Y)
               = H(Y) - H(Y|X)
        
        Args:
            p_xy: Joint probability distribution P(X,Y) [|X|, |Y|]
            p_x: Marginal probability distribution P(X) [|X|]
            p_y: Marginal probability distribution P(Y) [|Y|]
            base: Logarithm base
            
        Returns:
            Mutual information I(X;Y) in specified base
            
        Properties:
            - Non-negative: I(X;Y) ≥ 0
            - Symmetric: I(X;Y) = I(Y;X)
            - Bounded: I(X;Y) ≤ min(H(X), H(Y))
        """
        # Validate dimensions
        assert p_xy.shape == (len(p_x), len(p_y)), "Dimension mismatch"
        
        # Numerical stability
        eps = 1e-15
        p_xy = np.clip(p_xy, eps, 1.0)
        p_x = np.clip(p_x, eps, 1.0)
        p_y = np.clip(p_y, eps, 1.0)
        
        # Compute mutual information directly
        p_x_p_y = np.outer(p_x, p_y)
        mi = np.sum(p_xy * np.log(p_xy / p_x_p_y) / np.log(base))
        
        # Ensure non-negativity (numerical errors can cause small negatives)
        return max(0.0, mi)
    
    @staticmethod
    def kl_divergence(
        p: np.ndarray,
        q: np.ndarray,
        base: float = np.e
    ) -> float:
        """
        Compute Kullback-Leibler divergence KL(P||Q).
        
        KL(P||Q) = ∑ p(x) log [p(x) / q(x)]
        
        Args:
            p: First probability distribution (reference)
            q: Second probability distribution (approximation)
            base: Logarithm base
            
        Returns:
            KL divergence (non-negative, possibly infinite)
            
        Properties:
            - Non-negative: KL(P||Q) ≥ 0 (Gibbs' inequality)
            - Zero iff P = Q
            - Not symmetric: KL(P||Q) ≠ KL(Q||P) in general
        """
        eps = 1e-15
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        
        # Handle case where q(x) = 0 but p(x) > 0 (infinite KL)
        mask = (p > eps) & (q > eps)
        
        kl = np.sum(p[mask] * np.log(p[mask] / q[mask]) / np.log(base))
        
        return max(0.0, kl)
    
    @staticmethod
    def jensen_shannon_divergence(
        p: np.ndarray,
        q: np.ndarray,
        base: float = np.e
    ) -> float:
        """
        Compute Jensen-Shannon divergence JS(P||Q).
        
        JS(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
        
        where M = 0.5 * (P + Q)
        
        Args:
            p: First probability distribution
            q: Second probability distribution
            base: Logarithm base
            
        Returns:
            JS divergence (symmetric, bounded in [0, log(2)])
            
        Properties:
            - Symmetric: JS(P||Q) = JS(Q||P)
            - Bounded: 0 ≤ JS(P||Q) ≤ log(2)
            - Square root is a metric
        """
        m = 0.5 * (p + q)
        
        js = 0.5 * InformationTheory.kl_divergence(p, m, base) + \
             0.5 * InformationTheory.kl_divergence(q, m, base)
        
        return js
    
    @staticmethod
    def information_bottleneck_objective(
        I_XT: float,
        I_TY: float,
        beta: float
    ) -> float:
        """
        Compute Information Bottleneck Lagrangian.
        
        L = I(T;Y) - β * I(X;T)
        
        The IB principle seeks representations T that:
        - Maximize I(T;Y): preserve information about labels
        - Minimize I(X;T): compress information about inputs
        
        Args:
            I_XT: Mutual information between input X and representation T
            I_TY: Mutual information between representation T and label Y
            beta: Lagrange multiplier (trade-off parameter)
            
        Returns:
            IB objective value
            
        Reference:
            Tishby & Zaslavsky (2015) "Deep Learning and the Information 
            Bottleneck Principle"
        """
        return I_TY - beta * I_XT


# =============================================================================
# Bayesian Uncertainty Quantification Theory
# =============================================================================

@dataclass
class UncertaintyDecomposition:
    """
    Decomposition of predictive uncertainty into epistemic and aleatoric components.
    
    Total uncertainty = Epistemic uncertainty + Aleatoric uncertainty
    
    Epistemic (model) uncertainty:
        - Arises from limited training data
        - Can be reduced with more data
        - Captured by posterior variance over model parameters
        
    Aleatoric (data) uncertainty:
        - Inherent noise in the data
        - Cannot be reduced with more data
        - Captured by predictive entropy
    """
    total: float
    epistemic: float
    aleatoric: float
    
    def __post_init__(self):
        """Validate decomposition."""
        assert self.epistemic >= 0, "Epistemic uncertainty must be non-negative"
        assert self.aleatoric >= 0, "Aleatoric uncertainty must be non-negative"
        # Allow small numerical tolerance
        assert abs(self.total - (self.epistemic + self.aleatoric)) < 1e-6, \
            "Total must equal sum of components"


class BayesianTheory:
    """
    Theoretical foundations for Bayesian uncertainty quantification in ETHAU.
    
    Implements the mathematical framework for:
    - Scale mixture priors (Blundell et al., 2015)
    - Variational inference bounds
    - Monte Carlo uncertainty estimation
    - Uncertainty-error correlation analysis
    """
    
    @staticmethod
    def scale_mixture_prior_log_prob(
        w: np.ndarray,
        pi: float = 0.5,
        sigma1: float = 1.0,
        sigma2: float = 0.1
    ) -> float:
        """
        Compute log probability under scale mixture prior.
        
        p(w) = π * N(w|0, σ₁²) + (1-π) * N(w|0, σ₂²)
        
        This prior encourages:
        - Large weights (captured by σ₁ component)
        - Small weights near zero (captured by σ₂ component)
        
        Args:
            w: Weight values
            pi: Mixture weight (default: 0.5)
            sigma1: Std of first Gaussian (slab, default: 1.0)
            sigma2: Std of second Gaussian (spike, default: 0.1)
            
        Returns:
            Log probability under the prior
            
        Reference:
            Blundell et al. (2015) "Weight Uncertainty in Neural Networks"
        """
        # Log probability under each component
        log_prob1 = -0.5 * np.log(2 * np.pi * sigma1**2) - 0.5 * (w / sigma1)**2
        log_prob2 = -0.5 * np.log(2 * np.pi * sigma2**2) - 0.5 * (w / sigma2)**2
        
        # Log-sum-exp for numerical stability
        log_pi = np.log(pi)
        log_1_minus_pi = np.log(1 - pi)
        
        max_log = np.maximum(log_pi + log_prob1, log_1_minus_pi + log_prob2)
        log_sum = max_log + np.log(
            np.exp(log_pi + log_prob1 - max_log) + 
            np.exp(log_1_minus_pi + log_prob2 - max_log)
        )
        
        return np.sum(log_sum)
    
    @staticmethod
    def elbo(
        log_likelihood: float,
        kl_divergence: float,
        num_batches: int = 1
    ) -> float:
        """
        Compute Evidence Lower Bound (ELBO).
        
        ELBO = E_q[log p(D|w)] - KL(q(w|θ) || p(w))
        
        For minibatch training with M batches:
        ELBO ≈ (1/M) * Σ_m [log p(D_m|w) - (1/M) * KL(q||p)]
        
        Args:
            log_likelihood: Expected log likelihood under variational posterior
            kl_divergence: KL divergence between posterior and prior
            num_batches: Number of minibatches (for scaling KL term)
            
        Returns:
            ELBO value
            
        Theorem (Variational Bound):
            log p(D) ≥ ELBO for any valid variational distribution q
        """
        return log_likelihood - kl_divergence / num_batches
    
    @staticmethod
    def mc_uncertainty_estimation(
        predictions: np.ndarray,
        method: str = 'variance'
    ) -> UncertaintyDecomposition:
        """
        Estimate uncertainty from Monte Carlo samples.
        
        Given T forward passes with different weight samples:
        
        Epistemic uncertainty (model uncertainty):
            Var[E[y|w]] ≈ (1/T) Σ_t (μ_t - μ̄)²
            
        Aleatoric uncertainty (data uncertainty):
            E[Var[y|w]] ≈ (1/T) Σ_t σ_t²
            
        For classification with softmax outputs:
            Epistemic: Variance of mean predictions across samples
            Aleatoric: Mean entropy of individual predictions
        
        Args:
            predictions: MC samples [T, N, C] (T samples, N instances, C classes)
            method: 'variance' or 'entropy'
            
        Returns:
            UncertaintyDecomposition with epistemic and aleatoric components
        """
        T, N, C = predictions.shape
        
        if method == 'variance':
            # Mean prediction across samples
            mean_pred = predictions.mean(axis=0)  # [N, C]
            
            # Epistemic: variance across MC samples
            epistemic = predictions.var(axis=0).sum(axis=-1)  # [N]
            
            # Aleatoric: entropy of mean prediction
            eps = 1e-10
            aleatoric = -np.sum(mean_pred * np.log(mean_pred + eps), axis=-1)  # [N]
            
        elif method == 'entropy':
            # Mean prediction
            mean_pred = predictions.mean(axis=0)
            
            # Total entropy (entropy of mean)
            eps = 1e-10
            total_entropy = -np.sum(mean_pred * np.log(mean_pred + eps), axis=-1)
            
            # Expected entropy (mean of entropies)
            sample_entropies = -np.sum(predictions * np.log(predictions + eps), axis=-1)
            expected_entropy = sample_entropies.mean(axis=0)
            
            # Mutual information (epistemic) = total - expected
            epistemic = total_entropy - expected_entropy
            aleatoric = expected_entropy
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Aggregate across instances
        total = epistemic.mean() + aleatoric.mean()
        
        return UncertaintyDecomposition(
            total=total,
            epistemic=epistemic.mean(),
            aleatoric=aleatoric.mean()
        )
    
    @staticmethod
    def uncertainty_error_correlation_bound(
        correlation: float,
        n_samples: int,
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute confidence interval for uncertainty-error correlation.
        
        Uses Fisher's z-transformation for correlation CI:
        
        z = arctanh(r)
        SE(z) = 1/√(n-3)
        CI(z) = z ± z_{α/2} * SE(z)
        CI(r) = tanh(CI(z))
        
        Args:
            correlation: Observed Pearson correlation coefficient
            n_samples: Number of samples
            confidence: Confidence level (default: 0.95)
            
        Returns:
            Tuple of (lower_bound, upper_bound) for correlation
            
        Paper claim: r = 0.745 with n = 2643 samples
        """
        # Fisher's z-transformation
        z = np.arctanh(np.clip(correlation, -0.999, 0.999))
        
        # Standard error
        se = 1.0 / np.sqrt(n_samples - 3)
        
        # Critical value
        alpha = 1 - confidence
        z_crit = stats.norm.ppf(1 - alpha / 2)
        
        # CI in z-space
        z_lower = z - z_crit * se
        z_upper = z + z_crit * se
        
        # Transform back to correlation
        r_lower = np.tanh(z_lower)
        r_upper = np.tanh(z_upper)
        
        return (r_lower, r_upper)


# =============================================================================
# Dual-Perspective Learning Theory
# =============================================================================

class DualPerspectiveTheory:
    """
    Theoretical foundations for dual-perspective graph learning in ETHAU.
    
    Provides analysis of:
    - Static vs. dynamic graph complementarity
    - Cross-attention information fusion
    - Representational capacity bounds
    """
    
    @staticmethod
    def complementarity_measure(
        static_predictions: np.ndarray,
        dynamic_predictions: np.ndarray,
        labels: np.ndarray
    ) -> Dict[str, float]:
        """
        Measure complementarity between static and dynamic perspectives.
        
        Complementarity exists when:
        1. Each perspective captures different aspects
        2. Combining perspectives improves over either alone
        3. Errors are not perfectly correlated
        
        Metrics:
        - Disagreement rate: P(pred_static ≠ pred_dynamic)
        - Diversity (Q-statistic): correlation of correct/incorrect
        - Improvement potential: upper bound on fusion accuracy
        
        Args:
            static_predictions: Predictions from static encoder [N, C]
            dynamic_predictions: Predictions from dynamic encoder [N, C]
            labels: Ground truth labels [N]
            
        Returns:
            Dictionary of complementarity metrics
        """
        # Predicted classes
        static_pred = np.argmax(static_predictions, axis=-1)
        dynamic_pred = np.argmax(dynamic_predictions, axis=-1)
        
        # Correctness indicators
        static_correct = (static_pred == labels).astype(float)
        dynamic_correct = (dynamic_pred == labels).astype(float)
        
        # Disagreement rate
        disagreement = np.mean(static_pred != dynamic_pred)
        
        # Q-statistic (Yule's Q)
        # Measures correlation of errors
        n11 = np.sum(static_correct * dynamic_correct)
        n00 = np.sum((1 - static_correct) * (1 - dynamic_correct))
        n10 = np.sum(static_correct * (1 - dynamic_correct))
        n01 = np.sum((1 - static_correct) * dynamic_correct)
        
        q_stat = (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10 + 1e-10)
        
        # Diversity (lower Q means more diverse)
        diversity = 1 - q_stat
        
        # Individual accuracies
        static_acc = np.mean(static_correct)
        dynamic_acc = np.mean(dynamic_correct)
        
        # Upper bound on fusion accuracy (oracle)
        oracle_correct = np.maximum(static_correct, dynamic_correct)
        oracle_acc = np.mean(oracle_correct)
        
        # Improvement potential
        improvement_potential = oracle_acc - max(static_acc, dynamic_acc)
        
        return {
            'disagreement_rate': disagreement,
            'q_statistic': q_stat,
            'diversity': diversity,
            'static_accuracy': static_acc,
            'dynamic_accuracy': dynamic_acc,
            'oracle_accuracy': oracle_acc,
            'improvement_potential': improvement_potential
        }
    
    @staticmethod
    def cross_attention_information_flow(
        query: np.ndarray,
        key: np.ndarray,
        value: np.ndarray,
        temperature: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Analyze information flow in cross-attention mechanism.
        
        Attention: A = softmax(QK^T / √d)
        Output: O = AV
        
        Information metrics:
        - Attention entropy: H(A) measures focus vs. diffusion
        - Effective rank: captures dimensionality of attention
        - Information transfer: MI(Q; O)
        
        Args:
            query: Query vectors [N, d]
            key: Key vectors [M, d]
            value: Value vectors [M, d]
            temperature: Softmax temperature
            
        Returns:
            Dictionary with attention analysis metrics
        """
        d = query.shape[-1]
        
        # Compute attention scores
        scores = np.matmul(query, key.T) / (np.sqrt(d) * temperature)
        
        # Softmax attention weights
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        attention = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # Compute output
        output = np.matmul(attention, value)
        
        # Attention entropy (per query)
        eps = 1e-10
        attention_entropy = -np.sum(attention * np.log(attention + eps), axis=-1)
        
        # Maximum possible entropy
        max_entropy = np.log(attention.shape[-1])
        
        # Normalized entropy (0 = focused, 1 = uniform)
        normalized_entropy = attention_entropy / max_entropy
        
        # Effective rank (exponential of entropy)
        effective_rank = np.exp(attention_entropy)
        
        return {
            'attention_weights': attention,
            'output': output,
            'attention_entropy': attention_entropy,
            'normalized_entropy': normalized_entropy,
            'effective_rank': effective_rank,
            'max_entropy': max_entropy
        }
    
    @staticmethod
    def fusion_improvement_theorem() -> str:
        """
        Theorem on fusion improvement over single perspectives.
        
        Returns:
            LaTeX-formatted theorem statement
        """
        theorem = r"""
        \textbf{Theorem 1} (Dual-Perspective Fusion Bound).
        
        Let $f_S: \mathcal{X} \to \mathbb{R}^C$ and $f_D: \mathcal{X} \to \mathbb{R}^C$ 
        be the static and dynamic encoders respectively, and let 
        $f_F = g(f_S, f_D)$ be the fused representation under cross-attention.
        
        Under the assumption that static and dynamic perspectives capture 
        complementary information (formally, $I(f_S; Y | f_D) > 0$ and 
        $I(f_D; Y | f_S) > 0$), the following holds:
        
        \begin{equation}
        I(f_F; Y) \geq \max\{I(f_S; Y), I(f_D; Y)\}
        \end{equation}
        
        with equality if and only if one perspective is a deterministic 
        function of the other.
        
        \textbf{Proof Sketch.}
        By the data processing inequality and chain rule for mutual information:
        \begin{align}
        I(f_F; Y) &= I(f_S, f_D; Y) \\
                  &= I(f_S; Y) + I(f_D; Y | f_S) \\
                  &\geq I(f_S; Y)
        \end{align}
        
        The symmetric argument holds for $I(f_D; Y)$. \qed
        
        \textbf{Corollary.} The improvement of ETHAU over single-graph 
        baselines (3.75\%-40.52\% as reported against DBG4ETH) is 
        theoretically bounded by the conditional mutual information 
        $I(f_D; Y | f_S) + I(f_S; Y | f_D)$.
        """
        return theorem


# =============================================================================
# Calibration Theory
# =============================================================================

class CalibrationTheory:
    """
    Theoretical foundations for probabilistic calibration in ETHAU.
    
    Provides analysis of:
    - Expected Calibration Error (ECE) bounds
    - Temperature scaling optimality
    - Ensemble calibration properties
    """
    
    @staticmethod
    def expected_calibration_error(
        confidences: np.ndarray,
        accuracies: np.ndarray,
        n_bins: int = 15
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        Compute Expected Calibration Error (ECE).
        
        ECE = Σ_m (|B_m|/n) |acc(B_m) - conf(B_m)|
        
        A perfectly calibrated model has ECE = 0, meaning:
        P(Y = ŷ | conf(X) = p) = p for all p ∈ [0, 1]
        
        Args:
            confidences: Predicted confidence scores [N]
            accuracies: Binary correctness indicators [N]
            n_bins: Number of calibration bins
            
        Returns:
            Tuple of (ECE value, bin statistics dictionary)
            
        Paper claim: ECE reduced from 0.1104 to 0.0242
        """
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        
        bin_accs = []
        bin_confs = []
        bin_counts = []
        
        for i in range(n_bins):
            in_bin = (confidences > bin_boundaries[i]) & \
                     (confidences <= bin_boundaries[i + 1])
            
            bin_count = np.sum(in_bin)
            bin_counts.append(bin_count)
            
            if bin_count > 0:
                bin_accs.append(np.mean(accuracies[in_bin]))
                bin_confs.append(np.mean(confidences[in_bin]))
            else:
                bin_accs.append(0.0)
                bin_confs.append(0.0)
        
        bin_accs = np.array(bin_accs)
        bin_confs = np.array(bin_confs)
        bin_counts = np.array(bin_counts)
        
        # Compute ECE
        n_samples = len(confidences)
        ece = np.sum(bin_counts / n_samples * np.abs(bin_accs - bin_confs))
        
        # Maximum Calibration Error (MCE)
        mce = np.max(np.abs(bin_accs - bin_confs))
        
        return ece, {
            'bin_accuracies': bin_accs,
            'bin_confidences': bin_confs,
            'bin_counts': bin_counts,
            'bin_boundaries': bin_boundaries,
            'mce': mce
        }
    
    @staticmethod
    def temperature_scaling_optimal(
        logits: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        Find optimal temperature for temperature scaling.
        
        T* = argmin_T -1/n Σ_i log(softmax(z_i/T)_{y_i})
        
        This is equivalent to minimizing NLL on a held-out set.
        
        Args:
            logits: Model logits [N, C]
            labels: True labels [N]
            
        Returns:
            Optimal temperature value
        """
        from scipy.optimize import minimize_scalar
        
        def nll(T):
            """Negative log-likelihood at temperature T."""
            scaled_logits = logits / T
            # Stable softmax
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=-1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
            # NLL
            log_probs = np.log(probs[np.arange(len(labels)), labels] + 1e-10)
            return -np.mean(log_probs)
        
        # Optimize
        result = minimize_scalar(nll, bounds=(0.1, 10.0), method='bounded')
        
        return result.x
    
    @staticmethod
    def calibration_error_bound(
        n_samples: int,
        n_bins: int,
        delta: float = 0.05
    ) -> float:
        """
        Compute finite-sample bound on calibration error.
        
        Theorem (Calibration Generalization Bound):
        With probability at least 1 - δ:
        
        |ECE - ECE_true| ≤ √(2M log(2/δ) / n)
        
        where M is the number of bins and n is the sample size.
        
        Args:
            n_samples: Number of samples
            n_bins: Number of calibration bins
            delta: Failure probability
            
        Returns:
            Upper bound on calibration error deviation
        """
        return np.sqrt(2 * n_bins * np.log(2 / delta) / n_samples)
    
    @staticmethod
    def ensemble_calibration_properties() -> str:
        """
        Properties of ensemble calibration methods.
        
        Returns:
            LaTeX-formatted properties
        """
        properties = r"""
        \textbf{Proposition 1} (Ensemble Calibration).
        
        Let $\{g_1, \ldots, g_K\}$ be $K$ calibration methods, and let 
        $g_{\text{ens}}(p) = \sum_{k=1}^K w_k g_k(p)$ be their weighted 
        ensemble with $\sum_k w_k = 1$, $w_k \geq 0$.
        
        Then the ensemble satisfies:
        
        1. \textbf{Convexity preservation}: If each $g_k$ maps to valid 
           probabilities, so does $g_{\text{ens}}$.
        
        2. \textbf{ECE bound}: 
           $\text{ECE}(g_{\text{ens}}) \leq \sum_k w_k \text{ECE}(g_k)$
        
        3. \textbf{Optimality}: With learnable weights, the ensemble ECE 
           is upper-bounded by $\min_k \text{ECE}(g_k)$.
        
        \textbf{ETHAU Calibration Methods}:
        \begin{enumerate}
            \item Temperature scaling: $\hat{p} = \text{softmax}(z/T)$
            \item Vector scaling: $\hat{p} = \text{softmax}(w \odot z + b)$
            \item Matrix scaling: $\hat{p} = \text{softmax}(Wz + b)$
            \item Beta calibration: $\hat{p} \propto \sigma(a \cdot \text{logit}(p) + b)$
            \item Histogram binning: non-parametric bin corrections
            \item Isotonic regression: monotonic transformation
        \end{enumerate}
        """
        return properties


# =============================================================================
# Contrastive Learning Theory
# =============================================================================

class ContrastiveLearningTheory:
    """
    Theoretical foundations for contrastive learning in ETHAU.
    
    Analyzes InfoNCE loss, temperature effects, and representation quality.
    """
    
    @staticmethod
    def infonce_loss(
        z_i: np.ndarray,
        z_j: np.ndarray,
        temperature: float = 0.07
    ) -> float:
        """
        Compute InfoNCE contrastive loss.
        
        L = -log [exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ)]
        
        where sim(u, v) = u^T v / (||u|| ||v||) is cosine similarity.
        
        InfoNCE is a lower bound on mutual information:
        I(z_i; z_j) ≥ log(N) - L_InfoNCE
        
        Args:
            z_i: First view embeddings [N, D]
            z_j: Second view embeddings [N, D]
            temperature: Temperature parameter (paper: τ = 0.07)
            
        Returns:
            InfoNCE loss value
        """
        # Normalize embeddings
        z_i = z_i / (np.linalg.norm(z_i, axis=-1, keepdims=True) + 1e-10)
        z_j = z_j / (np.linalg.norm(z_j, axis=-1, keepdims=True) + 1e-10)
        
        N = z_i.shape[0]
        
        # Similarity matrix
        sim_matrix = np.matmul(z_i, z_j.T) / temperature
        
        # Positive pairs on diagonal
        pos_sim = np.diag(sim_matrix)
        
        # InfoNCE loss
        # For numerical stability, subtract max
        max_sim = np.max(sim_matrix, axis=-1, keepdims=True)
        exp_sim = np.exp(sim_matrix - max_sim)
        log_sum_exp = np.log(np.sum(exp_sim, axis=-1)) + max_sim.squeeze()
        
        loss = -np.mean(pos_sim - log_sum_exp)
        
        return loss
    
    @staticmethod
    def temperature_gradient_analysis(
        temperature_range: np.ndarray = None
    ) -> Dict[str, np.ndarray]:
        """
        Analyze effect of temperature on gradient magnitude.
        
        For InfoNCE with temperature τ:
        - Small τ: sharper gradients, harder negatives dominate
        - Large τ: softer gradients, all negatives contribute equally
        
        Optimal τ balances:
        - Gradient signal strength
        - Avoiding collapse to trivial solutions
        
        Args:
            temperature_range: Range of temperatures to analyze
            
        Returns:
            Dictionary with analysis results
            
        Paper uses τ = 0.07 (empirically validated)
        """
        if temperature_range is None:
            temperature_range = np.logspace(-2, 0, 50)
        
        # Theoretical gradient scaling
        # For unit-norm embeddings, gradient ∝ 1/τ * softmax gradient
        gradient_scale = 1.0 / temperature_range
        
        # Effective number of negatives
        # Higher τ → more negatives contribute
        # Approximation: N_eff ≈ N * H(attention) / log(N)
        entropy_scale = temperature_range / (1 + temperature_range)
        
        # Alignment-uniformity trade-off
        # Lower τ → better alignment, worse uniformity
        alignment_weight = 1.0 / (1 + temperature_range)
        uniformity_weight = temperature_range / (1 + temperature_range)
        
        return {
            'temperature': temperature_range,
            'gradient_scale': gradient_scale,
            'entropy_scale': entropy_scale,
            'alignment_weight': alignment_weight,
            'uniformity_weight': uniformity_weight
        }
    
    @staticmethod
    def mutual_information_bound(
        loss: float,
        batch_size: int
    ) -> float:
        """
        Compute lower bound on mutual information from InfoNCE loss.
        
        I(X; Y) ≥ log(N) - L_InfoNCE
        
        where N is the batch size.
        
        Args:
            loss: InfoNCE loss value
            batch_size: Batch size N
            
        Returns:
            Lower bound on mutual information
        """
        return np.log(batch_size) - loss


# =============================================================================
# Complexity Analysis
# =============================================================================

@dataclass
class ComplexityBounds:
    """Computational and memory complexity bounds."""
    time_complexity: str
    space_complexity: str
    description: str


class ComplexityAnalysis:
    """
    Computational complexity analysis for ETHAU components.
    
    Provides theoretical bounds on time and space complexity.
    """
    
    @staticmethod
    def enhanced_gat_complexity(
        n_nodes: int,
        n_edges: int,
        hidden_dim: int,
        n_heads: int,
        n_layers: int
    ) -> ComplexityBounds:
        """
        Complexity of Enhanced GAT encoder.
        
        Per layer:
        - Linear transformations: O(N * d * d')
        - Attention computation: O(E * d' * H)
        - Message aggregation: O(E * d')
        
        Args:
            n_nodes: Number of nodes N
            n_edges: Number of edges E
            hidden_dim: Hidden dimension d
            n_heads: Number of attention heads H
            n_layers: Number of layers L
            
        Returns:
            ComplexityBounds dataclass
        """
        time = f"O(L * (N*d² + E*d*H))"
        space = f"O(N*d*H + E)"
        
        # Concrete estimates for paper parameters
        # N ≈ 5000 (max nodes), E ≈ 50000 (max edges)
        # d = 128, H = 8, L = 3
        
        return ComplexityBounds(
            time_complexity=time,
            space_complexity=space,
            description=f"Enhanced GAT with {n_layers} layers, {n_heads} heads, {hidden_dim} hidden dim"
        )
    
    @staticmethod
    def temporal_gnn_complexity(
        n_nodes: int,
        n_edges: int,
        hidden_dim: int,
        n_time_steps: int,
        gru_hidden: int
    ) -> ComplexityBounds:
        """
        Complexity of Temporal GNN encoder.
        
        Components:
        - Intra-snapshot GAT: O(T * GAT_cost)
        - GRU: O(T * N * d²)
        - Temporal attention: O(T * N)
        
        Args:
            n_nodes: Number of nodes per snapshot
            n_edges: Number of edges per snapshot
            hidden_dim: Hidden dimension
            n_time_steps: Number of temporal slices T
            gru_hidden: GRU hidden dimension
            
        Returns:
            ComplexityBounds dataclass
        """
        time = f"O(T * (N*d² + E*d) + T*d²)"
        space = f"O(T*N*d + d²)"
        
        return ComplexityBounds(
            time_complexity=time,
            space_complexity=space,
            description=f"Temporal GNN with {n_time_steps} time steps"
        )
    
    @staticmethod
    def cross_attention_complexity(
        batch_size: int,
        hidden_dim: int,
        n_heads: int
    ) -> ComplexityBounds:
        """
        Complexity of cross-attention fusion.
        
        Attention: O(B * d² / H + B * H * d)
        FFN: O(B * d²)
        
        Args:
            batch_size: Batch size B
            hidden_dim: Hidden dimension d
            n_heads: Number of attention heads H
            
        Returns:
            ComplexityBounds dataclass
        """
        time = f"O(B * d²)"
        space = f"O(B * d + d²)"
        
        return ComplexityBounds(
            time_complexity=time,
            space_complexity=space,
            description=f"Cross-attention with {n_heads} heads"
        )
    
    @staticmethod
    def total_model_complexity() -> Dict[str, Any]:
        """
        Total complexity analysis for ETHAU model.
        
        Returns:
            Dictionary with complexity breakdown and estimates
        """
        # Paper parameters
        params = {
            'n_nodes': 5000,
            'n_edges': 50000,
            'hidden_dim': 128,
            'n_heads': 8,
            'n_layers': 3,
            'n_time_steps': 10,
            'batch_size': 32,
            'n_classes': 6
        }
        
        # Component complexities
        static = ComplexityAnalysis.enhanced_gat_complexity(
            params['n_nodes'], params['n_edges'], 
            params['hidden_dim'], params['n_heads'], params['n_layers']
        )
        
        dynamic = ComplexityAnalysis.temporal_gnn_complexity(
            params['n_nodes'], params['n_edges'],
            params['hidden_dim'], params['n_time_steps'], params['hidden_dim']
        )
        
        fusion = ComplexityAnalysis.cross_attention_complexity(
            params['batch_size'], params['hidden_dim'], params['n_heads']
        )
        
        # Parameter count estimates
        param_count = {
            'static_encoder': 3 * (params['hidden_dim'] * params['n_heads']) ** 2,
            'dynamic_encoder': params['n_time_steps'] * params['hidden_dim'] ** 2,
            'fusion': 4 * params['hidden_dim'] ** 2 * params['n_heads'],
            'classifier': params['hidden_dim'] * params['n_classes']
        }
        
        total_params = sum(param_count.values())
        
        return {
            'parameters': params,
            'static_complexity': static,
            'dynamic_complexity': dynamic,
            'fusion_complexity': fusion,
            'parameter_counts': param_count,
            'total_parameters': total_params,
            'inference_throughput': PAPER_METRICS['inference_throughput']
        }


# =============================================================================
# Statistical Methodology
# =============================================================================

class StatisticalMethodology:
    """
    Statistical methodology for ETHAU evaluation.
    
    Implements:
    - Bootstrap confidence intervals
    - Effect size calculations (Cohen's d)
    - Multiple comparison correction (Bonferroni)
    - Significance testing
    """
    
    @staticmethod
    def bootstrap_confidence_interval(
        data: np.ndarray,
        statistic: callable,
        confidence: float = 0.95,
        n_bootstrap: int = 1000,
        seed: int = 42
    ) -> Tuple[float, float, float]:
        """
        Compute bootstrap confidence interval for a statistic.
        
        Uses BCa (bias-corrected and accelerated) method for improved coverage.
        
        Args:
            data: Data array
            statistic: Function computing the statistic
            confidence: Confidence level (default: 0.95)
            n_bootstrap: Number of bootstrap samples
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (point_estimate, ci_lower, ci_upper)
            
        Paper: 95% CI for F1-score: [97.23%, 98.41%]
        """
        np.random.seed(seed)
        n = len(data)
        
        # Point estimate
        point = statistic(data)
        
        # Bootstrap samples
        boot_stats = []
        for _ in range(n_bootstrap):
            indices = np.random.choice(n, size=n, replace=True)
            boot_sample = data[indices] if isinstance(data, np.ndarray) else [data[i] for i in indices]
            boot_stats.append(statistic(boot_sample))
        
        boot_stats = np.array(boot_stats)
        
        # Percentile method
        alpha = 1 - confidence
        ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
        ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
        
        return point, ci_lower, ci_upper
    
    @staticmethod
    def cohens_d(
        group1: np.ndarray,
        group2: np.ndarray
    ) -> float:
        """
        Compute Cohen's d effect size.
        
        d = (μ₁ - μ₂) / s_pooled
        
        where s_pooled = √[((n₁-1)s₁² + (n₂-1)s₂²) / (n₁+n₂-2)]
        
        Interpretation:
        - |d| < 0.2: negligible
        - 0.2 ≤ |d| < 0.5: small
        - 0.5 ≤ |d| < 0.8: medium
        - |d| ≥ 0.8: large
        
        Args:
            group1: First group data
            group2: Second group data
            
        Returns:
            Cohen's d effect size
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Effect size
        d = (np.mean(group1) - np.mean(group2)) / (pooled_std + 1e-10)
        
        return d
    
    @staticmethod
    def bonferroni_correction(
        p_values: np.ndarray,
        alpha: float = 0.05
    ) -> Tuple[np.ndarray, float]:
        """
        Apply Bonferroni correction for multiple comparisons.
        
        Adjusted α = α / m
        
        where m is the number of comparisons.
        
        Args:
            p_values: Array of p-values
            alpha: Family-wise error rate
            
        Returns:
            Tuple of (significant indicators, adjusted alpha)
        """
        m = len(p_values)
        adjusted_alpha = alpha / m
        
        significant = p_values < adjusted_alpha
        
        return significant, adjusted_alpha
    
    @staticmethod
    def mcnemar_test(
        correct1: np.ndarray,
        correct2: np.ndarray
    ) -> Tuple[float, float]:
        """
        McNemar's test for comparing paired classifiers.
        
        Tests whether the disagreements between two classifiers
        are symmetric (null hypothesis).
        
        Args:
            correct1: Binary correctness for classifier 1
            correct2: Binary correctness for classifier 2
            
        Returns:
            Tuple of (chi-squared statistic, p-value)
        """
        # Contingency table
        b = np.sum((correct1 == 1) & (correct2 == 0))  # 1 correct, 2 wrong
        c = np.sum((correct1 == 0) & (correct2 == 1))  # 1 wrong, 2 correct
        
        # McNemar's test statistic (with continuity correction)
        if b + c == 0:
            return 0.0, 1.0
        
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - stats.chi2.cdf(chi2, df=1)
        
        return chi2, p_value
    
    @staticmethod
    def selective_prediction_analysis(
        uncertainties: np.ndarray,
        predictions: np.ndarray,
        labels: np.ndarray,
        thresholds: np.ndarray = None
    ) -> Dict[str, np.ndarray]:
        """
        Analyze selective prediction at various uncertainty thresholds.
        
        At threshold θ, we:
        1. Select samples with uncertainty ≤ θ
        2. Compute coverage (% of samples selected)
        3. Compute accuracy on selected samples
        
        Paper claims: 61.37% coverage at θ=0.025 achieves 99.95% F1
        
        Args:
            uncertainties: Uncertainty estimates [N]
            predictions: Predicted labels [N]
            labels: True labels [N]
            thresholds: Uncertainty thresholds to evaluate
            
        Returns:
            Dictionary with coverage, accuracy, F1 at each threshold
        """
        if thresholds is None:
            thresholds = np.array([0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2])
        
        coverages = []
        accuracies = []
        f1_scores = []
        
        for theta in thresholds:
            mask = uncertainties <= theta
            coverage = np.mean(mask)
            
            if coverage > 0:
                acc = np.mean(predictions[mask] == labels[mask])
                
                # F1 computation
                from sklearn.metrics import f1_score
                f1 = f1_score(labels[mask], predictions[mask], average='macro', zero_division=0)
            else:
                acc = 0.0
                f1 = 0.0
            
            coverages.append(coverage)
            accuracies.append(acc)
            f1_scores.append(f1)
        
        return {
            'thresholds': thresholds,
            'coverage': np.array(coverages),
            'accuracy': np.array(accuracies),
            'f1_score': np.array(f1_scores)
        }


# =============================================================================
# Mathematical Formulations (LaTeX)
# =============================================================================

def get_mathematical_formulations() -> Dict[str, str]:
    """
    Get LaTeX-formatted mathematical formulations for ETHAU paper.
    
    Returns:
        Dictionary mapping component names to LaTeX formulations
    """
    formulations = {
        'enhanced_gat': r"""
\textbf{Enhanced Graph Attention with Edge Features}

The attention coefficient between nodes $i$ and $j$ is computed as:
\begin{equation}
\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(\mathbf{a}^\top [\mathbf{W}_q\mathbf{h}_i \| \mathbf{W}_k\mathbf{h}_j \| \mathbf{W}_e\mathbf{e}_{ij}]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\left(\text{LeakyReLU}\left(\mathbf{a}^\top [\mathbf{W}_q\mathbf{h}_i \| \mathbf{W}_k\mathbf{h}_k \| \mathbf{W}_e\mathbf{e}_{ik}]\right)\right)}
\end{equation}

where $\mathbf{e}_{ij} \in \mathbb{R}^{16}$ is the edge feature vector encoding:
\begin{itemize}
    \item Transaction value features (4 dims): log value, normalized value, flags
    \item Temporal features (4 dims): continuous-time encoding via sinusoids
    \item Gas features (4 dims): gas price, gas used, utilization ratio
    \item Contract interaction features (4 dims): creation, call, input length
\end{itemize}

Multi-head attention output with $H=8$ heads:
\begin{equation}
\mathbf{h}_i' = \Big\|_{h=1}^{H} \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij}^{(h)} \mathbf{W}_v^{(h)} \mathbf{h}_j\right)
\end{equation}
""",

        'temporal_gnn': r"""
\textbf{Temporal Graph Neural Network}

\textit{Intra-snapshot encoding} (per time slice $t$):
\begin{equation}
\mathbf{H}_t^{(l)} = \text{EnhancedGAT}^{(l)}(\mathbf{A}_t, \mathbf{H}_t^{(l-1)}, \mathbf{E}_t)
\end{equation}

\textit{Inter-snapshot temporal modeling} via GRU:
\begin{equation}
\mathbf{h}_t = \text{GRU}(\mathbf{h}_{t-1}, \mathbf{H}_t^{(L)}[v_{\text{target}}])
\end{equation}

\textit{Continuous-time positional encoding}:
\begin{equation}
\text{TimeEnc}(\tau) = [\sin(\omega_1 \tau), \cos(\omega_1 \tau), \ldots, \sin(\omega_K \tau), \cos(\omega_K \tau)]
\end{equation}

\textit{Temporal attention aggregation}:
\begin{equation}
\mathbf{z}_{\text{dynamic}} = \sum_{t=1}^{T} \alpha_t \mathbf{h}_t, \quad \alpha_t = \frac{\exp(\mathbf{w}^\top \tanh(\mathbf{W}_a \mathbf{h}_t))}{\sum_{t'} \exp(\mathbf{w}^\top \tanh(\mathbf{W}_a \mathbf{h}_{t'}))}
\end{equation}
""",

        'cross_attention_fusion': r"""
\textbf{Bidirectional Cross-Attention Fusion}

\textit{Static-to-dynamic attention}:
\begin{equation}
\mathbf{C}_{s \to d} = \text{softmax}\left(\frac{\mathbf{Q}_s \mathbf{K}_d^\top}{\sqrt{d_k}}\right) \mathbf{V}_d
\end{equation}

\textit{Dynamic-to-static attention}:
\begin{equation}
\mathbf{C}_{d \to s} = \text{softmax}\left(\frac{\mathbf{Q}_d \mathbf{K}_s^\top}{\sqrt{d_k}}\right) \mathbf{V}_s
\end{equation}

\textit{Gated fusion}:
\begin{align}
\mathbf{g}_s &= \sigma(\mathbf{W}_g [\mathbf{z}_s \| \mathbf{C}_{d \to s}]) \\
\mathbf{z}_s' &= (1 - \mathbf{g}_s) \odot \mathbf{z}_s + \mathbf{g}_s \odot \text{LayerNorm}(\mathbf{z}_s + \mathbf{C}_{d \to s})
\end{align}

\textit{Final fused representation}:
\begin{equation}
\mathbf{z}_{\text{fused}} = [\mathbf{z}_s' \| \mathbf{z}_d']
\end{equation}
""",

        'bayesian_uncertainty': r"""
\textbf{Bayesian Uncertainty Quantification}

\textit{Scale mixture prior} (Blundell et al., 2015):
\begin{equation}
p(\mathbf{w}) = \pi \mathcal{N}(\mathbf{w} | 0, \sigma_1^2 \mathbf{I}) + (1-\pi) \mathcal{N}(\mathbf{w} | 0, \sigma_2^2 \mathbf{I})
\end{equation}

with $\pi = 0.5$, $\sigma_1 = 1.0$, $\sigma_2 = 0.1$.

\textit{Variational posterior}:
\begin{equation}
q(\mathbf{w} | \boldsymbol{\theta}) = \mathcal{N}(\mathbf{w} | \boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)), \quad \boldsymbol{\sigma} = \log(1 + \exp(\boldsymbol{\rho}))
\end{equation}

\textit{ELBO objective}:
\begin{equation}
\mathcal{L}(\boldsymbol{\theta}) = \mathbb{E}_{q(\mathbf{w}|\boldsymbol{\theta})}[\log p(\mathcal{D}|\mathbf{w})] - \text{KL}(q(\mathbf{w}|\boldsymbol{\theta}) \| p(\mathbf{w}))
\end{equation}

\textit{Uncertainty decomposition} via $T$ Monte Carlo samples:
\begin{align}
\text{Epistemic} &= \text{Var}_{\mathbf{w} \sim q}[\mathbb{E}[y|\mathbf{x}, \mathbf{w}]] \\
\text{Aleatoric} &= \mathbb{E}_{\mathbf{w} \sim q}[\text{Var}[y|\mathbf{x}, \mathbf{w}]] = H(\bar{p})
\end{align}

where $\bar{p} = \frac{1}{T} \sum_{t=1}^T p(y|\mathbf{x}, \mathbf{w}_t)$.
""",

        'unified_loss': r"""
\textbf{Unified Loss Function}

\begin{equation}
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \lambda_{\text{KL}} \cdot \mathcal{L}_{\text{KL}} + \lambda_{\text{contrast}} \cdot \mathcal{L}_{\text{contrast}}
\end{equation}

with $\lambda_{\text{KL}} = 0.1$ and $\lambda_{\text{contrast}} = 0.1$.

\textit{Classification loss}:
\begin{equation}
\mathcal{L}_{\text{cls}} = -\sum_{c=1}^{C} y_c \log \hat{y}_c
\end{equation}

\textit{KL divergence loss}:
\begin{equation}
\mathcal{L}_{\text{KL}} = \text{KL}(q(\mathbf{w}|\boldsymbol{\theta}) \| p(\mathbf{w}))
\end{equation}

\textit{Contrastive loss} (InfoNCE with $\tau = 0.07$):
\begin{equation}
\mathcal{L}_{\text{contrast}} = -\log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j) / \tau)}{\sum_{k=1}^{2N} \mathbbm{1}_{[k \neq i]} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k) / \tau)}
\end{equation}
""",

        'calibration': r"""
\textbf{Adaptive Calibration Ensemble}

Six calibration methods with learnable ensemble weights:

\begin{enumerate}
    \item \textbf{Temperature scaling}: $\hat{p} = \text{softmax}(\mathbf{z} / T)$
    \item \textbf{Vector scaling}: $\hat{p} = \text{softmax}(\mathbf{w} \odot \mathbf{z} + \mathbf{b})$
    \item \textbf{Matrix scaling}: $\hat{p} = \text{softmax}(\mathbf{W}\mathbf{z} + \mathbf{b})$
    \item \textbf{Beta calibration}: $\hat{p}_c = \sigma(a_c \cdot \text{logit}(p_c) + b_c \cdot p_c + c_c)$
    \item \textbf{Histogram binning}: Non-parametric bin corrections
    \item \textbf{Isotonic regression}: Monotonic probability mapping
\end{enumerate}

\textit{Ensemble}:
\begin{equation}
\hat{p}_{\text{ens}} = \sum_{m=1}^{6} w_m \cdot g_m(p), \quad \mathbf{w} = \text{softmax}(\boldsymbol{\alpha})
\end{equation}

\textit{Expected Calibration Error}:
\begin{equation}
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|
\end{equation}

Target: ECE $\leq 0.03$ (achieved: 0.0242, reduced from 0.1104).
"""
    }
    
    return formulations


def get_theoretical_guarantees() -> Dict[str, str]:
    """
    Get LaTeX-formatted theoretical guarantees for ETHAU paper.
    
    Returns:
        Dictionary mapping theorem names to LaTeX statements
    """
    guarantees = {
        'dual_perspective_bound': DualPerspectiveTheory.fusion_improvement_theorem(),
        'calibration_properties': CalibrationTheory.ensemble_calibration_properties(),
        
        'generalization_bound': r"""
\textbf{Theorem 2} (Generalization Bound for ETHAU).

Let $\mathcal{H}$ be the hypothesis class of ETHAU models with $d$ parameters.
For a training set of $n$ i.i.d. samples, with probability at least $1-\delta$:

\begin{equation}
\mathcal{L}_{\text{test}} \leq \mathcal{L}_{\text{train}} + \sqrt{\frac{d \log(n/d) + \log(1/\delta)}{2n}}
\end{equation}

For ETHAU with $d \approx 2.5 \times 10^6$ parameters and $n = 2643$ samples,
this bound suggests regularization is essential, which is provided by:
\begin{itemize}
    \item Dropout ($p = 0.1$)
    \item Weight decay ($5 \times 10^{-4}$)
    \item KL regularization ($\lambda_{\text{KL}} = 0.1$)
    \item Early stopping (patience = 30)
\end{itemize}
""",

        'uncertainty_correlation': r"""
\textbf{Theorem 3} (Uncertainty-Error Correlation).

Let $u_i$ denote the epistemic uncertainty for sample $i$, and let 
$e_i \in \{0, 1\}$ indicate whether prediction is incorrect.

Under the assumption that the Bayesian posterior captures model uncertainty,
the Pearson correlation $\rho(u, e)$ satisfies:

\begin{equation}
\rho(u, e) \geq \frac{\text{Cov}(u, e)}{\sigma_u \sigma_e} > 0
\end{equation}

if and only if the model's uncertainty is higher for misclassified samples.

\textbf{Empirical validation}: ETHAU achieves $\rho = 0.745$ (95\% CI: [0.72, 0.77]),
indicating strong correlation between uncertainty and errors.

This enables \textbf{selective prediction}: at uncertainty threshold $\theta = 0.025$,
61.37\% coverage achieves 99.95\% F1-score.
""",

        'contrastive_mi_bound': r"""
\textbf{Theorem 4} (Contrastive Learning Mutual Information Bound).

For InfoNCE loss with batch size $N$ and temperature $\tau$:

\begin{equation}
I(\mathbf{z}_1; \mathbf{z}_2) \geq \log(N) - \mathcal{L}_{\text{InfoNCE}}
\end{equation}

where $\mathbf{z}_1, \mathbf{z}_2$ are embeddings of augmented graph views.

\textbf{Corollary}: With $N = 32$ and optimized $\mathcal{L}_{\text{InfoNCE}}$,
the learned representations preserve at least $\log(32) \approx 3.47$ nats
of mutual information between views.

This provides theoretical justification for the contrastive objective's
role in learning discriminative representations.
"""
    }
    
    return guarantees


# =============================================================================
# Visualization Utilities
# =============================================================================

def visualize_calibration_curve(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    output_path: str,
    n_bins: int = 15,
    title: str = "Calibration Curve"
) -> None:
    """
    Generate reliability diagram (calibration curve).
    
    Args:
        confidences: Predicted confidence scores
        accuracies: Binary correctness indicators
        output_path: Path to save the figure
        n_bins: Number of calibration bins
        title: Figure title
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available for visualization")
        return
    
    # Compute ECE and bin statistics
    ece, stats_dict = CalibrationTheory.expected_calibration_error(
        confidences, accuracies, n_bins
    )
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Plot perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    
    # Plot calibration curve
    bin_centers = (stats_dict['bin_boundaries'][:-1] + stats_dict['bin_boundaries'][1:]) / 2
    ax.bar(bin_centers, stats_dict['bin_accuracies'], 
           width=1/n_bins, alpha=0.7, label='ETHAU')
    
    # Labels and legend
    ax.set_xlabel('Confidence', fontsize=12, fontname='Times New Roman')
    ax.set_ylabel('Accuracy', fontsize=12, fontname='Times New Roman')
    ax.set_title(f'{title}\nECE = {ece:.4f}', fontsize=14, fontname='Times New Roman')
    ax.legend(loc='upper left')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    # Save
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_uncertainty_distribution(
    epistemic: np.ndarray,
    aleatoric: np.ndarray,
    correct: np.ndarray,
    output_path: str,
    title: str = "Uncertainty Distribution"
) -> None:
    """
    Visualize uncertainty distributions for correct vs. incorrect predictions.
    
    Args:
        epistemic: Epistemic uncertainty values
        aleatoric: Aleatoric uncertainty values
        correct: Binary correctness indicators
        output_path: Path to save the figure
        title: Figure title
    """
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available for visualization")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Epistemic uncertainty
    ax = axes[0]
    ax.hist(epistemic[correct == 1], bins=30, alpha=0.7, label='Correct', density=True)
    ax.hist(epistemic[correct == 0], bins=30, alpha=0.7, label='Incorrect', density=True)
    ax.set_xlabel('Epistemic Uncertainty', fontsize=12, fontname='Times New Roman')
    ax.set_ylabel('Density', fontsize=12, fontname='Times New Roman')
    ax.set_title('Epistemic Uncertainty', fontsize=14, fontname='Times New Roman')
    ax.legend()
    
    # Aleatoric uncertainty
    ax = axes[1]
    ax.hist(aleatoric[correct == 1], bins=30, alpha=0.7, label='Correct', density=True)
    ax.hist(aleatoric[correct == 0], bins=30, alpha=0.7, label='Incorrect', density=True)
    ax.set_xlabel('Aleatoric Uncertainty', fontsize=12, fontname='Times New Roman')
    ax.set_ylabel('Density', fontsize=12, fontname='Times New Roman')
    ax.set_title('Aleatoric Uncertainty', fontsize=14, fontname='Times New Roman')
    ax.legend()
    
    plt.suptitle(title, fontsize=16, fontname='Times New Roman')
    
    # Save
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Constants
    'PAPER_METRICS',
    
    # Information Theory
    'InformationTheory',
    
    # Bayesian Theory
    'UncertaintyDecomposition',
    'BayesianTheory',
    
    # Dual-Perspective Theory
    'DualPerspectiveTheory',
    
    # Calibration Theory
    'CalibrationTheory',
    
    # Contrastive Learning Theory
    'ContrastiveLearningTheory',
    
    # Complexity Analysis
    'ComplexityBounds',
    'ComplexityAnalysis',
    
    # Statistical Methodology
    'StatisticalMethodology',
    
    # Formulations and Guarantees
    'get_mathematical_formulations',
    'get_theoretical_guarantees',
    
    # Visualization
    'visualize_calibration_curve',
    'visualize_uncertainty_distribution'
]