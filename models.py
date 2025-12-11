#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

Neural network architectures implementing:
- Bayesian neural network layers with scale mixture priors
- Enhanced Graph Attention Networks with 16D edge features
- Temporal Graph Neural Networks with continuous-time encoding
- Cross-attention fusion with bidirectional gating
- Adaptive calibration ensemble (6 methods)
- Epistemic and aleatoric uncertainty decomposition

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)

Reference Architecture:
    Static Encoder: Enhanced GAT (3 layers, 8 heads, 128 hidden dim)
    Dynamic Encoder: Intra-snapshot GAT + Inter-snapshot GRU
    Fusion: Bidirectional cross-attention with learned gating
    Uncertainty: Bayesian layers + MC Dropout decomposition
"""

import math
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, add_self_loops, degree

# Try to import config, with fallback for standalone usage
try:
    from config import ETHAUConfig
except ImportError:
    ETHAUConfig = None


# =============================================================================
# Constants (aligned with data_processor.py)
# =============================================================================

NODE_FEATURE_DIM = 64
EDGE_FEATURE_DIM = 16
DEFAULT_HIDDEN_DIM = 128
DEFAULT_NUM_HEADS = 8
DEFAULT_NUM_LAYERS = 3
DEFAULT_NUM_TIME_STEPS = 10
DEFAULT_NUM_CLASSES = 6


# =============================================================================
# Utility Functions
# =============================================================================

def init_weights(module: nn.Module) -> None:
    """Initialize weights using Xavier/Glorot initialization."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def log_sum_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable log-sum-exp for two tensors.
    
    Computes log(exp(a) + exp(b)) in a numerically stable way.
    """
    max_val = torch.max(a, b)
    return max_val + torch.log(torch.exp(a - max_val) + torch.exp(b - max_val))


# =============================================================================
# Bayesian Neural Network Components
# =============================================================================

class ScaleMixturePrior:
    """
    Scale mixture prior for Bayesian neural networks.
    
    Implements the spike-and-slab prior from Blundell et al. (2015):
    p(w) = π * N(0, σ₁²) + (1-π) * N(0, σ₂²)
    
    where σ₁ >> σ₂ creates a mixture of wide (slab) and narrow (spike) Gaussians.
    """
    
    def __init__(
        self,
        pi: float = 0.5,
        sigma1: float = 1.0,
        sigma2: float = 0.1
    ):
        """
        Initialize scale mixture prior.
        
        Args:
            pi: Mixture weight for first Gaussian (default: 0.5)
            sigma1: Standard deviation of first Gaussian (slab, default: 1.0)
            sigma2: Standard deviation of second Gaussian (spike, default: 0.1)
        """
        self.pi = pi
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.log_sigma1 = math.log(sigma1)
        self.log_sigma2 = math.log(sigma2)
        
        # Precompute log constants
        self.log_pi = math.log(pi)
        self.log_1_minus_pi = math.log(1 - pi)
    
    def log_prob(self, w: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of weights under scale mixture prior.
        
        Uses log-sum-exp trick for numerical stability.
        
        Args:
            w: Weight tensor
            
        Returns:
            Log probability (scalar tensor)
        """
        # Log probability under first Gaussian (slab)
        log_prob1 = (
            self.log_pi
            - self.log_sigma1
            - 0.5 * math.log(2 * math.pi)
            - 0.5 * (w / self.sigma1).pow(2)
        )
        
        # Log probability under second Gaussian (spike)
        log_prob2 = (
            self.log_1_minus_pi
            - self.log_sigma2
            - 0.5 * math.log(2 * math.pi)
            - 0.5 * (w / self.sigma2).pow(2)
        )
        
        # Log-sum-exp for numerical stability
        return log_sum_exp(log_prob1, log_prob2).sum()


class BayesianLinear(nn.Module):
    """
    Bayesian Linear layer with weight uncertainty.
    
    Implements variational inference with reparameterization trick
    following Blundell et al. (2015) "Weight Uncertainty in Neural Networks".
    
    The posterior is parameterized as:
        q(w|θ) = N(μ, σ²) where σ = log(1 + exp(ρ))
    
    Attributes:
        weight_mu: Mean of weight posterior
        weight_rho: Rho parameter for weight posterior (σ = softplus(ρ))
        bias_mu: Mean of bias posterior  
        bias_rho: Rho parameter for bias posterior
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_pi: float = 0.5,
        prior_sigma1: float = 1.0,
        prior_sigma2: float = 0.1,
        posterior_mu_init: Tuple[float, float] = (0.0, 0.1),
        posterior_rho_init: Tuple[float, float] = (-3.0, 0.1),
        bias: bool = True
    ):
        """
        Initialize Bayesian linear layer.
        
        Args:
            in_features: Size of input features
            out_features: Size of output features
            prior_pi: Mixture weight for scale mixture prior
            prior_sigma1: First sigma for scale mixture prior (slab)
            prior_sigma2: Second sigma for scale mixture prior (spike)
            posterior_mu_init: (mean, std) for initializing weight_mu
            posterior_rho_init: (mean, std) for initializing weight_rho
            bias: Whether to include bias term
        """
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        
        # Initialize prior
        self.prior = ScaleMixturePrior(
            pi=prior_pi,
            sigma1=prior_sigma1,
            sigma2=prior_sigma2
        )
        
        # Weight posterior parameters
        self.weight_mu = Parameter(
            torch.empty(out_features, in_features).normal_(
                posterior_mu_init[0], posterior_mu_init[1]
            )
        )
        self.weight_rho = Parameter(
            torch.empty(out_features, in_features).normal_(
                posterior_rho_init[0], posterior_rho_init[1]
            )
        )
        
        # Bias posterior parameters
        if bias:
            self.bias_mu = Parameter(
                torch.empty(out_features).normal_(
                    posterior_mu_init[0], posterior_mu_init[1]
                )
            )
            self.bias_rho = Parameter(
                torch.empty(out_features).normal_(
                    posterior_rho_init[0], posterior_rho_init[1]
                )
            )
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)
        
        # Storage for KL divergence (computed during forward)
        self._kl_divergence = 0.0
    
    @property
    def weight_sigma(self) -> torch.Tensor:
        """Compute weight posterior standard deviation."""
        return F.softplus(self.weight_rho)
    
    @property
    def bias_sigma(self) -> Optional[torch.Tensor]:
        """Compute bias posterior standard deviation."""
        if self.bias_rho is not None:
            return F.softplus(self.bias_rho)
        return None
    
    def _sample_weights(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Sample weights from posterior using reparameterization trick.
        
        w = μ + σ * ε, where ε ~ N(0, 1)
        
        Returns:
            Tuple of (sampled_weight, sampled_bias)
        """
        # Sample weight
        weight_epsilon = torch.randn_like(self.weight_mu)
        weight = self.weight_mu + self.weight_sigma * weight_epsilon
        
        # Sample bias
        bias = None
        if self.use_bias:
            bias_epsilon = torch.randn_like(self.bias_mu)
            bias = self.bias_mu + self.bias_sigma * bias_epsilon
        
        return weight, bias
    
    def _compute_kl_divergence(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute KL divergence between posterior and prior.
        
        KL(q||p) = E_q[log q(w) - log p(w)]
        
        Args:
            weight: Sampled weight tensor
            bias: Sampled bias tensor (optional)
            
        Returns:
            KL divergence value
        """
        # Log posterior for weights
        log_posterior_weight = self._log_gaussian(
            weight, self.weight_mu, self.weight_sigma
        )
        
        # Log prior for weights
        log_prior_weight = self.prior.log_prob(weight)
        
        # KL for weights
        kl = log_posterior_weight - log_prior_weight
        
        # KL for bias
        if bias is not None:
            log_posterior_bias = self._log_gaussian(
                bias, self.bias_mu, self.bias_sigma
            )
            log_prior_bias = self.prior.log_prob(bias)
            kl = kl + log_posterior_bias - log_prior_bias
        
        return kl
    
    def _log_gaussian(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute log probability under Gaussian distribution."""
        return (
            -0.5 * math.log(2 * math.pi)
            - torch.log(sigma)
            - 0.5 * ((x - mu) / sigma).pow(2)
        ).sum()
    
    def forward(
        self,
        x: torch.Tensor,
        sample: bool = True
    ) -> torch.Tensor:
        """
        Forward pass with optional weight sampling.
        
        Args:
            x: Input tensor [batch_size, in_features]
            sample: Whether to sample weights (True during training)
            
        Returns:
            Output tensor [batch_size, out_features]
        """
        if sample and self.training:
            # Sample weights and compute KL
            weight, bias = self._sample_weights()
            self._kl_divergence = self._compute_kl_divergence(weight, bias)
        else:
            # Use mean weights (MAP estimate)
            weight = self.weight_mu
            bias = self.bias_mu if self.use_bias else None
            self._kl_divergence = 0.0
        
        return F.linear(x, weight, bias)
    
    def kl_divergence(self) -> torch.Tensor:
        """Return the KL divergence computed during last forward pass."""
        return self._kl_divergence


# =============================================================================
# Continuous-Time Encoding
# =============================================================================

class ContinuousTimeEncoder(nn.Module):
    """
    Continuous-time positional encoding for temporal features.
    
    Uses sinusoidal encoding similar to Transformer positional encoding,
    but adapted for continuous timestamps rather than discrete positions.
    
    Encoding: [sin(ωt), cos(ωt)] for multiple frequency bands
    """
    
    def __init__(
        self,
        embed_dim: int = 64,
        num_frequencies: int = 32
    ):
        """
        Initialize continuous-time encoder.
        
        Args:
            embed_dim: Output embedding dimension
            num_frequencies: Number of frequency bands
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies
        
        # Learnable frequency parameters
        self.frequencies = nn.Parameter(
            torch.randn(num_frequencies) * 0.1
        )
        
        # Projection to output dimension
        self.projection = nn.Linear(num_frequencies * 2, embed_dim)
        
    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """
        Encode timestamps to continuous embeddings.
        
        Args:
            timestamps: Normalized timestamps [batch_size] or [batch_size, 1]
            
        Returns:
            Time embeddings [batch_size, embed_dim]
        """
        if timestamps.dim() == 1:
            timestamps = timestamps.unsqueeze(-1)
        
        # Compute frequency-scaled timestamps
        # [batch_size, 1] * [num_frequencies] -> [batch_size, num_frequencies]
        scaled = timestamps * self.frequencies.unsqueeze(0)
        
        # Sinusoidal encoding
        sin_enc = torch.sin(scaled)
        cos_enc = torch.cos(scaled)
        
        # Concatenate sin and cos
        encoding = torch.cat([sin_enc, cos_enc], dim=-1)
        
        # Project to output dimension
        return self.projection(encoding)


# =============================================================================
# Enhanced Graph Attention Layer
# =============================================================================

class EnhancedGATLayer(MessagePassing):
    """
    Enhanced Graph Attention layer with edge features.
    
    Extends standard GAT with:
    - 16D edge feature integration
    - Residual connections
    - Layer normalization
    - Structural encoding support
    
    Attention: α_ij = softmax(LeakyReLU(a^T [Wh_i || Wh_j || We_ij]))
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int = EDGE_FEATURE_DIM,
        heads: int = DEFAULT_NUM_HEADS,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
        concat: bool = True,
        add_self_loops: bool = True,
        bias: bool = True,
        residual: bool = True
    ):
        """
        Initialize Enhanced GAT layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension per head
            edge_dim: Edge feature dimension (default: 16)
            heads: Number of attention heads (default: 8)
            dropout: Dropout probability
            negative_slope: LeakyReLU negative slope
            concat: Concatenate heads (True) or average (False)
            add_self_loops: Whether to add self-loops
            bias: Whether to use bias
            residual: Whether to use residual connections
        """
        super().__init__(aggr='add', node_dim=0)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.heads = heads
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.concat = concat
        self.add_self_loops_flag = add_self_loops
        self.residual = residual
        
        # Output dimension
        self.out_dim = heads * out_channels if concat else out_channels
        
        # Linear transformations for query, key, value
        self.lin_q = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_k = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_v = nn.Linear(in_channels, heads * out_channels, bias=False)
        
        # Edge feature transformation
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        
        # Attention parameters
        self.att = Parameter(torch.empty(1, heads, out_channels * 3))
        
        # Bias
        if bias:
            self.bias = Parameter(torch.empty(self.out_dim))
        else:
            self.register_parameter('bias', None)
        
        # Residual projection (if input/output dims differ)
        if residual:
            if in_channels != self.out_dim:
                self.residual_proj = nn.Linear(in_channels, self.out_dim, bias=False)
            else:
                self.residual_proj = nn.Identity()
        else:
            self.residual_proj = None
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(self.out_dim)
        
        # Initialize parameters
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize learnable parameters."""
        nn.init.xavier_uniform_(self.lin_q.weight)
        nn.init.xavier_uniform_(self.lin_k.weight)
        nn.init.xavier_uniform_(self.lin_v.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        
        if hasattr(self.residual_proj, 'weight'):
            nn.init.xavier_uniform_(self.residual_proj.weight)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of Enhanced GAT layer.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
            
        Returns:
            Updated node features [num_nodes, out_dim]
        """
        num_nodes = x.size(0)
        
        # Handle empty graphs
        if edge_index.numel() == 0:
            # Return zeros with correct output dimension
            out = torch.zeros(num_nodes, self.out_dim, device=x.device, dtype=x.dtype)
            if self.residual_proj is not None:
                out = out + self.residual_proj(x)
            return self.layer_norm(out)
        
        # Add self-loops
        if self.add_self_loops_flag:
            edge_index, edge_attr = self._add_self_loops(
                edge_index, edge_attr, num_nodes
            )
        
        # Transform node features
        q = self.lin_q(x).view(-1, self.heads, self.out_channels)
        k = self.lin_k(x).view(-1, self.heads, self.out_channels)
        v = self.lin_v(x).view(-1, self.heads, self.out_channels)
        
        # Propagate messages
        out = self.propagate(
            edge_index,
            q=q, k=k, v=v,
            edge_attr=edge_attr,
            size=(num_nodes, num_nodes)
        )
        
        # Reshape output
        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)
        
        # Add bias
        if self.bias is not None:
            out = out + self.bias
        
        # Residual connection
        if self.residual_proj is not None:
            out = out + self.residual_proj(x)
        
        # Layer normalization
        out = self.layer_norm(out)
        
        return out
    
    def _add_self_loops(
        self,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        num_nodes: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Add self-loops with zero edge features."""
        # Add self-loop edges
        loop_index = torch.arange(num_nodes, device=edge_index.device)
        loop_index = loop_index.unsqueeze(0).repeat(2, 1)
        edge_index = torch.cat([edge_index, loop_index], dim=1)
        
        # Add zero edge features for self-loops
        if edge_attr is not None:
            loop_attr = torch.zeros(
                num_nodes, self.edge_dim,
                device=edge_attr.device, dtype=edge_attr.dtype
            )
            edge_attr = torch.cat([edge_attr, loop_attr], dim=0)
        
        return edge_index, edge_attr
    
    def message(
        self,
        q_i: torch.Tensor,
        k_j: torch.Tensor,
        v_j: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor],
        size_i: int
    ) -> torch.Tensor:
        """
        Compute attention-weighted messages.
        
        Args:
            q_i: Query features for target nodes [num_edges, heads, out_channels]
            k_j: Key features for source nodes [num_edges, heads, out_channels]
            v_j: Value features for source nodes [num_edges, heads, out_channels]
            edge_attr: Edge features [num_edges, edge_dim]
            index: Target node indices
            ptr: CSR pointer (optional)
            size_i: Number of target nodes
            
        Returns:
            Attention-weighted messages [num_edges, heads, out_channels]
        """
        # Transform edge features
        if edge_attr is not None:
            e = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
        else:
            e = torch.zeros_like(q_i)
        
        # Concatenate for attention computation
        # [num_edges, heads, out_channels * 3]
        concat_features = torch.cat([q_i, k_j, e], dim=-1)
        
        # Compute attention scores
        alpha = (concat_features * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        
        # Normalize attention scores
        alpha = softmax(alpha, index, ptr, size_i)
        
        # Apply dropout
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # Weight value features
        return v_j * alpha.unsqueeze(-1)


# =============================================================================
# Static Graph Encoder
# =============================================================================

class StaticEncoder(nn.Module):
    """
    Static Graph Encoder with Enhanced GAT layers.
    
    Architecture:
    - 3 Enhanced GAT layers with 8 heads
    - Bayesian final layer for uncertainty
    - Target node extraction (not graph pooling)
    - Projection head for embeddings
    
    Paper specification: 128 hidden dim, 3 layers, 8 heads
    """
    
    def __init__(
        self,
        in_channels: int = NODE_FEATURE_DIM,
        hidden_channels: int = DEFAULT_HIDDEN_DIM,
        out_channels: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_heads: int = DEFAULT_NUM_HEADS,
        edge_dim: int = EDGE_FEATURE_DIM,
        dropout: float = 0.1,
        use_bayesian: bool = True,
        prior_pi: float = 0.5,
        prior_sigma1: float = 1.0,
        prior_sigma2: float = 0.1
    ):
        """
        Initialize Static Encoder.
        
        Args:
            in_channels: Input node feature dimension (64)
            hidden_channels: Hidden dimension (128)
            out_channels: Output dimension (128)
            num_layers: Number of GAT layers (3)
            num_heads: Number of attention heads (8)
            edge_dim: Edge feature dimension (16)
            dropout: Dropout probability
            use_bayesian: Whether to use Bayesian final layer
            prior_pi, prior_sigma1, prior_sigma2: Bayesian prior parameters
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.use_bayesian = use_bayesian
        
        # Compute dimensions
        # After concatenating heads: hidden_channels * num_heads
        gat_out_dim = hidden_channels * num_heads
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else gat_out_dim
            
            self.gat_layers.append(
                EnhancedGATLayer(
                    in_channels=in_dim,
                    out_channels=hidden_channels,
                    edge_dim=edge_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True,
                    residual=(i > 0)  # Residual after first layer
                )
            )
        
        # Bayesian projection layer
        if use_bayesian:
            self.bayesian_layer = BayesianLinear(
                gat_out_dim,
                out_channels,
                prior_pi=prior_pi,
                prior_sigma1=prior_sigma1,
                prior_sigma2=prior_sigma2
            )
        else:
            self.bayesian_layer = None
            self.output_proj = nn.Linear(gat_out_dim, out_channels)
        
        # Embedding projection head (for contrastive learning)
        self.projection_head = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.apply(init_weights)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        target_indices: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of Static Encoder.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
            target_indices: Indices of target nodes [batch_size]
            batch: Batch assignment for nodes (optional)
            
        Returns:
            Dictionary with:
            - 'embeddings': Target node embeddings [batch_size, out_channels]
            - 'projections': Projected embeddings for contrastive learning
            - 'kl_loss': KL divergence from Bayesian layer
        """
        # Process through GAT layers
        h = x
        for i, gat_layer in enumerate(self.gat_layers):
            h = gat_layer(h, edge_index, edge_attr)
            
            # Apply activation and dropout (except last layer)
            if i < self.num_layers - 1:
                h = F.elu(h)
                h = self.dropout(h)
        
        # Extract target node embeddings
        target_embeddings = h[target_indices]
        
        # Apply Bayesian layer or standard projection
        kl_loss = torch.tensor(0.0, device=x.device)
        
        if self.use_bayesian and self.bayesian_layer is not None:
            embeddings = self.bayesian_layer(target_embeddings)
            kl_loss = self.bayesian_layer.kl_divergence()
        else:
            embeddings = self.output_proj(target_embeddings)
        
        # Projection head for contrastive learning
        projections = self.projection_head(embeddings)
        
        return {
            'embeddings': embeddings,
            'projections': projections,
            'kl_loss': kl_loss
        }
    
    def get_all_node_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Get embeddings for all nodes (for visualization)."""
        h = x
        for i, gat_layer in enumerate(self.gat_layers):
            h = gat_layer(h, edge_index, edge_attr)
            if i < self.num_layers - 1:
                h = F.elu(h)
        
        return h


# =============================================================================
# Intra-Snapshot Encoder (for Dynamic Graphs)
# =============================================================================

class IntraSnapshotEncoder(nn.Module):
    """
    Intra-snapshot encoder for processing individual time slices.
    
    Uses simplified GAT for efficiency within each snapshot,
    focusing on capturing local structural patterns.
    """
    
    def __init__(
        self,
        in_channels: int = NODE_FEATURE_DIM,
        hidden_channels: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = 2,
        num_heads: int = DEFAULT_NUM_HEADS,
        edge_dim: int = EDGE_FEATURE_DIM,
        dropout: float = 0.1
    ):
        """
        Initialize Intra-Snapshot Encoder.
        
        Args:
            in_channels: Input dimension
            hidden_channels: Hidden dimension
            num_layers: Number of GAT layers per snapshot
            num_heads: Number of attention heads
            edge_dim: Edge feature dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        self.hidden_channels = hidden_channels
        self.out_dim = hidden_channels * num_heads
        
        # GAT layers for intra-snapshot processing
        self.gat_layers = nn.ModuleList()
        
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else self.out_dim
            
            self.gat_layers.append(
                EnhancedGATLayer(
                    in_channels=in_dim,
                    out_channels=hidden_channels,
                    edge_dim=edge_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True,
                    residual=(i > 0)
                )
            )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Process a single snapshot.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
            
        Returns:
            Node embeddings [num_nodes, out_dim]
        """
        h = x
        for i, gat_layer in enumerate(self.gat_layers):
            h = gat_layer(h, edge_index, edge_attr)
            if i < len(self.gat_layers) - 1:
                h = F.elu(h)
                h = self.dropout(h)
        
        return h


# =============================================================================
# Dynamic Graph Encoder (Temporal GNN)
# =============================================================================

class DynamicEncoder(nn.Module):
    """
    Dynamic Graph Encoder with temporal modeling.
    
    Architecture:
    - Intra-snapshot GAT encoder for each time slice
    - GRU for inter-snapshot temporal dependencies
    - Continuous-time positional encoding
    - Temporal attention for sequence aggregation
    
    Paper specification: 10 time steps, GRU hidden 128
    """
    
    def __init__(
        self,
        in_channels: int = NODE_FEATURE_DIM,
        hidden_channels: int = DEFAULT_HIDDEN_DIM,
        out_channels: int = DEFAULT_HIDDEN_DIM,
        intra_num_layers: int = 2,
        num_heads: int = DEFAULT_NUM_HEADS,
        edge_dim: int = EDGE_FEATURE_DIM,
        num_time_steps: int = DEFAULT_NUM_TIME_STEPS,
        gru_num_layers: int = 1,
        dropout: float = 0.1,
        use_time_encoding: bool = True
    ):
        """
        Initialize Dynamic Encoder.
        
        Args:
            in_channels: Input node feature dimension
            hidden_channels: Hidden dimension for GAT
            out_channels: Output embedding dimension
            intra_num_layers: GAT layers per snapshot
            num_heads: Attention heads
            edge_dim: Edge feature dimension
            num_time_steps: Number of temporal slices
            gru_num_layers: GRU layers
            dropout: Dropout probability
            use_time_encoding: Whether to use continuous-time encoding
        """
        super().__init__()
        
        self.hidden_channels = hidden_channels
        self.num_time_steps = num_time_steps
        self.use_time_encoding = use_time_encoding
        
        # Intra-snapshot encoder
        self.intra_encoder = IntraSnapshotEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=intra_num_layers,
            num_heads=num_heads,
            edge_dim=edge_dim,
            dropout=dropout
        )
        
        # Dimension after GAT
        gat_out_dim = hidden_channels * num_heads
        
        # Continuous-time encoder
        if use_time_encoding:
            self.time_encoder = ContinuousTimeEncoder(
                embed_dim=gat_out_dim,
                num_frequencies=32
            )
        else:
            self.time_encoder = None
        
        # Inter-snapshot GRU
        self.gru = nn.GRU(
            input_size=gat_out_dim,
            hidden_size=gat_out_dim,
            num_layers=gru_num_layers,
            batch_first=True,
            dropout=dropout if gru_num_layers > 1 else 0.0
        )
        
        # Temporal attention for aggregating time steps
        self.temporal_attention = nn.Sequential(
            nn.Linear(gat_out_dim, hidden_channels),
            nn.Tanh(),
            nn.Linear(hidden_channels, 1)
        )
        
        # Output projection
        self.output_proj = nn.Linear(gat_out_dim, out_channels)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x_list: List[torch.Tensor],
        edge_index_list: List[torch.Tensor],
        edge_attr_list: List[Optional[torch.Tensor]],
        target_indices: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of Dynamic Encoder.
        
        Args:
            x_list: List of node features per time step
            edge_index_list: List of edge indices per time step
            edge_attr_list: List of edge attributes per time step
            target_indices: Indices of target nodes [batch_size]
            timestamps: Normalized timestamps per time step (optional)
            
        Returns:
            Dictionary with:
            - 'embeddings': Target node temporal embeddings [batch_size, out_channels]
            - 'temporal_weights': Attention weights over time steps
        """
        batch_size = target_indices.size(0)
        device = target_indices.device
        
        # Process each time step through intra-snapshot encoder
        temporal_embeddings = []
        
        for t in range(len(x_list)):
            x_t = x_list[t]
            edge_index_t = edge_index_list[t]
            edge_attr_t = edge_attr_list[t] if edge_attr_list else None
            
            # Handle empty time steps
            if x_t.size(0) == 0 or edge_index_t.numel() == 0:
                # Use zeros for empty time steps
                h_t = torch.zeros(
                    batch_size, self.intra_encoder.out_dim,
                    device=device
                )
            else:
                # Process through intra-snapshot encoder
                h_all = self.intra_encoder(x_t, edge_index_t, edge_attr_t)
                
                # Extract target node embeddings
                # Handle case where target_indices might be out of bounds
                valid_indices = target_indices[target_indices < h_all.size(0)]
                if valid_indices.size(0) > 0:
                    h_t = h_all[valid_indices]
                    # Pad if needed
                    if h_t.size(0) < batch_size:
                        padding = torch.zeros(
                            batch_size - h_t.size(0), h_all.size(1),
                            device=device
                        )
                        h_t = torch.cat([h_t, padding], dim=0)
                else:
                    h_t = torch.zeros(
                        batch_size, self.intra_encoder.out_dim,
                        device=device
                    )
            
            # Add continuous-time encoding if available
            if self.use_time_encoding and timestamps is not None and self.time_encoder is not None:
                time_embed = self.time_encoder(
                    timestamps[t].expand(batch_size)
                )
                h_t = h_t + time_embed
            
            temporal_embeddings.append(h_t)
        
        # Stack temporal embeddings [batch_size, num_time_steps, hidden_dim]
        temporal_sequence = torch.stack(temporal_embeddings, dim=1)
        
        # Process through GRU
        gru_output, _ = self.gru(temporal_sequence)
        
        # Compute temporal attention weights
        attn_scores = self.temporal_attention(gru_output).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        
        # Weighted aggregation
        aggregated = torch.bmm(
            attn_weights.unsqueeze(1),
            gru_output
        ).squeeze(1)
        
        # Output projection
        embeddings = self.output_proj(aggregated)
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return {
            'embeddings': embeddings,
            'temporal_weights': attn_weights
        }


# =============================================================================
# Cross-Attention Fusion Module
# =============================================================================

class CrossAttentionFusion(nn.Module):
    """
    Bidirectional cross-attention fusion for static and dynamic representations.
    
    Architecture:
    - Static-to-dynamic attention
    - Dynamic-to-static attention
    - Learned gating mechanism
    - Feed-forward networks
    
    Paper specification: 8 heads, bidirectional, with gating
    """
    
    def __init__(
        self,
        embed_dim: int = DEFAULT_HIDDEN_DIM,
        num_heads: int = DEFAULT_NUM_HEADS,
        dropout: float = 0.1,
        bidirectional: bool = True,
        use_gating: bool = True
    ):
        """
        Initialize Cross-Attention Fusion.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
            bidirectional: Use bidirectional attention
            use_gating: Use learned gating mechanism
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.bidirectional = bidirectional
        self.use_gating = use_gating
        
        # Static-to-dynamic cross-attention
        self.cross_attn_s2d = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # Dynamic-to-static cross-attention (if bidirectional)
        if bidirectional:
            self.cross_attn_d2s = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=True
            )
        else:
            self.cross_attn_d2s = None
        
        # Layer normalization
        self.norm_s1 = nn.LayerNorm(embed_dim)
        self.norm_s2 = nn.LayerNorm(embed_dim)
        self.norm_d1 = nn.LayerNorm(embed_dim)
        self.norm_d2 = nn.LayerNorm(embed_dim)
        
        # Feed-forward networks
        self.ff_static = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.ff_dynamic = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        # Learned gating mechanism
        if use_gating:
            self.gate_static = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Sigmoid()
            )
            self.gate_dynamic = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Sigmoid()
            )
        else:
            self.gate_static = None
            self.gate_dynamic = None
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim * 2, embed_dim * 2)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        static_embed: torch.Tensor,
        dynamic_embed: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of Cross-Attention Fusion.
        
        Args:
            static_embed: Static graph embeddings [batch_size, embed_dim]
            dynamic_embed: Dynamic graph embeddings [batch_size, embed_dim]
            
        Returns:
            Dictionary with:
            - 'fused': Fused embeddings [batch_size, embed_dim * 2]
            - 'static_enhanced': Enhanced static embeddings
            - 'dynamic_enhanced': Enhanced dynamic embeddings
            - 'attention_weights': Cross-attention weights
        """
        # Add sequence dimension for attention [batch_size, 1, embed_dim]
        static_seq = static_embed.unsqueeze(1)
        dynamic_seq = dynamic_embed.unsqueeze(1)
        
        # Static attending to dynamic
        s2d_output, s2d_weights = self.cross_attn_s2d(
            query=static_seq,
            key=dynamic_seq,
            value=dynamic_seq
        )
        
        # Residual and normalization
        static_enhanced = self.norm_s1(static_seq + self.dropout(s2d_output))
        
        # Feed-forward for static
        static_enhanced = self.norm_s2(
            static_enhanced + self.ff_static(static_enhanced)
        )
        
        # Dynamic attending to static (if bidirectional)
        if self.bidirectional and self.cross_attn_d2s is not None:
            d2s_output, d2s_weights = self.cross_attn_d2s(
                query=dynamic_seq,
                key=static_seq,
                value=static_seq
            )
            
            # Residual and normalization
            dynamic_enhanced = self.norm_d1(dynamic_seq + self.dropout(d2s_output))
            
            # Feed-forward for dynamic
            dynamic_enhanced = self.norm_d2(
                dynamic_enhanced + self.ff_dynamic(dynamic_enhanced)
            )
        else:
            dynamic_enhanced = dynamic_seq
            d2s_weights = None
        
        # Remove sequence dimension
        static_enhanced = static_enhanced.squeeze(1)
        dynamic_enhanced = dynamic_enhanced.squeeze(1)
        
        # Apply gating
        if self.use_gating and self.gate_static is not None:
            # Compute gates
            static_gate = self.gate_static(
                torch.cat([static_embed, dynamic_enhanced], dim=-1)
            )
            dynamic_gate = self.gate_dynamic(
                torch.cat([dynamic_embed, static_enhanced], dim=-1)
            )
            
            # Apply gates
            static_final = static_embed * (1 - static_gate) + static_enhanced * static_gate
            dynamic_final = dynamic_embed * (1 - dynamic_gate) + dynamic_enhanced * dynamic_gate
        else:
            static_final = static_enhanced
            dynamic_final = dynamic_enhanced
        
        # Concatenate for final fusion
        fused = torch.cat([static_final, dynamic_final], dim=-1)
        fused = self.output_proj(fused)
        
        return {
            'fused': fused,
            'static_enhanced': static_final,
            'dynamic_enhanced': dynamic_final,
            'attention_weights': {
                's2d': s2d_weights,
                'd2s': d2s_weights
            }
        }


# =============================================================================
# Calibration Module
# =============================================================================

class AdaptiveCalibration(nn.Module):
    """
    Adaptive calibration ensemble with 6 methods.
    
    Methods:
    1. Temperature Scaling
    2. Vector Scaling
    3. Matrix Scaling
    4. Beta Calibration
    5. Histogram Binning (non-parametric)
    6. Isotonic Regression (non-parametric)
    
    Paper specification: Ensemble with adaptive weights, target ECE < 0.03
    """
    
    def __init__(
        self,
        num_classes: int = DEFAULT_NUM_CLASSES,
        n_bins: int = 15
    ):
        """
        Initialize Adaptive Calibration.
        
        Args:
            num_classes: Number of output classes
            n_bins: Number of bins for histogram/isotonic methods
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.n_bins = n_bins
        
        # Temperature scaling (single parameter)
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
        # Vector scaling (per-class scaling and shift)
        self.vector_scale = nn.Parameter(torch.ones(num_classes))
        self.vector_shift = nn.Parameter(torch.zeros(num_classes))
        
        # Matrix scaling (full transformation)
        self.matrix_W = nn.Parameter(torch.eye(num_classes))
        self.matrix_b = nn.Parameter(torch.zeros(num_classes))
        
        # Beta calibration parameters
        self.beta_a = nn.Parameter(torch.ones(num_classes))
        self.beta_b = nn.Parameter(torch.ones(num_classes))
        self.beta_c = nn.Parameter(torch.zeros(num_classes))
        
        # Histogram binning (bin boundaries and corrections)
        self.register_buffer('bin_boundaries', torch.linspace(0, 1, n_bins + 1))
        self.register_buffer('bin_corrections', torch.zeros(n_bins))
        
        # Isotonic regression (monotonic mapping)
        self.register_buffer('isotonic_x', torch.linspace(0, 1, 100))
        self.register_buffer('isotonic_y', torch.linspace(0, 1, 100))
        
        # Ensemble weights (learnable)
        self.ensemble_weights = nn.Parameter(torch.ones(6) / 6)
    
    def forward(
        self,
        logits: torch.Tensor,
        method: str = 'ensemble'
    ) -> torch.Tensor:
        """
        Calibrate prediction logits.
        
        Args:
            logits: Raw logits [batch_size, num_classes]
            method: Calibration method ('ensemble', 'temperature', etc.)
            
        Returns:
            Calibrated probabilities [batch_size, num_classes]
        """
        if method == 'temperature':
            return self._temperature_scaling(logits)
        elif method == 'vector':
            return self._vector_scaling(logits)
        elif method == 'matrix':
            return self._matrix_scaling(logits)
        elif method == 'beta':
            return self._beta_calibration(logits)
        elif method == 'histogram':
            return self._histogram_binning(logits)
        elif method == 'isotonic':
            return self._isotonic_regression(logits)
        elif method == 'ensemble':
            return self._ensemble_calibration(logits)
        else:
            # Default: softmax without calibration
            return F.softmax(logits, dim=-1)
    
    def _temperature_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        """Temperature scaling calibration."""
        # Clamp temperature to prevent division by very small values
        temp = torch.clamp(self.temperature, min=0.1)
        return F.softmax(logits / temp, dim=-1)
    
    def _vector_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        """Vector scaling (per-class temperature and bias)."""
        scaled = logits * self.vector_scale + self.vector_shift
        return F.softmax(scaled, dim=-1)
    
    def _matrix_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        """Matrix scaling (affine transformation)."""
        scaled = torch.matmul(logits, self.matrix_W) + self.matrix_b
        return F.softmax(scaled, dim=-1)
    
    def _beta_calibration(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Beta calibration for multi-class.
        
        p_calibrated = sigmoid(a * logit(p) + b * p + c)
        """
        probs = F.softmax(logits, dim=-1)
        
        # Clip to avoid log(0)
        probs_clipped = torch.clamp(probs, 1e-7, 1 - 1e-7)
        
        # Log-odds (logit function)
        log_odds = torch.log(probs_clipped / (1 - probs_clipped))
        
        # Beta calibration transformation
        calibrated = torch.sigmoid(
            self.beta_a * log_odds + self.beta_b * probs + self.beta_c
        )
        
        # Normalize to sum to 1
        return calibrated / calibrated.sum(dim=-1, keepdim=True)
    
    def _histogram_binning(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Histogram binning calibration.
        
        Non-parametric method that corrects predictions based on 
        observed accuracy in confidence bins.
        """
        probs = F.softmax(logits, dim=-1)
        confidences = probs.max(dim=-1).values
        
        # Find bin indices
        bin_indices = torch.bucketize(confidences, self.bin_boundaries[1:-1])
        
        # Apply corrections (learned during calibration fitting)
        corrections = self.bin_corrections[bin_indices]
        
        # Adjust max probability
        calibrated = probs.clone()
        max_indices = probs.argmax(dim=-1)
        
        # Scatter corrections to max class
        calibrated.scatter_add_(
            1,
            max_indices.unsqueeze(-1),
            corrections.unsqueeze(-1)
        )
        
        # Ensure valid probabilities
        calibrated = torch.clamp(calibrated, 0, 1)
        calibrated = calibrated / calibrated.sum(dim=-1, keepdim=True)
        
        return calibrated
    
    def _isotonic_regression(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Isotonic regression calibration.
        
        Non-parametric monotonic transformation.
        """
        probs = F.softmax(logits, dim=-1)
        
        # Apply isotonic mapping to max probability
        confidences = probs.max(dim=-1).values
        
        # Interpolate using learned isotonic function
        calibrated_conf = torch.zeros_like(confidences)
        for i in range(len(confidences)):
            # Find interpolation position
            idx = torch.searchsorted(self.isotonic_x, confidences[i])
            idx = torch.clamp(idx, 1, len(self.isotonic_x) - 1)
            
            # Linear interpolation
            x0, x1 = self.isotonic_x[idx - 1], self.isotonic_x[idx]
            y0, y1 = self.isotonic_y[idx - 1], self.isotonic_y[idx]
            
            t = (confidences[i] - x0) / (x1 - x0 + 1e-8)
            calibrated_conf[i] = y0 + t * (y1 - y0)
        
        # Scale probabilities to match calibrated confidence
        scale = calibrated_conf / (confidences + 1e-8)
        calibrated = probs * scale.unsqueeze(-1)
        
        # Renormalize
        return calibrated / calibrated.sum(dim=-1, keepdim=True)
    
    def _ensemble_calibration(self, logits: torch.Tensor) -> torch.Tensor:
        """Adaptive ensemble of all calibration methods."""
        # Get calibrated probabilities from each method
        methods = [
            self._temperature_scaling(logits),
            self._vector_scaling(logits),
            self._matrix_scaling(logits),
            self._beta_calibration(logits),
            self._histogram_binning(logits),
            self._isotonic_regression(logits)
        ]
        
        # Stack methods [6, batch_size, num_classes]
        stacked = torch.stack(methods, dim=0)
        
        # Normalize ensemble weights
        weights = F.softmax(self.ensemble_weights, dim=0)
        
        # Weighted combination
        # [6] @ [6, batch_size, num_classes] -> [batch_size, num_classes]
        calibrated = torch.einsum('m,mbc->bc', weights, stacked)
        
        return calibrated
    
    def fit_histogram(
        self,
        probs: torch.Tensor,
        labels: torch.Tensor
    ) -> None:
        """
        Fit histogram binning parameters.
        
        Args:
            probs: Predicted probabilities
            labels: True labels
        """
        confidences = probs.max(dim=-1).values
        predictions = probs.argmax(dim=-1)
        correct = (predictions == labels).float()
        
        # Compute correction for each bin
        corrections = torch.zeros(self.n_bins, device=probs.device)
        
        for i in range(self.n_bins):
            bin_mask = (
                (confidences >= self.bin_boundaries[i]) &
                (confidences < self.bin_boundaries[i + 1])
            )
            if bin_mask.sum() > 0:
                bin_accuracy = correct[bin_mask].mean()
                bin_confidence = confidences[bin_mask].mean()
                corrections[i] = bin_accuracy - bin_confidence
        
        self.bin_corrections.copy_(corrections)
    
    def fit_isotonic(
        self,
        probs: torch.Tensor,
        labels: torch.Tensor
    ) -> None:
        """
        Fit isotonic regression parameters.
        
        Args:
            probs: Predicted probabilities
            labels: True labels
        """
        try:
            from sklearn.isotonic import IsotonicRegression
            
            confidences = probs.max(dim=-1).values.cpu().numpy()
            predictions = probs.argmax(dim=-1).cpu().numpy()
            correct = (predictions == labels.cpu().numpy()).astype(float)
            
            # Fit isotonic regression
            ir = IsotonicRegression(out_of_bounds='clip')
            ir.fit(confidences, correct)
            
            # Store fitted function
            x_grid = np.linspace(0, 1, 100)
            y_grid = ir.predict(x_grid)
            
            self.isotonic_x.copy_(torch.tensor(x_grid))
            self.isotonic_y.copy_(torch.tensor(y_grid))
            
        except ImportError:
            # Fallback: identity mapping
            pass
    
    @staticmethod
    def expected_calibration_error(
        probs: torch.Tensor,
        labels: torch.Tensor,
        n_bins: int = 15
    ) -> torch.Tensor:
        """
        Compute Expected Calibration Error (ECE).
        
        Args:
            probs: Predicted probabilities [batch_size, num_classes]
            labels: True labels [batch_size]
            n_bins: Number of calibration bins
            
        Returns:
            ECE value (scalar tensor)
        """
        confidences = probs.max(dim=-1).values
        predictions = probs.argmax(dim=-1)
        correct = (predictions == labels).float()
        
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
        ece = torch.tensor(0.0, device=probs.device)
        
        for i in range(n_bins):
            bin_mask = (
                (confidences > bin_boundaries[i]) &
                (confidences <= bin_boundaries[i + 1])
            )
            
            if bin_mask.sum() > 0:
                bin_accuracy = correct[bin_mask].mean()
                bin_confidence = confidences[bin_mask].mean()
                bin_size = bin_mask.float().mean()
                
                ece += bin_size * torch.abs(bin_accuracy - bin_confidence)
        
        return ece


# =============================================================================
# Main ETHAU Model
# =============================================================================

class ETHAUModel(nn.Module):
    """
    ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty
    
    Main model integrating:
    - Static encoder (Enhanced GAT with Bayesian layers)
    - Dynamic encoder (Intra-snapshot GAT + Inter-snapshot GRU)
    - Cross-attention fusion with bidirectional gating
    - Adaptive calibration ensemble
    - Epistemic and aleatoric uncertainty decomposition
    
    Paper metrics:
    - F1-score: 97.82% (95% CI: [97.23%, 98.41%])
    - ECE: 0.0242 (reduced from 0.1104)
    - Uncertainty-error correlation: 0.745
    """
    
    def __init__(
        self,
        config: Optional['ETHAUConfig'] = None,
        # Fallback parameters if config not provided
        node_features: int = NODE_FEATURE_DIM,
        edge_features: int = EDGE_FEATURE_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_classes: int = DEFAULT_NUM_CLASSES,
        num_static_layers: int = DEFAULT_NUM_LAYERS,
        num_heads: int = DEFAULT_NUM_HEADS,
        num_time_steps: int = DEFAULT_NUM_TIME_STEPS,
        dropout: float = 0.1,
        use_bayesian: bool = True,
        use_cross_attention: bool = True,
        use_gating: bool = True,
        prior_pi: float = 0.5,
        prior_sigma1: float = 1.0,
        prior_sigma2: float = 0.1
    ):
        """
        Initialize ETHAU model.
        
        Args:
            config: ETHAUConfig instance (preferred)
            node_features: Node feature dimension
            edge_features: Edge feature dimension
            hidden_dim: Hidden dimension
            num_classes: Number of output classes
            num_static_layers: GAT layers in static encoder
            num_heads: Attention heads
            num_time_steps: Number of temporal slices
            dropout: Dropout probability
            use_bayesian: Use Bayesian layers
            use_cross_attention: Use cross-attention fusion
            use_gating: Use gating in fusion
            prior_pi, prior_sigma1, prior_sigma2: Bayesian prior parameters
        """
        super().__init__()
        
        # Extract parameters from config if provided
        if config is not None:
            node_features = getattr(config.data, 'node_feature_dim', NODE_FEATURE_DIM)
            edge_features = getattr(config.data, 'edge_feature_dim', EDGE_FEATURE_DIM)
            hidden_dim = config.static_encoder.hidden_dim
            num_classes = config.data.num_classes
            num_static_layers = config.static_encoder.num_layers
            num_heads = config.static_encoder.num_heads
            num_time_steps = config.data.num_time_steps
            dropout = config.static_encoder.dropout
            use_bayesian = config.static_encoder.use_bayesian
            use_cross_attention = config.fusion.fusion_type == 'cross_attention'
            use_gating = config.fusion.use_gating
            prior_pi = config.static_encoder.prior_pi
            prior_sigma1 = config.static_encoder.prior_sigma1
            prior_sigma2 = config.static_encoder.prior_sigma2
        
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.use_bayesian = use_bayesian
        self.use_cross_attention = use_cross_attention
        
        # Static encoder
        self.static_encoder = StaticEncoder(
            in_channels=node_features,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            num_layers=num_static_layers,
            num_heads=num_heads,
            edge_dim=edge_features,
            dropout=dropout,
            use_bayesian=use_bayesian,
            prior_pi=prior_pi,
            prior_sigma1=prior_sigma1,
            prior_sigma2=prior_sigma2
        )
        
        # Dynamic encoder
        self.dynamic_encoder = DynamicEncoder(
            in_channels=node_features,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            intra_num_layers=2,
            num_heads=num_heads,
            edge_dim=edge_features,
            num_time_steps=num_time_steps,
            dropout=dropout
        )
        
        # Cross-attention fusion
        if use_cross_attention:
            self.fusion = CrossAttentionFusion(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                bidirectional=True,
                use_gating=use_gating
            )
            fusion_dim = hidden_dim * 2
        else:
            self.fusion = None
            fusion_dim = hidden_dim * 2
        
        # Calibration module
        self.calibration = AdaptiveCalibration(
            num_classes=num_classes,
            n_bins=15
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Initialize classifier weights
        self.classifier.apply(init_weights)
    
    def forward(
        self,
        static_data: Dict[str, torch.Tensor],
        dynamic_data: Dict[str, Any],
        target_indices: torch.Tensor,
        return_uncertainty: bool = True,
        calibration_method: str = 'ensemble'
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of ETHAU model.
        
        Args:
            static_data: Dictionary with 'x', 'edge_index', 'edge_attr'
            dynamic_data: Dictionary with 'x', 'edge_index', 'edge_attr' (lists)
            target_indices: Indices of target nodes [batch_size]
            return_uncertainty: Whether to compute uncertainty estimates
            calibration_method: Calibration method to use
            
        Returns:
            Dictionary with:
            - 'logits': Raw logits [batch_size, num_classes]
            - 'probs': Calibrated probabilities
            - 'embeddings': Fused embeddings
            - 'epistemic_uncertainty': Epistemic uncertainty (if requested)
            - 'aleatoric_uncertainty': Aleatoric uncertainty (if requested)
            - 'kl_loss': KL divergence from Bayesian layers
        """
        # Static encoder forward pass
        static_outputs = self.static_encoder(
            x=static_data['x'],
            edge_index=static_data['edge_index'],
            edge_attr=static_data.get('edge_attr'),
            target_indices=target_indices,
            batch=static_data.get('batch')
        )
        
        # Dynamic encoder forward pass
        dynamic_outputs = self.dynamic_encoder(
            x_list=dynamic_data['x'],
            edge_index_list=dynamic_data['edge_index'],
            edge_attr_list=dynamic_data.get('edge_attr', [None] * len(dynamic_data['x'])),
            target_indices=target_indices,
            timestamps=dynamic_data.get('timestamps')
        )
        
        # Get embeddings
        static_embed = static_outputs['embeddings']
        dynamic_embed = dynamic_outputs['embeddings']
        
        # Fusion
        if self.use_cross_attention and self.fusion is not None:
            fusion_outputs = self.fusion(static_embed, dynamic_embed)
            fused_embed = fusion_outputs['fused']
        else:
            fused_embed = torch.cat([static_embed, dynamic_embed], dim=-1)
        
        # Classification
        logits = self.classifier(fused_embed)
        
        # Calibration
        calibrated_probs = self.calibration(logits, method=calibration_method)
        
        # Build output dictionary
        outputs = {
            'logits': logits,
            'probs': calibrated_probs,
            'embeddings': fused_embed,
            'static_embeddings': static_embed,
            'dynamic_embeddings': dynamic_embed,
            'static_projections': static_outputs['projections'],
            'kl_loss': static_outputs['kl_loss'],
            'temporal_weights': dynamic_outputs['temporal_weights']
        }
        
        # Compute uncertainty if requested
        if return_uncertainty:
            # Aleatoric uncertainty (predictive entropy)
            probs = F.softmax(logits, dim=-1)
            aleatoric = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            outputs['aleatoric_uncertainty'] = aleatoric
            
            # Epistemic uncertainty placeholder
            # (Computed via MC Dropout in trainer, not here)
            outputs['epistemic_uncertainty'] = torch.zeros_like(aleatoric)
        
        return outputs
    
    def kl_loss(self) -> torch.Tensor:
        """Get total KL divergence from all Bayesian layers."""
        total_kl = torch.tensor(0.0)
        
        if hasattr(self.static_encoder, 'bayesian_layer'):
            if self.static_encoder.bayesian_layer is not None:
                total_kl = total_kl + self.static_encoder.bayesian_layer.kl_divergence()
        
        return total_kl
    
    def get_num_parameters(self) -> Dict[str, int]:
        """Get parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total,
            'trainable': trainable,
            'static_encoder': sum(p.numel() for p in self.static_encoder.parameters()),
            'dynamic_encoder': sum(p.numel() for p in self.dynamic_encoder.parameters()),
            'fusion': sum(p.numel() for p in self.fusion.parameters()) if self.fusion else 0,
            'classifier': sum(p.numel() for p in self.classifier.parameters()),
            'calibration': sum(p.numel() for p in self.calibration.parameters())
        }


# =============================================================================
# Model Factory
# =============================================================================

def build_model(config: Optional['ETHAUConfig'] = None, **kwargs) -> ETHAUModel:
    """
    Factory function to build ETHAU model.
    
    Args:
        config: ETHAUConfig instance
        **kwargs: Override parameters
        
    Returns:
        Initialized ETHAUModel instance
    """
    if config is not None:
        model = ETHAUModel(config=config)
    else:
        model = ETHAUModel(**kwargs)
    
    return model


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Constants
    'NODE_FEATURE_DIM',
    'EDGE_FEATURE_DIM',
    
    # Bayesian components
    'ScaleMixturePrior',
    'BayesianLinear',
    
    # Encoders
    'ContinuousTimeEncoder',
    'EnhancedGATLayer',
    'StaticEncoder',
    'IntraSnapshotEncoder',
    'DynamicEncoder',
    
    # Fusion
    'CrossAttentionFusion',
    
    # Calibration
    'AdaptiveCalibration',
    
    # Main model
    'ETHAUModel',
    'build_model'
]