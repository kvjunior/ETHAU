#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data processing module for ETHAU framework.

ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

This module handles Ethereum transaction data loading, preprocessing, static and 
dynamic graph construction, and graph augmentation techniques. Designed for 
compatibility with XBlock platform data and IEEE TIFS reproducibility standards.

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)
"""

import os
import gc
import hashlib
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any, Callable
from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler

try:
    from torch_geometric.data import Data, Batch
    from torch_geometric.utils import (
        to_undirected, 
        remove_self_loops, 
        degree,
        subgraph,
        coalesce,
        add_self_loops
    )
    from torch_geometric.loader import NeighborLoader
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    warnings.warn("PyTorch Geometric not available. Some features will be disabled.")

# Configure module logger
logger = logging.getLogger('ETHAU.data')


# =============================================================================
# Constants and Type Definitions
# =============================================================================

# Account type mapping (6 classes as per paper)
ACCOUNT_TYPE_MAP = {
    'exchange': 0,
    'ico-wallet': 1,
    'ico_wallet': 1,  # Alternative naming
    'mining': 2,
    'miner': 2,       # Alternative naming
    'phish-hack': 3,
    'phish_hack': 3,  # Alternative naming
    'phishing': 3,    # Alternative naming
    'hacker': 3,      # Alternative naming
    'defi': 4,
    'bridge': 5
}

# Reverse mapping for label names
ACCOUNT_TYPE_NAMES = {v: k for k, v in ACCOUNT_TYPE_MAP.items() if '-' in k or k in ['exchange', 'mining', 'defi', 'bridge']}

# Feature dimensions (aligned with paper specifications)
NODE_FEATURE_DIM = 64   # Paper: input_dim = 64
EDGE_FEATURE_DIM = 16   # Paper: edge_dim = 16


# =============================================================================
# Feature Extraction Utilities
# =============================================================================

@dataclass
class TransactionRecord:
    """Structured representation of an Ethereum transaction."""
    tx_hash: str
    block_number: int
    timestamp: int
    from_address: str
    to_address: str
    value: float           # In Wei, converted to ETH
    gas_price: float       # In Gwei
    gas_used: int
    gas_limit: int
    is_contract_creation: bool
    is_contract_call: bool
    input_data_length: int
    nonce: int
    tx_index: int
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TransactionRecord':
        """Create TransactionRecord from dictionary."""
        return cls(
            tx_hash=str(data.get('hash', data.get('tx_hash', ''))),
            block_number=int(data.get('block_number', data.get('blockNumber', 0))),
            timestamp=int(data.get('timestamp', data.get('timeStamp', 0))),
            from_address=str(data.get('from', data.get('from_address', ''))).lower(),
            to_address=str(data.get('to', data.get('to_address', ''))).lower(),
            value=float(data.get('value', 0)) / 1e18,  # Wei to ETH
            gas_price=float(data.get('gasPrice', data.get('gas_price', 0))) / 1e9,  # Wei to Gwei
            gas_used=int(data.get('gasUsed', data.get('gas_used', 21000))),
            gas_limit=int(data.get('gas', data.get('gas_limit', 21000))),
            is_contract_creation=str(data.get('to', data.get('to_address', ''))).strip() == '',
            is_contract_call=int(data.get('input_length', len(str(data.get('input', '0x'))))) > 2,
            input_data_length=int(data.get('input_length', len(str(data.get('input', '0x'))) // 2)),
            nonce=int(data.get('nonce', 0)),
            tx_index=int(data.get('transactionIndex', data.get('tx_index', 0)))
        )


class NodeFeatureExtractor:
    """
    Extract node features from transaction data.
    
    Computes 64-dimensional node features aligned with paper specifications,
    including transaction statistics, temporal patterns, and behavioral indicators.
    """
    
    def __init__(self, normalize: bool = True, scaler_type: str = 'robust'):
        """
        Initialize feature extractor.
        
        Args:
            normalize: Whether to normalize features
            scaler_type: Type of scaler ('standard', 'robust', 'minmax')
        """
        self.normalize = normalize
        self.scaler_type = scaler_type
        self.scaler = None
        self._fitted = False
        
    def extract_features(
        self, 
        address: str, 
        transactions: List[TransactionRecord]
    ) -> np.ndarray:
        """
        Extract 64-dimensional node features for an address.
        
        Args:
            address: Ethereum address
            transactions: List of transactions involving this address
            
        Returns:
            64-dimensional feature vector
        """
        address = address.lower()
        
        # Separate sent and received transactions
        sent_txs = [tx for tx in transactions if tx.from_address == address]
        received_txs = [tx for tx in transactions if tx.to_address == address]
        
        features = []
        
        # === Group 1: Transaction Count Features (4 dims) ===
        features.extend([
            len(sent_txs),                              # Total sent
            len(received_txs),                          # Total received
            len(sent_txs) + len(received_txs),          # Total transactions
            len(sent_txs) / (len(received_txs) + 1e-8)  # Send/receive ratio
        ])
        
        # === Group 2: Value Statistics - Sent (8 dims) ===
        sent_values = [tx.value for tx in sent_txs] if sent_txs else [0]
        features.extend([
            np.sum(sent_values),                        # Total sent value
            np.mean(sent_values),                       # Mean sent value
            np.std(sent_values),                        # Std sent value
            np.median(sent_values),                     # Median sent value
            np.min(sent_values),                        # Min sent value
            np.max(sent_values),                        # Max sent value
            np.percentile(sent_values, 25),             # Q1 sent value
            np.percentile(sent_values, 75)              # Q3 sent value
        ])
        
        # === Group 3: Value Statistics - Received (8 dims) ===
        recv_values = [tx.value for tx in received_txs] if received_txs else [0]
        features.extend([
            np.sum(recv_values),                        # Total received value
            np.mean(recv_values),                       # Mean received value
            np.std(recv_values),                        # Std received value
            np.median(recv_values),                     # Median received value
            np.min(recv_values),                        # Min received value
            np.max(recv_values),                        # Max received value
            np.percentile(recv_values, 25),             # Q1 received value
            np.percentile(recv_values, 75)              # Q3 received value
        ])
        
        # === Group 4: Gas Features (8 dims) ===
        all_txs = sent_txs + received_txs
        gas_prices = [tx.gas_price for tx in all_txs] if all_txs else [0]
        gas_used = [tx.gas_used for tx in all_txs] if all_txs else [0]
        features.extend([
            np.mean(gas_prices),                        # Mean gas price
            np.std(gas_prices),                         # Std gas price
            np.max(gas_prices),                         # Max gas price
            np.mean(gas_used),                          # Mean gas used
            np.std(gas_used),                           # Std gas used
            np.max(gas_used),                           # Max gas used
            np.sum([tx.gas_price * tx.gas_used for tx in sent_txs]) / 1e9 if sent_txs else 0,  # Total gas cost (ETH)
            np.mean([tx.gas_used / tx.gas_limit for tx in all_txs if tx.gas_limit > 0]) if all_txs else 0  # Gas efficiency
        ])
        
        # === Group 5: Temporal Features (12 dims) ===
        if all_txs:
            timestamps = sorted([tx.timestamp for tx in all_txs])
            time_diffs = np.diff(timestamps) if len(timestamps) > 1 else [0]
            
            # Activity time span
            time_span = (timestamps[-1] - timestamps[0]) / 86400 if len(timestamps) > 1 else 0  # Days
            
            # Time interval statistics
            features.extend([
                time_span,                                  # Activity span (days)
                np.mean(time_diffs) if len(time_diffs) > 0 else 0,   # Mean interval
                np.std(time_diffs) if len(time_diffs) > 0 else 0,    # Std interval
                np.min(time_diffs) if len(time_diffs) > 0 else 0,    # Min interval
                np.max(time_diffs) if len(time_diffs) > 0 else 0,    # Max interval
                np.median(time_diffs) if len(time_diffs) > 0 else 0, # Median interval
            ])
            
            # Activity patterns (hour of day distribution)
            hours = [(ts % 86400) // 3600 for ts in timestamps]
            hour_counts = np.bincount(hours, minlength=24)
            features.extend([
                np.argmax(hour_counts),                     # Peak activity hour
                np.std(hour_counts),                        # Activity hour variance
                len(set(hours)) / 24,                       # Active hours ratio
            ])
            
            # Transaction frequency
            features.extend([
                len(all_txs) / (time_span + 1),             # Tx per day
                len(sent_txs) / (time_span + 1),            # Sent per day
                len(received_txs) / (time_span + 1)         # Received per day
            ])
        else:
            features.extend([0] * 12)
        
        # === Group 6: Contract Interaction Features (8 dims) ===
        contract_creations = sum(1 for tx in sent_txs if tx.is_contract_creation)
        contract_calls = sum(1 for tx in all_txs if tx.is_contract_call)
        features.extend([
            contract_creations,                             # Contract creations
            contract_calls,                                 # Contract calls
            contract_calls / (len(all_txs) + 1e-8),         # Contract call ratio
            np.mean([tx.input_data_length for tx in all_txs]) if all_txs else 0,  # Mean input length
            np.max([tx.input_data_length for tx in all_txs]) if all_txs else 0,   # Max input length
            sum(1 for tx in sent_txs if tx.is_contract_call),   # Sent contract calls
            sum(1 for tx in received_txs if tx.is_contract_call), # Received contract calls
            1 if contract_creations > 0 else 0              # Is contract creator
        ])
        
        # === Group 7: Network Features (8 dims) ===
        unique_sent_to = len(set(tx.to_address for tx in sent_txs))
        unique_recv_from = len(set(tx.from_address for tx in received_txs))
        features.extend([
            unique_sent_to,                                 # Unique recipients
            unique_recv_from,                               # Unique senders
            unique_sent_to + unique_recv_from,              # Total unique counterparties
            unique_sent_to / (len(sent_txs) + 1e-8),        # Recipient diversity
            unique_recv_from / (len(received_txs) + 1e-8),  # Sender diversity
            len(sent_txs) / (unique_sent_to + 1e-8),        # Avg txs per recipient
            len(received_txs) / (unique_recv_from + 1e-8),  # Avg txs per sender
            min(unique_sent_to, unique_recv_from) / (max(unique_sent_to, unique_recv_from) + 1e-8)  # Counterparty balance
        ])
        
        # === Group 8: Behavioral Indicators (8 dims) ===
        # Nonce patterns (for sent transactions)
        nonces = [tx.nonce for tx in sent_txs] if sent_txs else [0]
        features.extend([
            max(nonces) if nonces else 0,                   # Max nonce (account age proxy)
            np.std(np.diff(sorted(nonces))) if len(nonces) > 1 else 0,  # Nonce regularity
        ])
        
        # Value patterns
        if len(sent_values) > 1:
            value_changes = np.diff(sorted(sent_values))
            features.append(np.std(value_changes))          # Value change volatility
        else:
            features.append(0)
            
        if len(recv_values) > 1:
            value_changes = np.diff(sorted(recv_values))
            features.append(np.std(value_changes))          # Receive value volatility
        else:
            features.append(0)
        
        # Balance proxy
        features.append(np.sum(recv_values) - np.sum(sent_values))  # Net flow
        
        # Activity concentration
        if all_txs:
            block_numbers = [tx.block_number for tx in all_txs]
            features.append(np.std(block_numbers) if len(block_numbers) > 1 else 0)  # Block spread
        else:
            features.append(0)
            
        # Round number preference (potential bot indicator)
        round_values = sum(1 for v in sent_values + recv_values if v > 0 and v == int(v))
        features.append(round_values / (len(sent_values) + len(recv_values) + 1e-8))
        
        # Self-transaction indicator
        self_txs = sum(1 for tx in all_txs if tx.from_address == tx.to_address)
        features.append(self_txs / (len(all_txs) + 1e-8))
        
        # Ensure exactly 64 dimensions
        features = np.array(features, dtype=np.float32)
        assert len(features) == NODE_FEATURE_DIM, f"Expected {NODE_FEATURE_DIM} features, got {len(features)}"
        
        # Handle NaN and Inf values
        features = np.nan_to_num(features, nan=0.0, posinf=1e10, neginf=-1e10)
        
        return features
    
    def fit(self, feature_matrix: np.ndarray) -> 'NodeFeatureExtractor':
        """
        Fit the scaler on training data.
        
        Args:
            feature_matrix: (N, 64) feature matrix
            
        Returns:
            Self for method chaining
        """
        if self.normalize:
            if self.scaler_type == 'robust':
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            self.scaler.fit(feature_matrix)
            self._fitted = True
        return self
    
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Transform features using fitted scaler.
        
        Args:
            features: Feature vector or matrix
            
        Returns:
            Normalized features
        """
        if not self.normalize or not self._fitted:
            return features
            
        if features.ndim == 1:
            features = features.reshape(1, -1)
            return self.scaler.transform(features).flatten()
        return self.scaler.transform(features)


class EdgeFeatureExtractor:
    """
    Extract edge features from transaction data.
    
    Computes 16-dimensional edge features aligned with paper specifications.
    """
    
    @staticmethod
    def extract_features(tx: TransactionRecord, time_min: int, time_max: int) -> np.ndarray:
        """
        Extract 16-dimensional edge features from a transaction.
        
        Args:
            tx: Transaction record
            time_min: Minimum timestamp for normalization
            time_max: Maximum timestamp for normalization
            
        Returns:
            16-dimensional edge feature vector
        """
        time_range = max(time_max - time_min, 1)
        normalized_time = (tx.timestamp - time_min) / time_range
        
        features = [
            # Transaction value features (4 dims)
            np.log1p(tx.value),                             # Log transaction value
            tx.value / (tx.value + 1),                      # Normalized value (0-1)
            1 if tx.value > 0 else 0,                       # Has value flag
            1 if tx.value >= 1.0 else 0,                    # Large transaction flag (>= 1 ETH)
            
            # Temporal features (4 dims)
            normalized_time,                                 # Normalized timestamp
            np.sin(2 * np.pi * normalized_time),            # Temporal sine encoding
            np.cos(2 * np.pi * normalized_time),            # Temporal cosine encoding
            (tx.timestamp % 86400) / 86400,                 # Time of day (normalized)
            
            # Gas features (4 dims)
            np.log1p(tx.gas_price),                         # Log gas price
            np.log1p(tx.gas_used),                          # Log gas used
            tx.gas_used / (tx.gas_limit + 1e-8),            # Gas utilization ratio
            np.log1p(tx.gas_price * tx.gas_used / 1e9),     # Log transaction fee (ETH)
            
            # Contract interaction features (4 dims)
            1 if tx.is_contract_creation else 0,            # Contract creation flag
            1 if tx.is_contract_call else 0,                # Contract call flag
            np.log1p(tx.input_data_length),                 # Log input data length
            tx.tx_index / 256                               # Normalized transaction index in block
        ]
        
        features = np.array(features, dtype=np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        
        assert len(features) == EDGE_FEATURE_DIM, f"Expected {EDGE_FEATURE_DIM} features, got {len(features)}"
        
        return features


# =============================================================================
# Graph Augmentation
# =============================================================================

class GraphAugmentation:
    """
    Graph augmentation techniques for contrastive learning.
    
    Implements augmentation strategies aligned with paper specifications:
    - Node dropout
    - Edge dropout  
    - Feature masking
    - Adaptive importance-aware augmentation
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize augmentation module.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.RandomState(seed)
        if seed is not None:
            torch.manual_seed(seed)
    
    def edge_dropout(
        self, 
        edge_index: torch.Tensor, 
        edge_attr: Optional[torch.Tensor] = None,
        p: float = 0.1,
        force_undirected: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Randomly drop edges with probability p.
        
        Args:
            edge_index: Edge index tensor [2, E]
            edge_attr: Edge attribute tensor [E, D]
            p: Drop probability
            force_undirected: Ensure undirected graph after dropping
            
        Returns:
            Tuple of (edge_index, edge_attr) after dropping
        """
        if edge_index.size(1) == 0:
            return edge_index, edge_attr
            
        num_edges = edge_index.size(1)
        mask = torch.rand(num_edges, device=edge_index.device) > p
        
        # Ensure at least one edge remains
        if mask.sum() == 0:
            mask[torch.randint(num_edges, (1,))] = True
        
        edge_index_new = edge_index[:, mask]
        edge_attr_new = edge_attr[mask] if edge_attr is not None else None
        
        if force_undirected:
            edge_index_new = to_undirected(edge_index_new)
            if edge_attr_new is not None:
                # Duplicate edge attributes for undirected
                edge_attr_new = torch.cat([edge_attr_new, edge_attr_new], dim=0)
        
        return edge_index_new, edge_attr_new
    
    def node_dropout(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        p: float = 0.1,
        min_nodes: int = 2
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Randomly drop nodes with probability p.
        
        Args:
            x: Node feature tensor [N, D]
            edge_index: Edge index tensor [2, E]
            edge_attr: Edge attribute tensor [E, D]
            p: Drop probability
            min_nodes: Minimum number of nodes to retain
            
        Returns:
            Tuple of (x, edge_index, edge_attr) after dropping
        """
        num_nodes = x.size(0)
        
        if num_nodes <= min_nodes:
            return x, edge_index, edge_attr
        
        # Generate keep mask
        keep_mask = torch.rand(num_nodes, device=x.device) > p
        
        # Ensure minimum nodes
        if keep_mask.sum() < min_nodes:
            indices = torch.randperm(num_nodes, device=x.device)[:min_nodes]
            keep_mask[indices] = True
        
        # Get induced subgraph
        edge_index_new, edge_attr_new, edge_mask = subgraph(
            keep_mask, edge_index, edge_attr, 
            relabel_nodes=True, num_nodes=num_nodes,
            return_edge_mask=True
        )
        
        x_new = x[keep_mask]
        
        return x_new, edge_index_new, edge_attr_new
    
    def feature_masking(
        self,
        x: torch.Tensor,
        p: float = 0.1,
        mask_value: float = 0.0
    ) -> torch.Tensor:
        """
        Randomly mask node features with probability p.
        
        Args:
            x: Node feature tensor [N, D]
            p: Masking probability
            mask_value: Value to use for masked features
            
        Returns:
            Masked feature tensor
        """
        mask = torch.rand_like(x) > p
        return x * mask + mask_value * (~mask).float()
    
    def edge_attr_masking(
        self,
        edge_attr: Optional[torch.Tensor],
        p: float = 0.1
    ) -> Optional[torch.Tensor]:
        """
        Randomly mask edge attributes with probability p.
        
        Args:
            edge_attr: Edge attribute tensor [E, D]
            p: Masking probability
            
        Returns:
            Masked edge attribute tensor
        """
        if edge_attr is None:
            return None
        mask = torch.rand_like(edge_attr) > p
        return edge_attr * mask
    
    def adaptive_edge_dropout(
        self,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        node_importance: Optional[torch.Tensor] = None,
        p: float = 0.1
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Drop edges with probability inversely proportional to node importance.
        
        Important edges (connecting high-degree nodes) are less likely to be dropped.
        
        Args:
            edge_index: Edge index tensor [2, E]
            edge_attr: Edge attribute tensor [E, D]
            node_importance: Node importance scores [N]
            p: Base drop probability
            
        Returns:
            Tuple of (edge_index, edge_attr) after dropping
        """
        if edge_index.size(1) == 0:
            return edge_index, edge_attr
            
        num_edges = edge_index.size(1)
        num_nodes = edge_index.max().item() + 1
        
        # Compute node importance from degree if not provided
        if node_importance is None:
            node_importance = degree(edge_index[0], num_nodes).float()
            node_importance = node_importance / (node_importance.max() + 1e-8)
        
        # Compute edge importance from node importance
        src_importance = node_importance[edge_index[0]]
        dst_importance = node_importance[edge_index[1]]
        edge_importance = (src_importance + dst_importance) / 2
        
        # Drop probability inversely proportional to importance
        drop_prob = p * (1 - edge_importance)
        
        # Generate mask
        mask = torch.rand(num_edges, device=edge_index.device) > drop_prob
        
        # Ensure at least one edge
        if mask.sum() == 0:
            mask[edge_importance.argmax()] = True
        
        edge_index_new = edge_index[:, mask]
        edge_attr_new = edge_attr[mask] if edge_attr is not None else None
        
        return edge_index_new, edge_attr_new
    
    def apply(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        methods: Optional[List[str]] = None,
        p: float = 0.2
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Apply a sequence of augmentations.
        
        Args:
            x: Node features [N, D]
            edge_index: Edge indices [2, E]
            edge_attr: Edge attributes [E, D]
            methods: List of augmentation methods
            p: Augmentation probability/ratio
            
        Returns:
            Tuple of augmented (x, edge_index, edge_attr)
        """
        if methods is None:
            methods = ['edge_dropout', 'feature_masking']
        
        for method in methods:
            if method == 'edge_dropout':
                edge_index, edge_attr = self.edge_dropout(edge_index, edge_attr, p=p)
            elif method == 'node_dropout':
                x, edge_index, edge_attr = self.node_dropout(x, edge_index, edge_attr, p=p)
            elif method == 'feature_masking':
                x = self.feature_masking(x, p=p)
            elif method == 'edge_attr_masking':
                edge_attr = self.edge_attr_masking(edge_attr, p=p)
            elif method == 'adaptive_edge_dropout':
                edge_index, edge_attr = self.adaptive_edge_dropout(edge_index, edge_attr, p=p)
        
        return x, edge_index, edge_attr


# =============================================================================
# Graph Construction
# =============================================================================

class EthereumGraphBuilder:
    """
    Construct static and dynamic graph representations from Ethereum transactions.
    
    Implements dual-perspective graph construction aligned with paper methodology.
    """
    
    def __init__(
        self,
        num_time_steps: int = 10,
        max_nodes: int = 5000,
        max_edges: int = 50000,
        remove_self_loops: bool = True,
        add_reverse_edges: bool = False
    ):
        """
        Initialize graph builder.
        
        Args:
            num_time_steps: Number of temporal slices (paper: 10)
            max_nodes: Maximum nodes per subgraph
            max_edges: Maximum edges per subgraph
            remove_self_loops: Whether to remove self-loops
            add_reverse_edges: Whether to add reverse edges for undirected graph
        """
        self.num_time_steps = num_time_steps
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.remove_self_loops = remove_self_loops
        self.add_reverse_edges = add_reverse_edges
        
        self.node_feature_extractor = NodeFeatureExtractor(normalize=False)
        self.edge_feature_extractor = EdgeFeatureExtractor()
    
    def build_static_graph(
        self,
        transactions: List[TransactionRecord],
        target_address: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
        """
        Build static graph aggregating all transactions.
        
        Args:
            transactions: List of transaction records
            target_address: Address of the target node
            
        Returns:
            Tuple of (x, edge_index, edge_attr, node_map)
        """
        if not transactions:
            # Return empty graph
            return (
                torch.zeros((1, NODE_FEATURE_DIM), dtype=torch.float32),
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32),
                {target_address: 0}
            )
        
        # Build node set (target address always first)
        nodes = {target_address}
        for tx in transactions:
            nodes.add(tx.from_address)
            nodes.add(tx.to_address)
        
        # Create node mapping with target at index 0
        nodes.discard(target_address)
        node_list = [target_address] + sorted(nodes)[:self.max_nodes - 1]
        node_map = {addr: idx for idx, addr in enumerate(node_list)}
        
        # Build transaction lookup per node
        node_transactions = defaultdict(list)
        for tx in transactions:
            if tx.from_address in node_map:
                node_transactions[tx.from_address].append(tx)
            if tx.to_address in node_map:
                node_transactions[tx.to_address].append(tx)
        
        # Extract node features
        x = np.zeros((len(node_map), NODE_FEATURE_DIM), dtype=np.float32)
        for addr, idx in node_map.items():
            txs = node_transactions.get(addr, [])
            if txs:
                x[idx] = self.node_feature_extractor.extract_features(addr, txs)
        
        # Time range for edge feature normalization
        time_min = min(tx.timestamp for tx in transactions)
        time_max = max(tx.timestamp for tx in transactions)
        
        # Build edges (aggregate multiple transactions between same pair)
        edge_dict = defaultdict(list)
        for tx in transactions:
            src = node_map.get(tx.from_address)
            dst = node_map.get(tx.to_address)
            if src is not None and dst is not None:
                if self.remove_self_loops and src == dst:
                    continue
                edge_dict[(src, dst)].append(tx)
        
        # Create edge index and aggregate edge features
        edge_list = []
        edge_attrs = []
        
        for (src, dst), txs in edge_dict.items():
            edge_list.append([src, dst])
            
            # Aggregate edge features (mean over transactions)
            tx_features = [self.edge_feature_extractor.extract_features(tx, time_min, time_max) for tx in txs]
            edge_attr = np.mean(tx_features, axis=0)
            edge_attrs.append(edge_attr)
            
            if self.add_reverse_edges:
                edge_list.append([dst, src])
                edge_attrs.append(edge_attr)
        
        # Limit edges
        if len(edge_list) > self.max_edges:
            indices = np.random.choice(len(edge_list), self.max_edges, replace=False)
            edge_list = [edge_list[i] for i in indices]
            edge_attrs = [edge_attrs[i] for i in indices]
        
        # Convert to tensors
        x = torch.tensor(x, dtype=torch.float32)
        
        if edge_list:
            edge_index = torch.tensor(edge_list, dtype=torch.long).t()
            edge_attr = torch.tensor(np.array(edge_attrs), dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32)
        
        return x, edge_index, edge_attr, node_map
    
    def build_dynamic_graph(
        self,
        transactions: List[TransactionRecord],
        target_address: str
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], Dict[str, int]]:
        """
        Build dynamic graph with temporal slices.
        
        Args:
            transactions: List of transaction records
            target_address: Address of the target node
            
        Returns:
            Tuple of (x_seq, edge_index_seq, edge_attr_seq, node_map)
        """
        if not transactions:
            # Return empty dynamic graph
            empty_x = torch.zeros((1, NODE_FEATURE_DIM), dtype=torch.float32)
            empty_edge_index = torch.zeros((2, 0), dtype=torch.long)
            empty_edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32)
            return (
                [empty_x] * self.num_time_steps,
                [empty_edge_index] * self.num_time_steps,
                [empty_edge_attr] * self.num_time_steps,
                {target_address: 0}
            )
        
        # Sort transactions by timestamp
        transactions = sorted(transactions, key=lambda tx: tx.timestamp)
        
        # Partition into time slices
        time_min = transactions[0].timestamp
        time_max = transactions[-1].timestamp
        time_range = max(time_max - time_min, 1)
        
        time_slices = [[] for _ in range(self.num_time_steps)]
        for tx in transactions:
            slice_idx = min(
                int((tx.timestamp - time_min) / time_range * self.num_time_steps),
                self.num_time_steps - 1
            )
            time_slices[slice_idx].append(tx)
        
        # Build global node set across all time steps
        nodes = {target_address}
        for tx in transactions:
            nodes.add(tx.from_address)
            nodes.add(tx.to_address)
        
        nodes.discard(target_address)
        node_list = [target_address] + sorted(nodes)[:self.max_nodes - 1]
        node_map = {addr: idx for idx, addr in enumerate(node_list)}
        num_nodes = len(node_map)
        
        # Build node features from all transactions
        node_transactions = defaultdict(list)
        for tx in transactions:
            if tx.from_address in node_map:
                node_transactions[tx.from_address].append(tx)
            if tx.to_address in node_map:
                node_transactions[tx.to_address].append(tx)
        
        x_base = np.zeros((num_nodes, NODE_FEATURE_DIM), dtype=np.float32)
        for addr, idx in node_map.items():
            txs = node_transactions.get(addr, [])
            if txs:
                x_base[idx] = self.node_feature_extractor.extract_features(addr, txs)
        
        x_base = torch.tensor(x_base, dtype=torch.float32)
        
        # Build graph for each time slice
        x_seq = []
        edge_index_seq = []
        edge_attr_seq = []
        
        for t, slice_txs in enumerate(time_slices):
            if not slice_txs:
                # Empty slice
                x_seq.append(x_base.clone())
                edge_index_seq.append(torch.zeros((2, 0), dtype=torch.long))
                edge_attr_seq.append(torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32))
                continue
            
            # Compute slice time range
            slice_time_min = min(tx.timestamp for tx in slice_txs)
            slice_time_max = max(tx.timestamp for tx in slice_txs)
            
            # Build edges for this slice
            edge_dict = defaultdict(list)
            for tx in slice_txs:
                src = node_map.get(tx.from_address)
                dst = node_map.get(tx.to_address)
                if src is not None and dst is not None:
                    if self.remove_self_loops and src == dst:
                        continue
                    edge_dict[(src, dst)].append(tx)
            
            edge_list = []
            edge_attrs = []
            
            for (src, dst), txs in edge_dict.items():
                edge_list.append([src, dst])
                tx_features = [
                    self.edge_feature_extractor.extract_features(tx, slice_time_min, slice_time_max) 
                    for tx in txs
                ]
                edge_attr = np.mean(tx_features, axis=0)
                edge_attrs.append(edge_attr)
                
                if self.add_reverse_edges:
                    edge_list.append([dst, src])
                    edge_attrs.append(edge_attr)
            
            x_seq.append(x_base.clone())
            
            if edge_list:
                edge_index_seq.append(torch.tensor(edge_list, dtype=torch.long).t())
                edge_attr_seq.append(torch.tensor(np.array(edge_attrs), dtype=torch.float32))
            else:
                edge_index_seq.append(torch.zeros((2, 0), dtype=torch.long))
                edge_attr_seq.append(torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32))
        
        return x_seq, edge_index_seq, edge_attr_seq, node_map


# =============================================================================
# Dataset Implementation
# =============================================================================

class ETHAUDataset(Dataset):
    """
    PyTorch Dataset for ETHAU framework.
    
    Handles loading, preprocessing, and serving of Ethereum transaction graphs
    for account de-anonymization with dual-perspective representations.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        num_time_steps: int = 10,
        hop: int = 2,
        max_neighbors: int = 20,
        use_augmentation: bool = False,
        augmentation_methods: Optional[List[str]] = None,
        augmentation_ratio: float = 0.2,
        cache_graphs: bool = True,
        seed: int = 42
    ):
        """
        Initialize ETHAU dataset.
        
        Args:
            data_root: Root directory containing data
            split: Data split ('train', 'val', 'test')
            num_time_steps: Number of temporal slices
            hop: K-hop neighborhood size
            max_neighbors: Maximum neighbors per node
            use_augmentation: Enable graph augmentation
            augmentation_methods: List of augmentation methods
            augmentation_ratio: Augmentation probability
            cache_graphs: Cache processed graphs
            seed: Random seed
        """
        self.data_root = Path(data_root)
        self.split = split
        self.num_time_steps = num_time_steps
        self.hop = hop
        self.max_neighbors = max_neighbors
        self.use_augmentation = use_augmentation and split == 'train'
        self.augmentation_methods = augmentation_methods or ['edge_dropout', 'feature_masking']
        self.augmentation_ratio = augmentation_ratio
        self.cache_graphs = cache_graphs
        self.seed = seed
        
        # Initialize components
        self.graph_builder = EthereumGraphBuilder(
            num_time_steps=num_time_steps,
            remove_self_loops=True
        )
        self.augmentor = GraphAugmentation(seed=seed)
        
        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Load data
        self._load_data()
        
        # Graph cache
        self._cache = {} if cache_graphs else None
        
        logger.info(f"Initialized ETHAU dataset: split={split}, samples={len(self)}")
    
    def _load_data(self):
        """Load and prepare dataset."""
        # Load labels
        label_file = self.data_root / 'labels.csv'
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")
        
        labels_df = pd.read_csv(label_file)
        
        # Map labels to integers
        labels_df['label_id'] = labels_df['label'].map(
            lambda x: ACCOUNT_TYPE_MAP.get(x.lower().strip(), -1)
        )
        labels_df = labels_df[labels_df['label_id'] >= 0]
        
        # Load split indices
        split_file = self.data_root / 'splits' / f'{self.split}_indices.npy'
        if split_file.exists():
            indices = np.load(split_file)
            self.samples = labels_df.iloc[indices].reset_index(drop=True)
        else:
            # Create stratified split
            self._create_splits(labels_df)
            indices = np.load(split_file)
            self.samples = labels_df.iloc[indices].reset_index(drop=True)
        
        # Load transaction data paths
        self.tx_dir = self.data_root / 'transactions'
        if not self.tx_dir.exists():
            raise FileNotFoundError(f"Transaction directory not found: {self.tx_dir}")
        
        # Compute class weights for balanced sampling
        label_counts = self.samples['label_id'].value_counts()
        self.class_weights = {
            label: 1.0 / count for label, count in label_counts.items()
        }
        self.sample_weights = [
            self.class_weights[row['label_id']] 
            for _, row in self.samples.iterrows()
        ]
    
    def _create_splits(self, labels_df: pd.DataFrame):
        """Create stratified train/val/test splits."""
        split_dir = self.data_root / 'splits'
        split_dir.mkdir(exist_ok=True)
        
        indices = np.arange(len(labels_df))
        labels = labels_df['label_id'].values
        
        # Stratified split: 70% train, 15% val, 15% test
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=self.seed)
        
        # First split: 90% train+val, 10% test
        train_val_idx, test_idx = next(skf.split(indices, labels))
        
        # Second split: ~78% train, ~22% val from train_val
        skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        train_idx, val_idx = next(skf2.split(train_val_idx, labels[train_val_idx]))
        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]
        
        # Save splits
        np.save(split_dir / 'train_indices.npy', train_idx)
        np.save(split_dir / 'val_indices.npy', val_idx)
        np.save(split_dir / 'test_indices.npy', test_idx)
        
        logger.info(f"Created splits: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    
    def _load_transactions(self, address: str) -> List[TransactionRecord]:
        """Load transactions for an address."""
        tx_file = self.tx_dir / f'{address}.csv'
        
        if not tx_file.exists():
            logger.warning(f"Transaction file not found: {tx_file}")
            return []
        
        try:
            df = pd.read_csv(tx_file)
            transactions = [TransactionRecord.from_dict(row) for _, row in df.iterrows()]
            return transactions
        except Exception as e:
            logger.error(f"Error loading transactions for {address}: {e}")
            return []
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a sample from the dataset.
        
        Returns:
            Dictionary containing:
                - static_x: Static graph node features [N, 64]
                - static_edge_index: Static graph edges [2, E]
                - static_edge_attr: Static graph edge features [E, 16]
                - dynamic_x: List of node features per time step
                - dynamic_edge_index: List of edge indices per time step
                - dynamic_edge_attr: List of edge features per time step
                - label: Account type label
                - address: Account address
        """
        # Check cache
        if self._cache is not None and idx in self._cache:
            data = self._cache[idx]
        else:
            # Load sample
            row = self.samples.iloc[idx]
            address = row['address']
            label = row['label_id']
            
            # Load transactions
            transactions = self._load_transactions(address)
            
            # Build static graph
            static_x, static_edge_index, static_edge_attr, node_map = \
                self.graph_builder.build_static_graph(transactions, address)
            
            # Build dynamic graph
            dynamic_x, dynamic_edge_index, dynamic_edge_attr, _ = \
                self.graph_builder.build_dynamic_graph(transactions, address)
            
            data = {
                'static_x': static_x,
                'static_edge_index': static_edge_index,
                'static_edge_attr': static_edge_attr,
                'dynamic_x': dynamic_x,
                'dynamic_edge_index': dynamic_edge_index,
                'dynamic_edge_attr': dynamic_edge_attr,
                'label': torch.tensor(label, dtype=torch.long),
                'address': address,
                'target_node_idx': 0  # Target is always first node
            }
            
            # Cache if enabled
            if self._cache is not None:
                self._cache[idx] = data
        
        # Apply augmentation for training
        if self.use_augmentation:
            data = self._apply_augmentation(data)
        
        return data
    
    def _apply_augmentation(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply graph augmentation for contrastive learning."""
        # Augment static graph
        aug_static_x, aug_static_edge_index, aug_static_edge_attr = self.augmentor.apply(
            data['static_x'].clone(),
            data['static_edge_index'].clone(),
            data['static_edge_attr'].clone() if data['static_edge_attr'] is not None else None,
            methods=self.augmentation_methods,
            p=self.augmentation_ratio
        )
        
        # Augment dynamic graph
        aug_dynamic_x = []
        aug_dynamic_edge_index = []
        aug_dynamic_edge_attr = []
        
        for t in range(self.num_time_steps):
            x_t, ei_t, ea_t = self.augmentor.apply(
                data['dynamic_x'][t].clone(),
                data['dynamic_edge_index'][t].clone(),
                data['dynamic_edge_attr'][t].clone() if data['dynamic_edge_attr'][t] is not None else None,
                methods=self.augmentation_methods,
                p=self.augmentation_ratio
            )
            aug_dynamic_x.append(x_t)
            aug_dynamic_edge_index.append(ei_t)
            aug_dynamic_edge_attr.append(ea_t)
        
        # Add augmented views to data
        data['aug_static_x'] = aug_static_x
        data['aug_static_edge_index'] = aug_static_edge_index
        data['aug_static_edge_attr'] = aug_static_edge_attr
        data['aug_dynamic_x'] = aug_dynamic_x
        data['aug_dynamic_edge_index'] = aug_dynamic_edge_index
        data['aug_dynamic_edge_attr'] = aug_dynamic_edge_attr
        
        return data
    
    @property
    def num_classes(self) -> int:
        return len(ACCOUNT_TYPE_MAP)
    
    @property
    def num_node_features(self) -> int:
        return NODE_FEATURE_DIM
    
    @property
    def num_edge_features(self) -> int:
        return EDGE_FEATURE_DIM
    
    def get_sampler(self) -> WeightedRandomSampler:
        """Get weighted sampler for balanced training."""
        return WeightedRandomSampler(
            weights=self.sample_weights,
            num_samples=len(self),
            replacement=True
        )


# =============================================================================
# Collate Functions
# =============================================================================

def collate_ethau(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for ETHAU batches.
    
    Handles variable-size graphs and temporal sequences.
    
    Args:
        batch: List of sample dictionaries
        
    Returns:
        Batched dictionary with graph data
    """
    batch_size = len(batch)
    has_augmentation = 'aug_static_x' in batch[0]
    
    # Batch static graphs
    static_data = _batch_graphs(
        [b['static_x'] for b in batch],
        [b['static_edge_index'] for b in batch],
        [b['static_edge_attr'] for b in batch]
    )
    
    # Batch dynamic graphs (per time step)
    num_time_steps = len(batch[0]['dynamic_x'])
    dynamic_data = {
        'x': [],
        'edge_index': [],
        'edge_attr': [],
        'batch': []
    }
    
    for t in range(num_time_steps):
        t_data = _batch_graphs(
            [b['dynamic_x'][t] for b in batch],
            [b['dynamic_edge_index'][t] for b in batch],
            [b['dynamic_edge_attr'][t] for b in batch]
        )
        dynamic_data['x'].append(t_data['x'])
        dynamic_data['edge_index'].append(t_data['edge_index'])
        dynamic_data['edge_attr'].append(t_data['edge_attr'])
        dynamic_data['batch'].append(t_data['batch'])
    
    # Batch labels
    labels = torch.stack([b['label'] for b in batch])
    
    # Batch target node indices (with offset)
    target_indices = []
    offset = 0
    for b in batch:
        target_indices.append(b['target_node_idx'] + offset)
        offset += b['static_x'].size(0)
    target_indices = torch.tensor(target_indices, dtype=torch.long)
    
    result = {
        'static': static_data,
        'dynamic': dynamic_data,
        'labels': labels,
        'target_indices': target_indices,
        'batch_size': batch_size
    }
    
    # Handle augmented data if present
    if has_augmentation:
        aug_static_data = _batch_graphs(
            [b['aug_static_x'] for b in batch],
            [b['aug_static_edge_index'] for b in batch],
            [b['aug_static_edge_attr'] for b in batch]
        )
        
        aug_dynamic_data = {
            'x': [],
            'edge_index': [],
            'edge_attr': [],
            'batch': []
        }
        
        for t in range(num_time_steps):
            t_data = _batch_graphs(
                [b['aug_dynamic_x'][t] for b in batch],
                [b['aug_dynamic_edge_index'][t] for b in batch],
                [b['aug_dynamic_edge_attr'][t] for b in batch]
            )
            aug_dynamic_data['x'].append(t_data['x'])
            aug_dynamic_data['edge_index'].append(t_data['edge_index'])
            aug_dynamic_data['edge_attr'].append(t_data['edge_attr'])
            aug_dynamic_data['batch'].append(t_data['batch'])
        
        result['aug_static'] = aug_static_data
        result['aug_dynamic'] = aug_dynamic_data
    
    return result


def _batch_graphs(
    x_list: List[torch.Tensor],
    edge_index_list: List[torch.Tensor],
    edge_attr_list: List[Optional[torch.Tensor]]
) -> Dict[str, torch.Tensor]:
    """
    Batch a list of graphs into a single disconnected graph.
    
    Args:
        x_list: List of node feature tensors
        edge_index_list: List of edge index tensors
        edge_attr_list: List of edge attribute tensors
        
    Returns:
        Dictionary with batched x, edge_index, edge_attr, batch
    """
    # Handle empty graphs
    x_list = [x if x.numel() > 0 else torch.zeros((1, x.size(-1) if x.dim() > 1 else NODE_FEATURE_DIM)) for x in x_list]
    
    # Compute node offsets
    num_nodes_list = [x.size(0) for x in x_list]
    cumsum = [0] + list(np.cumsum(num_nodes_list))
    
    # Concatenate node features
    x = torch.cat(x_list, dim=0)
    
    # Offset and concatenate edge indices
    edge_indices = []
    for i, edge_index in enumerate(edge_index_list):
        if edge_index.numel() > 0:
            edge_indices.append(edge_index + cumsum[i])
    
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    # Concatenate edge attributes
    edge_attrs = [ea for ea in edge_attr_list if ea is not None and ea.numel() > 0]
    if edge_attrs:
        edge_attr = torch.cat(edge_attrs, dim=0)
    else:
        edge_attr = torch.zeros((edge_index.size(1), EDGE_FEATURE_DIM), dtype=torch.float32)
    
    # Create batch assignment
    batch = torch.cat([
        torch.full((n,), i, dtype=torch.long) for i, n in enumerate(num_nodes_list)
    ])
    
    return {
        'x': x,
        'edge_index': edge_index,
        'edge_attr': edge_attr,
        'batch': batch
    }


# =============================================================================
# Data Module Factory
# =============================================================================

def create_dataloaders(
    data_root: str,
    batch_size: int = 32,
    num_workers: int = 4,
    num_time_steps: int = 10,
    use_augmentation: bool = True,
    augmentation_ratio: float = 0.2,
    pin_memory: bool = True,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data_root: Root directory containing data
        batch_size: Batch size
        num_workers: Number of data loading workers
        num_time_steps: Number of temporal slices
        use_augmentation: Enable augmentation for training
        augmentation_ratio: Augmentation probability
        pin_memory: Pin memory for faster GPU transfer
        seed: Random seed
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = ETHAUDataset(
        data_root=data_root,
        split='train',
        num_time_steps=num_time_steps,
        use_augmentation=use_augmentation,
        augmentation_ratio=augmentation_ratio,
        seed=seed
    )
    
    val_dataset = ETHAUDataset(
        data_root=data_root,
        split='val',
        num_time_steps=num_time_steps,
        use_augmentation=False,
        seed=seed
    )
    
    test_dataset = ETHAUDataset(
        data_root=data_root,
        split='test',
        num_time_steps=num_time_steps,
        use_augmentation=False,
        seed=seed
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_dataset.get_sampler(),
        num_workers=num_workers,
        collate_fn=collate_ethau,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_ethau,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_ethau,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, test_loader


# =============================================================================
# Module Test
# =============================================================================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Test feature extraction
    print("Testing NodeFeatureExtractor...")
    extractor = NodeFeatureExtractor()
    
    # Create dummy transaction
    dummy_tx = TransactionRecord(
        tx_hash="0x123",
        block_number=1000000,
        timestamp=1609459200,
        from_address="0xabc",
        to_address="0xdef",
        value=1.5,
        gas_price=50.0,
        gas_used=21000,
        gas_limit=21000,
        is_contract_creation=False,
        is_contract_call=False,
        input_data_length=0,
        nonce=5,
        tx_index=10
    )
    
    features = extractor.extract_features("0xabc", [dummy_tx])
    print(f"Node features shape: {features.shape}")
    assert features.shape == (NODE_FEATURE_DIM,), f"Expected {NODE_FEATURE_DIM} features"
    
    # Test edge feature extraction
    print("\nTesting EdgeFeatureExtractor...")
    edge_features = EdgeFeatureExtractor.extract_features(dummy_tx, 1609459200, 1609459200)
    print(f"Edge features shape: {edge_features.shape}")
    assert edge_features.shape == (EDGE_FEATURE_DIM,), f"Expected {EDGE_FEATURE_DIM} features"
    
    # Test graph augmentation
    print("\nTesting GraphAugmentation...")
    augmentor = GraphAugmentation(seed=42)
    
    x = torch.randn(10, NODE_FEATURE_DIM)
    edge_index = torch.randint(0, 10, (2, 20))
    edge_attr = torch.randn(20, EDGE_FEATURE_DIM)
    
    x_aug, ei_aug, ea_aug = augmentor.apply(x, edge_index, edge_attr)
    print(f"Original nodes: {x.size(0)}, Augmented nodes: {x_aug.size(0)}")
    print(f"Original edges: {edge_index.size(1)}, Augmented edges: {ei_aug.size(1)}")
    
    print("\n✓ All tests passed!")