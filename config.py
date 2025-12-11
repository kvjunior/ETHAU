#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration module for ETHAU framework.

ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

This module provides comprehensive configuration management for all hyperparameters,
architectural choices, and experimental settings. Designed for reproducibility and
alignment with IEEE TIFS submission standards.

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)
"""

import os
import sys
import yaml
import json
import argparse
import datetime
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path

# Framework version for reproducibility tracking
__version__ = "1.0.0"


def setup_logging(log_dir: str, experiment_name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Configure logging for experiment tracking.
    
    Args:
        log_dir: Directory for log files
        experiment_name: Name of the current experiment
        level: Logging level
        
    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"{experiment_name}.log")
    
    # Create formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    
    # Configure root logger
    logger = logging.getLogger('ETHAU')
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    
    # Dataset paths
    data_root: str = "./data"
    raw_data_path: str = "./data/raw"
    processed_data_path: str = "./data/processed"
    label_path: str = "./data/labels"
    
    # Dataset specifications (aligned with paper: XBlock platform data)
    dataset_name: str = "xblock_ethereum"
    time_range_start: str = "2015-08-07"  # Paper specification
    time_range_end: str = "2024-02-18"    # Paper specification
    
    # Account type labels (6 classes as per paper)
    account_types: Tuple[str, ...] = (
        "exchange",
        "ico-wallet", 
        "mining",
        "phish-hack",
        "defi",
        "bridge"
    )
    num_classes: int = 6
    
    # Graph construction parameters
    hop: int = 2                          # K-hop neighborhood
    max_neighbors: int = 20               # Maximum neighbors per node
    edge_sampling_strategy: str = "averVolume"  # Options: averVolume, Times, Volume
    
    # Temporal graph parameters (aligned with paper: 10 time slices)
    num_time_steps: int = 10
    time_slice_strategy: str = "equal_interval"  # Options: equal_interval, equal_transactions
    
    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Preprocessing options
    normalize_features: bool = True
    remove_self_loops: bool = True
    add_reverse_edges: bool = False  # For undirected graph construction
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        assert abs(self.train_ratio + self.val_ratio + self.test_ratio - 1.0) < 1e-6, \
            "Data split ratios must sum to 1.0"
        assert self.num_classes == len(self.account_types), \
            "Number of classes must match account types"


@dataclass
class StaticEncoderConfig:
    """Configuration for Static Graph Encoder (Enhanced GAT with Bayesian layers)."""
    
    # Architecture parameters (aligned with paper specifications)
    hidden_dim: int = 128
    num_layers: int = 3
    num_heads: int = 8                    # Paper: 8 attention heads
    
    # Input/output dimensions
    input_dim: int = 64                   # Node feature dimension
    edge_dim: int = 16                    # Edge feature dimension
    output_dim: int = 128                 # Output embedding dimension
    
    # Attention parameters
    attention_dropout: float = 0.1
    use_edge_features: bool = True        # Enhanced GAT with edge features
    concat_heads: bool = True
    
    # Bayesian layer parameters (aligned with paper: scale mixture priors)
    use_bayesian: bool = True
    prior_pi: float = 0.5                 # π = 0.5
    prior_sigma1: float = 1.0             # σ₁ = 1.0
    prior_sigma2: float = 0.1             # σ₂ = 0.1
    
    # Regularization
    dropout: float = 0.1
    layer_norm: bool = True
    residual_connections: bool = True


@dataclass
class DynamicEncoderConfig:
    """Configuration for Dynamic Graph Encoder (TemporalGNN with GRU)."""
    
    # Intra-slice processing (GCN for each time slice)
    intra_hidden_dim: int = 128
    intra_num_layers: int = 2
    intra_aggregation: str = "mean"       # Options: mean, max, sum
    
    # Inter-slice processing (GRU for temporal dependencies)
    gru_hidden_dim: int = 128             # Paper: 128 hidden units
    gru_num_layers: int = 1
    gru_bidirectional: bool = False
    
    # Output parameters
    output_dim: int = 128
    
    # Regularization
    dropout: float = 0.1
    layer_norm: bool = True


@dataclass
class FusionConfig:
    """Configuration for Cross-Attention Fusion Module."""
    
    # Fusion type
    fusion_type: str = "cross_attention"  # Options: cross_attention, concat, gated
    
    # Cross-attention parameters (aligned with paper)
    num_heads: int = 8                    # Paper: 8 attention heads
    hidden_dim: int = 128
    attention_dropout: float = 0.1
    
    # Bidirectional cross-attention
    bidirectional: bool = True            # Paper: bidirectional information exchange
    
    # Gated information flow
    use_gating: bool = True               # Paper: gated information flow
    gate_activation: str = "sigmoid"
    
    # Output projection
    output_dim: int = 128
    use_layer_norm: bool = True


@dataclass
class CalibrationConfig:
    """Configuration for Adaptive Calibration Ensemble."""
    
    # Calibration methods (paper: 6 methods)
    methods: Tuple[str, ...] = (
        "temperature_scaling",
        "vector_scaling",
        "matrix_scaling",
        "beta_calibration",
        "histogram_binning",
        "isotonic_regression"
    )
    
    # Ensemble parameters
    ensemble_strategy: str = "adaptive"   # Options: adaptive, uniform, learned
    
    # Temperature scaling initial value
    initial_temperature: float = 1.5
    
    # Histogram binning parameters
    num_bins: int = 15
    
    # Validation set ratio for calibration fitting
    calibration_val_ratio: float = 0.2
    
    # Target ECE (paper: reduced from 0.1104 to 0.0242)
    target_ece: float = 0.03


@dataclass
class UncertaintyConfig:
    """Configuration for Uncertainty Quantification."""
    
    # Monte Carlo Dropout parameters (paper: 30 samples)
    mc_samples: int = 30
    mc_dropout_rate: float = 0.1
    
    # Uncertainty decomposition
    compute_epistemic: bool = True
    compute_aleatoric: bool = True
    
    # Selective prediction thresholds (paper: threshold 0.025 -> 61.37% coverage)
    uncertainty_thresholds: Tuple[float, ...] = (0.01, 0.025, 0.05, 0.075, 0.1)
    default_threshold: float = 0.025
    
    # Correlation analysis
    compute_error_correlation: bool = True  # Paper: Pearson correlation 0.745


@dataclass
class ContrastiveConfig:
    """Configuration for Contrastive Learning Module."""
    
    # Enable contrastive learning
    enabled: bool = True
    
    # Temperature parameter (paper: τ = 0.07)
    temperature: float = 0.07
    
    # Contrastive loss weight (paper: λ_contrast = 0.1)
    loss_weight: float = 0.1
    
    # Augmentation strategies
    augmentations: Tuple[str, ...] = (
        "node_dropout",
        "edge_dropout",
        "feature_masking"
    )
    aug_ratio: float = 0.2
    
    # Negative sampling
    num_negatives: int = 256
    hard_negative_ratio: float = 0.3


@dataclass
class TrainingConfig:
    """Configuration for training procedure."""
    
    # Basic training parameters
    epochs: int = 200
    batch_size: int = 32                  # Paper: batch size 32 for inference
    accumulation_steps: int = 1           # Gradient accumulation
    
    # Optimizer parameters (paper: Adam, lr=0.001, weight_decay=5e-4)
    optimizer: str = "adam"
    learning_rate: float = 0.001
    weight_decay: float = 5e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    
    # Learning rate scheduler
    use_scheduler: bool = True
    scheduler_type: str = "cosine"        # Options: cosine, step, plateau
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    
    # Loss weights (aligned with paper)
    lambda_cls: float = 1.0               # Classification loss weight
    lambda_kl: float = 0.1                # KL divergence weight (paper: 0.1)
    lambda_contrast: float = 0.1          # Contrastive loss weight (paper: 0.1)
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 30
    min_delta: float = 1e-4
    
    # Gradient clipping
    clip_grad_norm: float = 1.0
    
    # Mixed precision training
    use_amp: bool = True
    
    # Checkpointing
    save_every: int = 10
    save_best_only: bool = True
    
    # Validation frequency
    val_every: int = 1


@dataclass
class SystemConfig:
    """Configuration for system and hardware settings."""
    
    # GPU configuration (aligned with user's server: 4x RTX 3090)
    gpu_ids: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    num_gpus: int = 4
    
    # Distributed training
    distributed: bool = True
    backend: str = "nccl"                 # Options: nccl, gloo
    
    # CPU configuration (aligned with user's server: 64-core)
    num_workers: int = 8                  # DataLoader workers per GPU
    pin_memory: bool = True
    
    # Memory configuration (aligned with user's server: 384GB RAM)
    max_memory_gb: float = 300.0          # Leave headroom for system
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = False               # Set False for reproducibility
    
    # Paths
    output_dir: str = "./output"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    cache_dir: str = "./cache"
    
    # Experiment tracking
    experiment_name: Optional[str] = None
    use_wandb: bool = False
    wandb_project: str = "ETHAU"
    use_tensorboard: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_every: int = 10                   # Log every N batches


@dataclass
class EvaluationConfig:
    """Configuration for evaluation and metrics."""
    
    # Metrics to compute
    metrics: Tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc_roc",
        "auc_pr",
        "ece",                            # Expected Calibration Error
        "mce"                             # Maximum Calibration Error
    )
    
    # Per-class evaluation (paper reports per-class F1)
    per_class_metrics: bool = True
    
    # Confidence intervals (paper: 95% CI)
    compute_confidence_intervals: bool = True
    confidence_level: float = 0.95
    bootstrap_samples: int = 1000
    
    # Statistical testing
    compute_significance: bool = True
    significance_level: float = 0.05
    bonferroni_correction: bool = True    # Paper mentions Bonferroni correction
    
    # Effect size (paper mentions Cohen's d)
    compute_effect_size: bool = True


@dataclass
class ETHAUConfig:
    """
    Master configuration class for ETHAU framework.
    
    Aggregates all sub-configurations and provides unified interface
    for configuration management, serialization, and validation.
    """
    
    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    static_encoder: StaticEncoderConfig = field(default_factory=StaticEncoderConfig)
    dynamic_encoder: DynamicEncoderConfig = field(default_factory=DynamicEncoderConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    contrastive: ContrastiveConfig = field(default_factory=ContrastiveConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    # Metadata
    version: str = __version__
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    
    def __post_init__(self):
        """Validate and finalize configuration."""
        self._validate()
        self._create_directories()
        self._setup_experiment_name()
    
    def _validate(self):
        """Validate configuration consistency."""
        # Ensure dimension consistency
        assert self.static_encoder.output_dim == self.dynamic_encoder.output_dim, \
            "Static and dynamic encoder output dimensions must match"
        assert self.fusion.hidden_dim == self.static_encoder.output_dim, \
            "Fusion hidden dimension must match encoder output dimension"
        
        # Validate GPU configuration
        if self.system.distributed and self.system.num_gpus < 2:
            self.system.distributed = False
            
        # Validate data splits
        total_ratio = self.data.train_ratio + self.data.val_ratio + self.data.test_ratio
        assert abs(total_ratio - 1.0) < 1e-6, "Data split ratios must sum to 1.0"
    
    def _create_directories(self):
        """Create necessary directories."""
        dirs = [
            self.system.output_dir,
            self.system.checkpoint_dir,
            self.system.log_dir,
            self.system.cache_dir,
            self.data.processed_data_path
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
    
    def _setup_experiment_name(self):
        """Generate experiment name if not provided."""
        if self.system.experiment_name is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.system.experiment_name = f"ETHAU_{timestamp}"
    
    def save(self, path: Optional[str] = None) -> str:
        """
        Save configuration to YAML file.
        
        Args:
            path: Optional path for config file
            
        Returns:
            Path to saved configuration file
        """
        if path is None:
            path = os.path.join(
                self.system.output_dir, 
                f"{self.system.experiment_name}_config.yaml"
            )
        
        config_dict = self.to_dict()
        
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        
        return path
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'version': self.version,
            'created_at': self.created_at,
            'data': asdict(self.data),
            'static_encoder': asdict(self.static_encoder),
            'dynamic_encoder': asdict(self.dynamic_encoder),
            'fusion': asdict(self.fusion),
            'calibration': asdict(self.calibration),
            'uncertainty': asdict(self.uncertainty),
            'contrastive': asdict(self.contrastive),
            'training': asdict(self.training),
            'system': asdict(self.system),
            'evaluation': asdict(self.evaluation)
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_yaml(cls, path: str) -> 'ETHAUConfig':
        """
        Load configuration from YAML file.
        
        Args:
            path: Path to YAML configuration file
            
        Returns:
            ETHAUConfig instance
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ETHAUConfig':
        """
        Create configuration from dictionary.
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            ETHAUConfig instance
        """
        # Handle nested dataclass conversion
        data = DataConfig(**config_dict.get('data', {}))
        static_encoder = StaticEncoderConfig(**config_dict.get('static_encoder', {}))
        dynamic_encoder = DynamicEncoderConfig(**config_dict.get('dynamic_encoder', {}))
        fusion = FusionConfig(**config_dict.get('fusion', {}))
        calibration = CalibrationConfig(**config_dict.get('calibration', {}))
        uncertainty = UncertaintyConfig(**config_dict.get('uncertainty', {}))
        contrastive = ContrastiveConfig(**config_dict.get('contrastive', {}))
        training = TrainingConfig(**config_dict.get('training', {}))
        system = SystemConfig(**config_dict.get('system', {}))
        evaluation = EvaluationConfig(**config_dict.get('evaluation', {}))
        
        return cls(
            data=data,
            static_encoder=static_encoder,
            dynamic_encoder=dynamic_encoder,
            fusion=fusion,
            calibration=calibration,
            uncertainty=uncertainty,
            contrastive=contrastive,
            training=training,
            system=system,
            evaluation=evaluation
        )
    
    def get_unified_loss_equation(self) -> str:
        """
        Return the unified loss function as LaTeX equation.
        
        This addresses Reviewer 3's request for the complete optimization formulation.
        """
        return (
            r"\mathcal{L}_{\text{total}} = "
            r"\mathcal{L}_{\text{cls}} + "
            rf"\lambda_{{\text{{KL}}}} \cdot \mathcal{{L}}_{{\text{{KL}}}} + "
            rf"\lambda_{{\text{{contrast}}}} \cdot \mathcal{{L}}_{{\text{{contrast}}}}"
            f"\n\nWith λ_KL = {self.training.lambda_kl}, λ_contrast = {self.training.lambda_contrast}"
        )
    
    def __str__(self) -> str:
        """String representation of configuration."""
        return f"ETHAUConfig(experiment={self.system.experiment_name}, version={self.version})"
    
    def __repr__(self) -> str:
        """Detailed representation of configuration."""
        return self.to_json()


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration file
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to YAML configuration file'
    )
    
    # Override common parameters
    parser.add_argument(
        '--experiment_name', type=str, default=None,
        help='Experiment name for logging'
    )
    parser.add_argument(
        '--data_root', type=str, default='./data',
        help='Root directory for datasets'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./output',
        help='Output directory for results'
    )
    
    # Training overrides
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size', type=int, default=None,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr', type=float, default=None,
        help='Learning rate'
    )
    
    # GPU configuration
    parser.add_argument(
        '--gpu_ids', type=int, nargs='+', default=None,
        help='GPU IDs to use for training'
    )
    parser.add_argument(
        '--distributed', action='store_true',
        help='Enable distributed training'
    )
    
    # Mode selection
    parser.add_argument(
        '--mode', type=str, default='train',
        choices=['train', 'eval', 'inference', 'calibrate'],
        help='Execution mode'
    )
    parser.add_argument(
        '--checkpoint', type=str, default=None,
        help='Path to checkpoint for evaluation/inference'
    )
    
    # Reproducibility
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )
    
    # Debugging
    parser.add_argument(
        '--debug', action='store_true',
        help='Enable debug mode with verbose logging'
    )
    
    return parser.parse_args()


def build_config(args: Optional[argparse.Namespace] = None) -> ETHAUConfig:
    """
    Build configuration from arguments and/or config file.
    
    Args:
        args: Parsed command line arguments
        
    Returns:
        Complete ETHAUConfig instance
    """
    if args is None:
        args = parse_args()
    
    # Load base configuration from file if provided
    if args.config is not None:
        config = ETHAUConfig.from_yaml(args.config)
    else:
        config = ETHAUConfig()
    
    # Apply command line overrides
    if args.experiment_name is not None:
        config.system.experiment_name = args.experiment_name
    if args.data_root is not None:
        config.data.data_root = args.data_root
    if args.output_dir is not None:
        config.system.output_dir = args.output_dir
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr
    if args.gpu_ids is not None:
        config.system.gpu_ids = args.gpu_ids
        config.system.num_gpus = len(args.gpu_ids)
    if args.distributed:
        config.system.distributed = True
    if args.seed is not None:
        config.system.seed = args.seed
    
    # Debug mode adjustments
    if hasattr(args, 'debug') and args.debug:
        config.system.log_level = "DEBUG"
        config.training.epochs = 2
        config.system.log_every = 1
    
    return config


def get_default_config() -> ETHAUConfig:
    """
    Get default configuration instance.
    
    Returns:
        ETHAUConfig with default values aligned to paper specifications
    """
    return ETHAUConfig()


# Module-level convenience functions
def load_config(path: str) -> ETHAUConfig:
    """Load configuration from file."""
    return ETHAUConfig.from_yaml(path)


def save_config(config: ETHAUConfig, path: str) -> str:
    """Save configuration to file."""
    return config.save(path)


if __name__ == "__main__":
    # Example usage and validation
    config = build_config()
    
    # Save configuration
    config_path = config.save()
    print(f"Configuration saved to: {config_path}")
    
    # Print unified loss equation (for paper)
    print("\nUnified Loss Function (for Section III):")
    print(config.get_unified_loss_equation())
    
    # Print summary
    print(f"\nConfiguration Summary:")
    print(f"  Experiment: {config.system.experiment_name}")
    print(f"  GPUs: {config.system.gpu_ids}")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Batch Size: {config.training.batch_size}")
    print(f"  Learning Rate: {config.training.learning_rate}")
    print(f"  λ_KL: {config.training.lambda_kl}")
    print(f"  λ_contrast: {config.training.lambda_contrast}")
    print(f"  MC Samples: {config.uncertainty.mc_samples}")
    print(f"  Calibration Methods: {len(config.calibration.methods)}")