#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

Utility Module

This module provides:
- Reproducibility utilities (seeding, deterministic settings)
- Logging configuration with distributed training support
- Publication-quality visualization (IEEE TIFS standards)
- Statistical analysis utilities (significance testing, effect sizes)
- Experiment management and result aggregation
- LaTeX table generation for paper submission
- Checkpoint and model utilities

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)
"""

import os
import sys
import json
import yaml
import random
import logging
import hashlib
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np
import torch
from scipy import stats

# Optional imports with graceful fallback
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None

try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False


# =============================================================================
# Constants
# =============================================================================

# Account type names (aligned with data_processor.py)
ACCOUNT_TYPE_NAMES = {
    0: 'Exchange',
    1: 'ICO-Wallet',
    2: 'Mining',
    3: 'Phish-Hack',
    4: 'DeFi',
    5: 'Bridge'
}

# IEEE TIFS publication standards
PUBLICATION_SETTINGS = {
    'font_family': 'Times New Roman',
    'font_size': 10,
    'title_size': 12,
    'label_size': 10,
    'tick_size': 9,
    'legend_size': 9,
    'dpi': 300,
    'figure_width_single': 3.5,  # inches (single column)
    'figure_width_double': 7.0,  # inches (double column)
    'figure_height': 2.5,        # inches
    'line_width': 1.0,
    'marker_size': 4,
}

# Color palette for consistent visualization
COLOR_PALETTE = {
    'primary': '#1f77b4',
    'secondary': '#ff7f0e',
    'tertiary': '#2ca02c',
    'quaternary': '#d62728',
    'quinary': '#9467bd',
    'senary': '#8c564b',
    'correct': '#2ecc71',
    'incorrect': '#e74c3c',
    'neutral': '#95a5a6',
}


# =============================================================================
# Reproducibility Utilities
# =============================================================================

def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility across all random sources.
    
    Args:
        seed: Random seed value
        deterministic: Enable deterministic algorithms (may impact performance)
        
    Note:
        For full reproducibility with CUDA, also set:
        CUBLAS_WORKSPACE_CONFIG=:4096:8
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Enable deterministic algorithms where available (PyTorch 1.8+)
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError:
                # Some operations don't have deterministic implementations
                pass
    else:
        torch.backends.cudnn.benchmark = True


def get_reproducibility_info() -> Dict[str, Any]:
    """
    Get system information for reproducibility documentation.
    
    Returns:
        Dictionary with version information and system details
    """
    info = {
        'python_version': sys.version,
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        'numpy_version': np.__version__,
        'timestamp': datetime.datetime.now().isoformat(),
    }
    
    if torch.cuda.is_available():
        info['gpu_count'] = torch.cuda.device_count()
        info['gpu_names'] = [
            torch.cuda.get_device_name(i) 
            for i in range(torch.cuda.device_count())
        ]
    
    return info


# =============================================================================
# Logging Configuration
# =============================================================================

class DistributedLogger:
    """
    Logger wrapper that handles distributed training scenarios.
    
    Only the main process logs to console and file to avoid
    duplicate messages in multi-GPU training.
    """
    
    def __init__(
        self,
        name: str,
        log_dir: Optional[str] = None,
        level: int = logging.INFO,
        is_main_process: bool = True
    ):
        """
        Initialize distributed logger.
        
        Args:
            name: Logger name
            log_dir: Directory for log files
            level: Logging level
            is_main_process: Whether this is the main process
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.is_main_process = is_main_process
        
        # Clear existing handlers
        self.logger.handlers = []
        
        if is_main_process:
            # Console handler
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_format = logging.Formatter(
                '%(asctime)s | %(levelname)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            console_handler.setFormatter(console_format)
            self.logger.addHandler(console_handler)
            
            # File handler
            if log_dir is not None:
                os.makedirs(log_dir, exist_ok=True)
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
                
                file_handler = logging.FileHandler(log_file)
                file_handler.setLevel(level)
                file_format = logging.Formatter(
                    '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )
                file_handler.setFormatter(file_format)
                self.logger.addHandler(file_handler)
        else:
            # Non-main processes: null handler
            self.logger.addHandler(logging.NullHandler())
    
    def info(self, msg: str) -> None:
        """Log info message."""
        self.logger.info(msg)
    
    def warning(self, msg: str) -> None:
        """Log warning message."""
        self.logger.warning(msg)
    
    def error(self, msg: str, exc_info: bool = False) -> None:
        """Log error message."""
        self.logger.error(msg, exc_info=exc_info)
    
    def debug(self, msg: str) -> None:
        """Log debug message."""
        self.logger.debug(msg)


def setup_logging(
    log_dir: str,
    experiment_name: str,
    level: int = logging.INFO,
    is_main_process: bool = True
) -> logging.Logger:
    """
    Set up logging configuration for ETHAU experiments.
    
    Args:
        log_dir: Directory for log files
        experiment_name: Name of the experiment
        level: Logging level
        is_main_process: Whether this is the main process
        
    Returns:
        Configured logger instance
    """
    logger = DistributedLogger(
        name=f'ETHAU.{experiment_name}',
        log_dir=log_dir,
        level=level,
        is_main_process=is_main_process
    )
    
    return logger.logger


# =============================================================================
# Checkpoint Utilities
# =============================================================================

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    path: str,
    scheduler: Optional[Any] = None,
    config: Optional[Any] = None,
    is_best: bool = False
) -> str:
    """
    Save comprehensive training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        metrics: Training metrics
        path: Save path
        scheduler: Learning rate scheduler (optional)
        config: Configuration object (optional)
        is_best: Whether this is the best model
        
    Returns:
        Path to saved checkpoint
    """
    # Handle DDP wrapped models
    model_state = (
        model.module.state_dict() 
        if hasattr(model, 'module') 
        else model.state_dict()
    )
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.datetime.now().isoformat(),
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if config is not None:
        if hasattr(config, 'to_dict'):
            checkpoint['config'] = config.to_dict()
        else:
            checkpoint['config'] = config
    
    # Create directory if needed
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    
    torch.save(checkpoint, path)
    
    # Save best model separately
    if is_best:
        best_path = path.replace('.pth', '_best.pth')
        torch.save(checkpoint, best_path)
    
    return path


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
    strict: bool = True
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        model: Model to load weights into
        path: Checkpoint path
        optimizer: Optimizer to restore state (optional)
        scheduler: Scheduler to restore state (optional)
        device: Device to map tensors to
        strict: Whether to strictly enforce state_dict keys
        
    Returns:
        Checkpoint dictionary with metadata
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    checkpoint = torch.load(path, map_location=device)
    
    # Handle DDP wrapped models
    if hasattr(model, 'module'):
        model.module.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    else:
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint


def get_model_summary(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Get model architecture summary.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts and layer information
    """
    # Handle DDP wrapped models
    base_model = model.module if hasattr(model, 'module') else model
    
    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    
    # Layer-wise parameter counts
    layer_params = {}
    for name, module in base_model.named_children():
        params = sum(p.numel() for p in module.parameters())
        layer_params[name] = params
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'layer_parameters': layer_params,
        'model_class': base_model.__class__.__name__,
    }


# =============================================================================
# Statistical Analysis Utilities
# =============================================================================

@dataclass
class StatisticalTestResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    effect_size_interpretation: Optional[str] = None
    significant: bool = False
    alpha: float = 0.05
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, str]:
    """
    Compute Cohen's d effect size with interpretation.
    
    d = (μ₁ - μ₂) / s_pooled
    
    Args:
        group1: First group data
        group2: Second group data
        
    Returns:
        Tuple of (effect_size, interpretation)
        
    Interpretation guidelines (Cohen, 1988):
        |d| < 0.2: negligible
        0.2 ≤ |d| < 0.5: small
        0.5 ≤ |d| < 0.8: medium
        |d| ≥ 0.8: large
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # Effect size
    d = (np.mean(group1) - np.mean(group2)) / (pooled_std + 1e-10)
    
    # Interpretation
    abs_d = abs(d)
    if abs_d < 0.2:
        interpretation = 'negligible'
    elif abs_d < 0.5:
        interpretation = 'small'
    elif abs_d < 0.8:
        interpretation = 'medium'
    else:
        interpretation = 'large'
    
    return d, interpretation


def mcnemar_test(
    correct1: np.ndarray,
    correct2: np.ndarray,
    alpha: float = 0.05
) -> StatisticalTestResult:
    """
    McNemar's test for comparing paired classifiers.
    
    Tests whether the disagreements between two classifiers
    are symmetric under the null hypothesis.
    
    Args:
        correct1: Binary correctness indicators for classifier 1
        correct2: Binary correctness indicators for classifier 2
        alpha: Significance level
        
    Returns:
        StatisticalTestResult object
    """
    # Contingency table
    b = np.sum((correct1 == 1) & (correct2 == 0))  # 1 correct, 2 wrong
    c = np.sum((correct1 == 0) & (correct2 == 1))  # 1 wrong, 2 correct
    
    # McNemar's test with continuity correction
    if b + c == 0:
        return StatisticalTestResult(
            test_name="McNemar's test",
            statistic=0.0,
            p_value=1.0,
            significant=False,
            alpha=alpha
        )
    
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)
    
    # Effect size (odds ratio)
    effect_size = b / c if c > 0 else float('inf')
    
    return StatisticalTestResult(
        test_name="McNemar's test",
        statistic=chi2,
        p_value=p_value,
        effect_size=effect_size,
        effect_size_interpretation=f"Odds ratio: {effect_size:.3f}",
        significant=p_value < alpha,
        alpha=alpha
    )


def wilcoxon_test(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05
) -> StatisticalTestResult:
    """
    Wilcoxon signed-rank test for paired samples.
    
    Non-parametric alternative to paired t-test.
    
    Args:
        group1: First group data
        group2: Second group data
        alpha: Significance level
        
    Returns:
        StatisticalTestResult object
    """
    statistic, p_value = stats.wilcoxon(group1, group2)
    
    # Effect size (rank-biserial correlation)
    n = len(group1)
    r = 1 - (2 * statistic) / (n * (n + 1))
    
    # Interpretation
    if abs(r) < 0.1:
        interpretation = 'negligible'
    elif abs(r) < 0.3:
        interpretation = 'small'
    elif abs(r) < 0.5:
        interpretation = 'medium'
    else:
        interpretation = 'large'
    
    return StatisticalTestResult(
        test_name="Wilcoxon signed-rank test",
        statistic=statistic,
        p_value=p_value,
        effect_size=r,
        effect_size_interpretation=interpretation,
        significant=p_value < alpha,
        alpha=alpha
    )


def bootstrap_confidence_interval(
    data: np.ndarray,
    statistic_fn: callable,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval.
    
    Args:
        data: Data array
        statistic_fn: Function computing the statistic
        confidence: Confidence level
        n_bootstrap: Number of bootstrap samples
        seed: Random seed
        
    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper)
    """
    np.random.seed(seed)
    n = len(data)
    
    # Point estimate
    point = statistic_fn(data)
    
    # Bootstrap samples
    boot_stats = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        boot_stat = statistic_fn(data[indices])
        boot_stats.append(boot_stat)
    
    boot_stats = np.array(boot_stats)
    
    # Percentile confidence interval
    alpha = 1 - confidence
    ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
    ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    
    return point, ci_lower, ci_upper


def bonferroni_correction(
    p_values: np.ndarray,
    alpha: float = 0.05
) -> Tuple[np.ndarray, float]:
    """
    Apply Bonferroni correction for multiple comparisons.
    
    Args:
        p_values: Array of p-values
        alpha: Family-wise error rate
        
    Returns:
        Tuple of (significant_mask, adjusted_alpha)
    """
    m = len(p_values)
    adjusted_alpha = alpha / m
    significant = p_values < adjusted_alpha
    
    return significant, adjusted_alpha


# =============================================================================
# Publication-Quality Visualization
# =============================================================================

def setup_publication_style() -> None:
    """Configure matplotlib for IEEE TIFS publication quality."""
    if not HAS_MATPLOTLIB:
        return
    
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': PUBLICATION_SETTINGS['font_size'],
        'axes.titlesize': PUBLICATION_SETTINGS['title_size'],
        'axes.labelsize': PUBLICATION_SETTINGS['label_size'],
        'xtick.labelsize': PUBLICATION_SETTINGS['tick_size'],
        'ytick.labelsize': PUBLICATION_SETTINGS['tick_size'],
        'legend.fontsize': PUBLICATION_SETTINGS['legend_size'],
        'figure.dpi': PUBLICATION_SETTINGS['dpi'],
        'savefig.dpi': PUBLICATION_SETTINGS['dpi'],
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'lines.linewidth': PUBLICATION_SETTINGS['line_width'],
        'lines.markersize': PUBLICATION_SETTINGS['marker_size'],
        'axes.linewidth': 0.8,
        'axes.grid': False,
        'grid.linewidth': 0.5,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
    })


def save_figure(
    fig: 'plt.Figure',
    path: str,
    formats: List[str] = None,
    dpi: int = 300
) -> List[str]:
    """
    Save figure in multiple formats for publication.
    
    Args:
        fig: Matplotlib figure
        path: Base path (without extension)
        formats: List of formats (default: ['png', 'pdf', 'eps'])
        dpi: Resolution for raster formats
        
    Returns:
        List of saved file paths
    """
    if not HAS_MATPLOTLIB:
        return []
    
    if formats is None:
        formats = ['png', 'pdf']
    
    saved_paths = []
    base_path = Path(path)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    
    for fmt in formats:
        save_path = str(base_path.with_suffix(f'.{fmt}'))
        fig.savefig(save_path, format=fmt, dpi=dpi, bbox_inches='tight')
        saved_paths.append(save_path)
    
    return saved_paths


def plot_training_curves(
    train_history: Dict[str, List[float]],
    val_history: Dict[str, List[float]],
    output_path: str,
    metrics: List[str] = None,
    val_every: int = 1
) -> None:
    """
    Plot training curves for loss and metrics.
    
    Args:
        train_history: Training metrics history
        val_history: Validation metrics history
        output_path: Output path for figure
        metrics: List of metrics to plot
        val_every: Validation frequency (epochs)
    """
    if not HAS_MATPLOTLIB:
        logging.warning("matplotlib not available for plotting")
        return
    
    setup_publication_style()
    
    if metrics is None:
        metrics = ['total_loss', 'f1_macro', 'accuracy']
    
    # Filter to available metrics
    available_metrics = [m for m in metrics if m in train_history or m in val_history]
    
    if not available_metrics:
        return
    
    n_plots = len(available_metrics)
    fig, axes = plt.subplots(1, n_plots, figsize=(
        PUBLICATION_SETTINGS['figure_width_double'],
        PUBLICATION_SETTINGS['figure_height']
    ))
    
    if n_plots == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, available_metrics):
        if metric in train_history:
            epochs = range(1, len(train_history[metric]) + 1)
            ax.plot(epochs, train_history[metric], 
                   color=COLOR_PALETTE['primary'], label='Train')
        
        if metric in val_history:
            val_epochs = range(val_every, len(val_history[metric]) * val_every + 1, val_every)
            ax.plot(val_epochs, val_history[metric],
                   color=COLOR_PALETTE['secondary'], label='Validation')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.legend(loc='best')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: str,
    class_names: List[str] = None,
    normalize: bool = False,
    cmap: str = 'Blues'
) -> None:
    """
    Plot confusion matrix with publication quality.
    
    Args:
        cm: Confusion matrix [n_classes, n_classes]
        output_path: Output path
        class_names: Class names for labels
        normalize: Whether to normalize rows
        cmap: Colormap
    """
    if not HAS_MATPLOTLIB:
        return
    
    setup_publication_style()
    
    if class_names is None:
        class_names = [ACCOUNT_TYPE_NAMES.get(i, f'Class {i}') for i in range(len(cm))]
    
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(
        PUBLICATION_SETTINGS['figure_width_single'] * 1.2,
        PUBLICATION_SETTINGS['figure_width_single'] * 1.2
    ))
    
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    
    # Colorbar
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    
    # Ticks and labels
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel='Predicted',
        ylabel='True'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Text annotations
    thresh = cm.max() / 2
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha='center', va='center',
                   color='white' if cm[i, j] > thresh else 'black',
                   fontsize=PUBLICATION_SETTINGS['tick_size'])
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_calibration_curve(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    output_path: str,
    n_bins: int = 15,
    ece: Optional[float] = None
) -> None:
    """
    Plot reliability diagram (calibration curve).
    
    Args:
        confidences: Predicted confidence scores
        accuracies: Binary correctness indicators
        output_path: Output path
        n_bins: Number of calibration bins
        ece: Pre-computed ECE (optional)
    """
    if not HAS_MATPLOTLIB:
        return
    
    setup_publication_style()
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    
    bin_accs = []
    bin_confs = []
    bin_counts = []
    
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_count = np.sum(in_bin)
        bin_counts.append(bin_count)
        
        if bin_count > 0:
            bin_accs.append(np.mean(accuracies[in_bin]))
            bin_confs.append(np.mean(confidences[in_bin]))
        else:
            bin_accs.append(0)
            bin_confs.append(0)
    
    bin_accs = np.array(bin_accs)
    
    # Compute ECE if not provided
    if ece is None:
        n_samples = len(confidences)
        ece = sum(
            (count / n_samples) * abs(acc - conf)
            for count, acc, conf in zip(bin_counts, bin_accs, bin_confs)
        )
    
    fig, ax = plt.subplots(figsize=(
        PUBLICATION_SETTINGS['figure_width_single'],
        PUBLICATION_SETTINGS['figure_width_single']
    ))
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect')
    
    # Calibration bars
    ax.bar(bin_centers, bin_accs, width=1/n_bins, 
           alpha=0.7, color=COLOR_PALETTE['primary'],
           edgecolor='black', linewidth=0.5, label='ETHAU')
    
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_title(f'ECE = {ece:.4f}')
    ax.legend(loc='upper left')
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_uncertainty_distribution(
    epistemic: np.ndarray,
    aleatoric: np.ndarray,
    correct: np.ndarray,
    output_path: str
) -> None:
    """
    Plot uncertainty distributions for correct vs. incorrect predictions.
    
    Args:
        epistemic: Epistemic uncertainty values
        aleatoric: Aleatoric uncertainty values
        correct: Binary correctness indicators
        output_path: Output path
    """
    if not HAS_MATPLOTLIB:
        return
    
    setup_publication_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(
        PUBLICATION_SETTINGS['figure_width_double'],
        PUBLICATION_SETTINGS['figure_height']
    ))
    
    # Epistemic uncertainty
    ax = axes[0]
    ax.hist(epistemic[correct == 1], bins=30, alpha=0.7,
            color=COLOR_PALETTE['correct'], label='Correct', density=True)
    ax.hist(epistemic[correct == 0], bins=30, alpha=0.7,
            color=COLOR_PALETTE['incorrect'], label='Incorrect', density=True)
    ax.set_xlabel('Epistemic Uncertainty')
    ax.set_ylabel('Density')
    ax.legend()
    
    # Aleatoric uncertainty
    ax = axes[1]
    ax.hist(aleatoric[correct == 1], bins=30, alpha=0.7,
            color=COLOR_PALETTE['correct'], label='Correct', density=True)
    ax.hist(aleatoric[correct == 0], bins=30, alpha=0.7,
            color=COLOR_PALETTE['incorrect'], label='Incorrect', density=True)
    ax.set_xlabel('Aleatoric Uncertainty')
    ax.set_ylabel('Density')
    ax.legend()
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_selective_prediction_curve(
    thresholds: np.ndarray,
    coverage: np.ndarray,
    f1_scores: np.ndarray,
    output_path: str,
    highlight_threshold: float = 0.025
) -> None:
    """
    Plot selective prediction curve (coverage vs. F1).
    
    Args:
        thresholds: Uncertainty thresholds
        coverage: Coverage at each threshold
        f1_scores: F1 score at each threshold
        output_path: Output path
        highlight_threshold: Threshold to highlight (paper: 0.025)
    """
    if not HAS_MATPLOTLIB:
        return
    
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=(
        PUBLICATION_SETTINGS['figure_width_single'],
        PUBLICATION_SETTINGS['figure_height']
    ))
    
    ax.plot(coverage, f1_scores, 'o-', color=COLOR_PALETTE['primary'],
            markersize=4, linewidth=1.5)
    
    # Highlight specific threshold
    if highlight_threshold in thresholds:
        idx = np.where(thresholds == highlight_threshold)[0][0]
        ax.scatter([coverage[idx]], [f1_scores[idx]], 
                   s=100, c=COLOR_PALETTE['secondary'], 
                   zorder=5, marker='*',
                   label=f'θ={highlight_threshold}')
        ax.legend()
    
    ax.set_xlabel('Coverage')
    ax.set_ylabel('F1 Score')
    ax.set_xlim([0, 1.05])
    ax.set_ylim([min(f1_scores) * 0.95, 1.01])
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_embeddings_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    class_names: List[str] = None,
    perplexity: int = 30,
    seed: int = 42
) -> None:
    """
    Visualize embeddings using t-SNE.
    
    Args:
        embeddings: Embedding vectors [N, D]
        labels: Class labels [N]
        output_path: Output path
        class_names: Names for each class
        perplexity: t-SNE perplexity parameter
        seed: Random seed
    """
    if not HAS_MATPLOTLIB or not HAS_SKLEARN:
        return
    
    setup_publication_style()
    
    if class_names is None:
        class_names = [ACCOUNT_TYPE_NAMES.get(i, f'Class {i}') 
                       for i in range(int(labels.max()) + 1)]
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    fig, ax = plt.subplots(figsize=(
        PUBLICATION_SETTINGS['figure_width_single'] * 1.2,
        PUBLICATION_SETTINGS['figure_width_single'] * 1.2
    ))
    
    colors = list(COLOR_PALETTE.values())[:len(class_names)]
    
    for i, (name, color) in enumerate(zip(class_names, colors)):
        mask = labels == i
        if np.any(mask):
            ax.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=color,
                label=name,
                alpha=0.7,
                s=20
            )
    
    ax.legend(loc='best', markerscale=1.5)
    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    
    plt.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


# =============================================================================
# LaTeX Table Generation
# =============================================================================

def generate_results_latex_table(
    metrics: Dict[str, Any],
    output_path: str,
    caption: str = "ETHAU Performance Results",
    label: str = "tab:results"
) -> str:
    """
    Generate LaTeX table for paper submission.
    
    Args:
        metrics: Dictionary of metrics
        output_path: Output path for .tex file
        caption: Table caption
        label: Table label for referencing
        
    Returns:
        LaTeX table string
    """
    latex = r"""
\begin{table}[htbp]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{lcc}
\toprule
\textbf{Metric} & \textbf{Value} & \textbf{95\% CI} \\
\midrule
"""
    
    # Add metrics rows
    if 'f1_macro' in metrics:
        f1_val = metrics['f1_macro'] * 100
        ci_lower = metrics.get('f1_ci_lower', 0) * 100
        ci_upper = metrics.get('f1_ci_upper', 0) * 100
        latex += f"F1-Score (Macro) & {f1_val:.2f}\\% & [{ci_lower:.2f}, {ci_upper:.2f}] \\\\\n"
    
    if 'accuracy' in metrics:
        latex += f"Accuracy & {metrics['accuracy']*100:.2f}\\% & -- \\\\\n"
    
    if 'auc_macro' in metrics:
        latex += f"AUC-ROC (Macro) & {metrics['auc_macro']*100:.2f}\\% & -- \\\\\n"
    
    if 'ece' in metrics:
        latex += f"ECE & {metrics['ece']:.4f} & -- \\\\\n"
    
    if 'uncertainty_error_correlation' in metrics:
        latex += f"Uncertainty-Error Corr. & {metrics['uncertainty_error_correlation']:.3f} & -- \\\\\n"
    
    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    # Save to file
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex)
    
    return latex


def generate_per_class_latex_table(
    per_class_metrics: Dict[str, np.ndarray],
    output_path: str,
    class_names: List[str] = None,
    caption: str = "Per-class Performance",
    label: str = "tab:per_class"
) -> str:
    """
    Generate LaTeX table for per-class metrics.
    
    Args:
        per_class_metrics: Dictionary with 'precision', 'recall', 'f1' arrays
        output_path: Output path
        class_names: Names for each class
        caption: Table caption
        label: Table label
        
    Returns:
        LaTeX table string
    """
    if class_names is None:
        n_classes = len(per_class_metrics.get('f1', []))
        class_names = [ACCOUNT_TYPE_NAMES.get(i, f'Class {i}') for i in range(n_classes)]
    
    latex = r"""
\begin{table}[htbp]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{lccc}
\toprule
\textbf{Account Type} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} \\
\midrule
"""
    
    precision = per_class_metrics.get('precision', np.zeros(len(class_names)))
    recall = per_class_metrics.get('recall', np.zeros(len(class_names)))
    f1 = per_class_metrics.get('f1', np.zeros(len(class_names)))
    
    for i, name in enumerate(class_names):
        if i < len(f1):
            latex += f"{name} & {precision[i]*100:.2f}\\% & {recall[i]*100:.2f}\\% & {f1[i]*100:.2f}\\% \\\\\n"
    
    # Add macro average
    latex += r"\midrule" + "\n"
    latex += f"Macro Average & {np.mean(precision)*100:.2f}\\% & {np.mean(recall)*100:.2f}\\% & {np.mean(f1)*100:.2f}\\% \\\\\n"
    
    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex)
    
    return latex


def generate_baseline_comparison_table(
    results: Dict[str, Dict[str, float]],
    output_path: str,
    metrics: List[str] = None,
    caption: str = "Comparison with Baseline Methods",
    label: str = "tab:comparison"
) -> str:
    """
    Generate LaTeX table comparing ETHAU with baselines.
    
    Args:
        results: Dictionary mapping method names to their metrics
        output_path: Output path
        metrics: List of metrics to include
        caption: Table caption
        label: Table label
        
    Returns:
        LaTeX table string
    """
    if metrics is None:
        metrics = ['accuracy', 'f1_macro', 'auc_macro', 'ece']
    
    # Build header
    header_metrics = [m.replace('_', ' ').title() for m in metrics]
    header = " & ".join(["\\textbf{Method}"] + [f"\\textbf{{{m}}}" for m in header_metrics])
    
    latex = r"""
\begin{table}[htbp]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\begin{tabular}{l""" + "c" * len(metrics) + r"""}
\toprule
""" + header + r""" \\
\midrule
"""
    
    for method, method_metrics in results.items():
        values = []
        for m in metrics:
            val = method_metrics.get(m, 0)
            if m in ['accuracy', 'f1_macro', 'auc_macro']:
                values.append(f"{val*100:.2f}\\%")
            else:
                values.append(f"{val:.4f}")
        
        latex += f"{method} & " + " & ".join(values) + " \\\\\n"
    
    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(latex)
    
    return latex


# =============================================================================
# Experiment Management
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking."""
    name: str
    output_dir: str
    seed: int = 42
    description: str = ""
    tags: List[str] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []


class ExperimentTracker:
    """
    Track and manage experiment results.
    
    Provides utilities for logging, saving, and comparing experiments.
    """
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize experiment tracker.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {}
        self.artifacts = []
        self.start_time = datetime.datetime.now()
        
        # Save initial configuration
        self._save_config()
    
    def _save_config(self) -> None:
        """Save experiment configuration."""
        config_path = self.output_dir / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(asdict(self.config), f, indent=2)
    
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics
            step: Optional step/epoch number
        """
        timestamp = datetime.datetime.now().isoformat()
        
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = []
            
            self.metrics[key].append({
                'value': value,
                'step': step,
                'timestamp': timestamp
            })
    
    def log_artifact(self, path: str, artifact_type: str = 'file') -> None:
        """
        Log artifact (file, figure, etc.).
        
        Args:
            path: Path to artifact
            artifact_type: Type of artifact
        """
        self.artifacts.append({
            'path': path,
            'type': artifact_type,
            'timestamp': datetime.datetime.now().isoformat()
        })
    
    def save_results(self) -> str:
        """
        Save all experiment results.
        
        Returns:
            Path to results file
        """
        end_time = datetime.datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        results = {
            'config': asdict(self.config),
            'metrics': self.metrics,
            'artifacts': self.artifacts,
            'duration_seconds': duration,
            'start_time': self.start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'system_info': get_reproducibility_info()
        }
        
        results_path = self.output_dir / 'results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return str(results_path)
    
    def get_best_metrics(self) -> Dict[str, Any]:
        """Get best value for each metric."""
        best = {}
        for key, values in self.metrics.items():
            if values:
                # Determine if higher or lower is better
                metric_values = [v['value'] for v in values if isinstance(v['value'], (int, float))]
                if metric_values:
                    if 'loss' in key.lower() or 'error' in key.lower():
                        best[key] = min(metric_values)
                    else:
                        best[key] = max(metric_values)
        return best


def aggregate_experiment_results(
    experiment_dirs: List[str],
    output_path: str
) -> Dict[str, Any]:
    """
    Aggregate results from multiple experiment runs.
    
    Args:
        experiment_dirs: List of experiment directories
        output_path: Path for aggregated results
        
    Returns:
        Aggregated results dictionary
    """
    all_results = []
    
    for exp_dir in experiment_dirs:
        results_path = Path(exp_dir) / 'results.json'
        if results_path.exists():
            with open(results_path, 'r') as f:
                all_results.append(json.load(f))
    
    if not all_results:
        return {}
    
    # Aggregate metrics
    aggregated = {
        'n_experiments': len(all_results),
        'metrics': {}
    }
    
    # Find common metrics
    all_metric_keys = set()
    for result in all_results:
        all_metric_keys.update(result.get('metrics', {}).keys())
    
    for key in all_metric_keys:
        values = []
        for result in all_results:
            if key in result.get('metrics', {}):
                metric_values = result['metrics'][key]
                if metric_values:
                    # Get final/best value
                    final_val = metric_values[-1]['value']
                    if isinstance(final_val, (int, float)):
                        values.append(final_val)
        
        if values:
            aggregated['metrics'][key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'values': values
            }
    
    # Save aggregated results
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(aggregated, f, indent=2)
    
    return aggregated


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Constants
    'ACCOUNT_TYPE_NAMES',
    'PUBLICATION_SETTINGS',
    'COLOR_PALETTE',
    
    # Reproducibility
    'set_seed',
    'get_reproducibility_info',
    
    # Logging
    'DistributedLogger',
    'setup_logging',
    
    # Checkpoints
    'save_checkpoint',
    'load_checkpoint',
    'get_model_summary',
    
    # Statistical Analysis
    'StatisticalTestResult',
    'cohens_d',
    'mcnemar_test',
    'wilcoxon_test',
    'bootstrap_confidence_interval',
    'bonferroni_correction',
    
    # Visualization
    'setup_publication_style',
    'save_figure',
    'plot_training_curves',
    'plot_confusion_matrix',
    'plot_calibration_curve',
    'plot_uncertainty_distribution',
    'plot_selective_prediction_curve',
    'plot_embeddings_tsne',
    
    # LaTeX Tables
    'generate_results_latex_table',
    'generate_per_class_latex_table',
    'generate_baseline_comparison_table',
    
    # Experiment Management
    'ExperimentConfig',
    'ExperimentTracker',
    'aggregate_experiment_results',
]