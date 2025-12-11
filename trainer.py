#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

Training and Evaluation Module

This module implements:
- Distributed multi-GPU training with DistributedDataParallel
- Mixed precision training with Automatic Mixed Precision (AMP)
- Monte Carlo Dropout for uncertainty quantification
- Adaptive calibration fitting
- Comprehensive evaluation metrics for IEEE TIFS
- Early stopping with checkpoint management
- Statistical analysis with confidence intervals

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)
"""

import os
import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)

# Attempt tqdm import
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable

# Local imports
try:
    from config import ETHAUConfig
    from data_processor import ACCOUNT_TYPE_NAMES
except ImportError:
    ETHAUConfig = None
    ACCOUNT_TYPE_NAMES = {
        0: 'exchange', 1: 'ico-wallet', 2: 'mining',
        3: 'phish-hack', 4: 'defi', 5: 'bridge'
    }


# =============================================================================
# Constants
# =============================================================================

DEFAULT_MC_SAMPLES = 30
DEFAULT_CALIBRATION_BINS = 15
DEFAULT_BOOTSTRAP_SAMPLES = 1000


# =============================================================================
# Utility Classes
# =============================================================================

class AverageMeter:
    """
    Computes and stores the average and current value.
    
    Useful for tracking loss and metrics during training.
    """
    
    def __init__(self, name: str = 'meter'):
        self.name = name
        self.reset()
    
    def reset(self) -> None:
        """Reset all statistics."""
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    
    def update(self, val: float, n: int = 1) -> None:
        """
        Update meter with new value.
        
        Args:
            val: New value
            n: Count (batch size)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0
    
    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    """
    Early stopping handler with patience and minimum delta.
    
    Monitors a metric and triggers stopping when no improvement
    is observed for a specified number of epochs.
    """
    
    def __init__(
        self,
        patience: int = 30,
        min_delta: float = 0.0,
        mode: str = 'max',
        verbose: bool = True
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'max' or 'min' for metric optimization direction
            verbose: Whether to log stopping events
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        self.best_epoch = 0
        
        # Set comparison function
        if mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
        else:
            self.is_better = lambda current, best: current < best - min_delta
    
    def __call__(self, score: float, epoch: int = 0) -> bool:
        """
        Check if score improved.
        
        Args:
            score: Current metric value
            epoch: Current epoch number
            
        Returns:
            True if score improved, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return True
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                if self.verbose:
                    logging.info(
                        f"Early stopping triggered. Best score: {self.best_score:.4f} "
                        f"at epoch {self.best_epoch}"
                    )
            return False
    
    def reset(self) -> None:
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.should_stop = False
        self.best_epoch = 0


# =============================================================================
# Metrics Computation
# =============================================================================

@dataclass
class EvaluationMetrics:
    """Container for comprehensive evaluation metrics."""
    
    # Classification metrics
    accuracy: float = 0.0
    precision_macro: float = 0.0
    precision_weighted: float = 0.0
    recall_macro: float = 0.0
    recall_weighted: float = 0.0
    f1_macro: float = 0.0
    f1_weighted: float = 0.0
    auc_macro: float = 0.0
    auc_weighted: float = 0.0
    
    # Per-class metrics
    per_class_precision: Optional[np.ndarray] = None
    per_class_recall: Optional[np.ndarray] = None
    per_class_f1: Optional[np.ndarray] = None
    
    # Calibration metrics
    ece: float = 0.0
    mce: float = 0.0
    
    # Uncertainty metrics
    epistemic_mean: float = 0.0
    epistemic_std: float = 0.0
    aleatoric_mean: float = 0.0
    aleatoric_std: float = 0.0
    uncertainty_error_correlation: float = 0.0
    
    # Selective prediction
    selective_coverage: Optional[Dict[float, float]] = None
    selective_accuracy: Optional[Dict[float, float]] = None
    selective_f1: Optional[Dict[float, float]] = None
    
    # Confidence intervals
    f1_ci_lower: float = 0.0
    f1_ci_upper: float = 0.0
    
    # Confusion matrix
    confusion_matrix: Optional[np.ndarray] = None
    
    # Loss
    loss: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()
            elif isinstance(value, dict):
                result[key] = {str(k): v for k, v in value.items()}
            else:
                result[key] = value
        return result


class MetricsComputer:
    """
    Comprehensive metrics computation for ETHAU evaluation.
    
    Computes all metrics required for IEEE TIFS submission.
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        class_names: Optional[List[str]] = None,
        n_bins: int = DEFAULT_CALIBRATION_BINS,
        bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
        confidence_level: float = 0.95,
        uncertainty_thresholds: Optional[List[float]] = None
    ):
        """
        Initialize metrics computer.
        
        Args:
            num_classes: Number of output classes
            class_names: Names of classes
            n_bins: Number of calibration bins
            bootstrap_samples: Number of bootstrap samples for CI
            confidence_level: Confidence level for intervals
            uncertainty_thresholds: Thresholds for selective prediction
        """
        self.num_classes = num_classes
        self.class_names = class_names or [
            ACCOUNT_TYPE_NAMES.get(i, f'class_{i}') 
            for i in range(num_classes)
        ]
        self.n_bins = n_bins
        self.bootstrap_samples = bootstrap_samples
        self.confidence_level = confidence_level
        self.uncertainty_thresholds = uncertainty_thresholds or [
            0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2
        ]
    
    def compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, Any]:
        """Compute standard classification metrics."""
        metrics = {}
        
        # Overall metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['precision_weighted'] = precision_score(
            y_true, y_pred, average='weighted', zero_division=0
        )
        metrics['recall_macro'] = recall_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['recall_weighted'] = recall_score(
            y_true, y_pred, average='weighted', zero_division=0
        )
        metrics['f1_macro'] = f1_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['f1_weighted'] = f1_score(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        metrics['per_class_precision'] = precision_score(
            y_true, y_pred, average=None, zero_division=0
        )
        metrics['per_class_recall'] = recall_score(
            y_true, y_pred, average=None, zero_division=0
        )
        metrics['per_class_f1'] = f1_score(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # AUC (one-vs-rest)
        try:
            metrics['auc_macro'] = roc_auc_score(
                y_true, y_prob, multi_class='ovr', average='macro'
            )
            metrics['auc_weighted'] = roc_auc_score(
                y_true, y_prob, multi_class='ovr', average='weighted'
            )
        except ValueError:
            metrics['auc_macro'] = 0.0
            metrics['auc_weighted'] = 0.0
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def compute_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute calibration metrics (ECE and MCE).
        
        ECE = Σ_m (|B_m|/n) |acc(B_m) - conf(B_m)|
        """
        confidences = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
        accuracies = (predictions == y_true).astype(float)
        
        bin_boundaries = np.linspace(0, 1, self.n_bins + 1)
        ece = 0.0
        mce = 0.0
        
        for i in range(self.n_bins):
            in_bin = (confidences > bin_boundaries[i]) & \
                     (confidences <= bin_boundaries[i + 1])
            
            if np.sum(in_bin) > 0:
                bin_accuracy = np.mean(accuracies[in_bin])
                bin_confidence = np.mean(confidences[in_bin])
                bin_size = np.sum(in_bin) / len(y_true)
                
                calibration_error = np.abs(bin_accuracy - bin_confidence)
                ece += bin_size * calibration_error
                mce = max(mce, calibration_error)
        
        return {'ece': ece, 'mce': mce}
    
    def compute_uncertainty_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epistemic: Optional[np.ndarray],
        aleatoric: Optional[np.ndarray]
    ) -> Dict[str, float]:
        """Compute uncertainty-related metrics."""
        metrics = {}
        
        if epistemic is not None:
            metrics['epistemic_mean'] = float(np.mean(epistemic))
            metrics['epistemic_std'] = float(np.std(epistemic))
            
            # Uncertainty-error correlation (paper: 0.745)
            errors = (y_pred != y_true).astype(float)
            if len(np.unique(errors)) > 1 and len(np.unique(epistemic)) > 1:
                corr, p_value = stats.pearsonr(epistemic, errors)
                metrics['uncertainty_error_correlation'] = float(corr)
                metrics['uncertainty_error_pvalue'] = float(p_value)
            else:
                metrics['uncertainty_error_correlation'] = 0.0
                metrics['uncertainty_error_pvalue'] = 1.0
        
        if aleatoric is not None:
            metrics['aleatoric_mean'] = float(np.mean(aleatoric))
            metrics['aleatoric_std'] = float(np.std(aleatoric))
        
        return metrics
    
    def compute_selective_prediction(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty: np.ndarray
    ) -> Dict[str, Dict[float, float]]:
        """
        Compute selective prediction metrics at various thresholds.
        
        Paper: 61.37% coverage at threshold 0.025 achieves 99.95% F1
        """
        coverage = {}
        accuracy = {}
        f1_scores = {}
        
        for threshold in self.uncertainty_thresholds:
            mask = uncertainty <= threshold
            cov = np.mean(mask)
            coverage[threshold] = float(cov)
            
            if np.sum(mask) > 0:
                accuracy[threshold] = float(
                    accuracy_score(y_true[mask], y_pred[mask])
                )
                f1_scores[threshold] = float(
                    f1_score(y_true[mask], y_pred[mask], 
                            average='macro', zero_division=0)
                )
            else:
                accuracy[threshold] = 0.0
                f1_scores[threshold] = 0.0
        
        return {
            'selective_coverage': coverage,
            'selective_accuracy': accuracy,
            'selective_f1': f1_scores
        }
    
    def compute_confidence_intervals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metric_fn: callable = None,
        seed: int = 42
    ) -> Tuple[float, float]:
        """
        Compute bootstrap confidence intervals for F1-score.
        
        Paper: 95% CI for F1: [97.23%, 98.41%]
        """
        if metric_fn is None:
            metric_fn = lambda yt, yp: f1_score(
                yt, yp, average='macro', zero_division=0
            )
        
        np.random.seed(seed)
        n = len(y_true)
        bootstrap_scores = []
        
        for _ in range(self.bootstrap_samples):
            indices = np.random.choice(n, size=n, replace=True)
            score = metric_fn(y_true[indices], y_pred[indices])
            bootstrap_scores.append(score)
        
        alpha = 1 - self.confidence_level
        ci_lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
        
        return float(ci_lower), float(ci_upper)
    
    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        epistemic: Optional[np.ndarray] = None,
        aleatoric: Optional[np.ndarray] = None,
        loss: float = 0.0,
        compute_ci: bool = True
    ) -> EvaluationMetrics:
        """Compute all evaluation metrics."""
        # Classification metrics
        cls_metrics = self.compute_classification_metrics(y_true, y_pred, y_prob)
        
        # Calibration metrics
        cal_metrics = self.compute_calibration_metrics(y_true, y_prob)
        
        # Uncertainty metrics
        unc_metrics = self.compute_uncertainty_metrics(
            y_true, y_pred, epistemic, aleatoric
        )
        
        # Selective prediction
        if epistemic is not None:
            total_uncertainty = epistemic
            if aleatoric is not None:
                total_uncertainty = epistemic + aleatoric
            sel_metrics = self.compute_selective_prediction(
                y_true, y_pred, total_uncertainty
            )
        else:
            sel_metrics = {
                'selective_coverage': None,
                'selective_accuracy': None,
                'selective_f1': None
            }
        
        # Confidence intervals
        if compute_ci:
            f1_ci_lower, f1_ci_upper = self.compute_confidence_intervals(
                y_true, y_pred
            )
        else:
            f1_ci_lower, f1_ci_upper = 0.0, 0.0
        
        # Build metrics object
        return EvaluationMetrics(
            accuracy=cls_metrics['accuracy'],
            precision_macro=cls_metrics['precision_macro'],
            precision_weighted=cls_metrics['precision_weighted'],
            recall_macro=cls_metrics['recall_macro'],
            recall_weighted=cls_metrics['recall_weighted'],
            f1_macro=cls_metrics['f1_macro'],
            f1_weighted=cls_metrics['f1_weighted'],
            auc_macro=cls_metrics['auc_macro'],
            auc_weighted=cls_metrics['auc_weighted'],
            per_class_precision=cls_metrics['per_class_precision'],
            per_class_recall=cls_metrics['per_class_recall'],
            per_class_f1=cls_metrics['per_class_f1'],
            ece=cal_metrics['ece'],
            mce=cal_metrics['mce'],
            epistemic_mean=unc_metrics.get('epistemic_mean', 0.0),
            epistemic_std=unc_metrics.get('epistemic_std', 0.0),
            aleatoric_mean=unc_metrics.get('aleatoric_mean', 0.0),
            aleatoric_std=unc_metrics.get('aleatoric_std', 0.0),
            uncertainty_error_correlation=unc_metrics.get(
                'uncertainty_error_correlation', 0.0
            ),
            selective_coverage=sel_metrics['selective_coverage'],
            selective_accuracy=sel_metrics['selective_accuracy'],
            selective_f1=sel_metrics['selective_f1'],
            f1_ci_lower=f1_ci_lower,
            f1_ci_upper=f1_ci_upper,
            confusion_matrix=cls_metrics['confusion_matrix'],
            loss=loss
        )


# =============================================================================
# Loss Computation
# =============================================================================

class LossComputer:
    """
    Unified loss computation for ETHAU.
    
    L_total = L_cls + λ_KL * L_KL + λ_contrast * L_contrast
    
    with λ_KL = 0.1, λ_contrast = 0.1, τ = 0.07
    """
    
    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_kl: float = 0.1,
        lambda_contrast: float = 0.1,
        contrastive_temperature: float = 0.07,
        label_smoothing: float = 0.0
    ):
        """
        Initialize loss computer.
        
        Args:
            lambda_cls: Weight for classification loss
            lambda_kl: Weight for KL divergence loss
            lambda_contrast: Weight for contrastive loss
            contrastive_temperature: Temperature for InfoNCE (τ = 0.07)
            label_smoothing: Label smoothing factor
        """
        self.lambda_cls = lambda_cls
        self.lambda_kl = lambda_kl
        self.lambda_contrast = lambda_contrast
        self.temperature = contrastive_temperature
        self.label_smoothing = label_smoothing
        
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def classification_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute classification loss."""
        return self.ce_loss(logits, labels)
    
    def contrastive_loss(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute InfoNCE contrastive loss.
        
        Args:
            z1: Embeddings from original view [B, D]
            z2: Embeddings from augmented view [B, D]
            
        Returns:
            Contrastive loss value
        """
        # Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        batch_size = z1.size(0)
        
        # Similarity matrix
        sim_matrix = torch.matmul(z1, z2.t()) / self.temperature
        
        # Labels: positive pairs on diagonal
        labels = torch.arange(batch_size, device=z1.device)
        
        # Symmetric loss
        loss_12 = F.cross_entropy(sim_matrix, labels)
        loss_21 = F.cross_entropy(sim_matrix.t(), labels)
        
        return (loss_12 + loss_21) / 2
    
    def compute(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        aug_outputs: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total loss.
        
        Args:
            outputs: Model outputs dictionary
            labels: Ground truth labels
            aug_outputs: Augmented view outputs (for contrastive)
            
        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        loss_dict = {}
        
        # Classification loss
        cls_loss = self.classification_loss(outputs['logits'], labels)
        loss_dict['cls_loss'] = cls_loss.item()
        
        total_loss = self.lambda_cls * cls_loss
        
        # KL divergence loss (Bayesian layers)
        if 'kl_loss' in outputs and outputs['kl_loss'] is not None:
            kl_loss = outputs['kl_loss']
            if isinstance(kl_loss, torch.Tensor):
                loss_dict['kl_loss'] = kl_loss.item()
                total_loss = total_loss + self.lambda_kl * kl_loss
        
        # Contrastive loss
        if aug_outputs is not None and 'embeddings' in outputs:
            if 'embeddings' in aug_outputs:
                contrast_loss = self.contrastive_loss(
                    outputs['embeddings'],
                    aug_outputs['embeddings']
                )
                loss_dict['contrastive_loss'] = contrast_loss.item()
                total_loss = total_loss + self.lambda_contrast * contrast_loss
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict


# =============================================================================
# Main Trainer Class
# =============================================================================

class ETHAUTrainer:
    """
    Comprehensive trainer for ETHAU framework.
    
    Features:
    - Distributed multi-GPU training
    - Mixed precision training (AMP)
    - Monte Carlo Dropout for uncertainty
    - Adaptive calibration fitting
    - Early stopping with checkpointing
    - Comprehensive metrics logging
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: 'ETHAUConfig',
        device: torch.device,
        local_rank: int = 0,
        world_size: int = 1,
        is_main_process: bool = True
    ):
        """
        Initialize trainer.
        
        Args:
            model: ETHAU model instance
            config: Configuration object
            device: Training device
            local_rank: Local rank for distributed training
            world_size: Total number of processes
            is_main_process: Whether this is the main process
        """
        self.config = config
        self.device = device
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main_process = is_main_process
        
        # Move model to device
        self.model = model.to(device)
        
        # Wrap for distributed training
        if config.system.distributed and world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True
            )
        
        # Get base model reference
        self.base_model = (
            self.model.module if hasattr(self.model, 'module') else self.model
        )
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision
        self.use_amp = config.training.use_amp
        self.scaler = GradScaler() if self.use_amp else None
        
        # Loss computer
        self.loss_computer = LossComputer(
            lambda_cls=config.training.lambda_cls,
            lambda_kl=config.training.lambda_kl,
            lambda_contrast=config.training.lambda_contrast,
            contrastive_temperature=config.contrastive.temperature
        )
        
        # Metrics computer
        self.metrics_computer = MetricsComputer(
            num_classes=config.data.num_classes,
            confidence_level=config.evaluation.confidence_level,
            bootstrap_samples=config.evaluation.bootstrap_samples
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.training.patience,
            min_delta=0.0001,
            mode='max'
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0
        
        # History
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)
        
        # Logger
        self.logger = logging.getLogger('ETHAU.trainer')
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer from configuration."""
        cfg = self.config.training
        
        if cfg.optimizer.lower() == 'adam':
            return torch.optim.Adam(
                self.base_model.parameters(),
                lr=cfg.learning_rate,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer.lower() == 'adamw':
            return torch.optim.AdamW(
                self.base_model.parameters(),
                lr=cfg.learning_rate,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
    
    def _create_scheduler(self) -> Optional[Any]:
        """Create learning rate scheduler."""
        cfg = self.config.training
        
        if not cfg.use_scheduler:
            return None
        
        if cfg.scheduler_type == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.epochs - cfg.warmup_epochs,
                eta_min=cfg.min_lr
            )
        elif cfg.scheduler_type == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=10,
                min_lr=cfg.min_lr
            )
        else:
            return None
    
    def _move_batch_to_device(
        self,
        batch: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Move batch data to device."""
        def move(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device, non_blocking=True)
            elif isinstance(x, dict):
                return {k: move(v) for k, v in x.items()}
            elif isinstance(x, list):
                return [move(item) for item in x]
            return x
        
        return move(batch)
    
    def _apply_warmup(self, epoch: int) -> None:
        """Apply learning rate warmup."""
        cfg = self.config.training
        if epoch < cfg.warmup_epochs:
            warmup_lr = cfg.learning_rate * (epoch + 1) / cfg.warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = warmup_lr
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary of average metrics
        """
        self.model.train()
        
        losses = defaultdict(AverageMeter)
        all_preds = []
        all_labels = []
        
        # Progress bar
        if self.is_main_process and HAS_TQDM:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        else:
            pbar = train_loader
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = self._move_batch_to_device(batch)
            
            # Extract components (aligned with collate_ethau output)
            static_data = batch['static']
            dynamic_data = batch['dynamic']
            target_indices = batch['target_indices']
            labels = batch['labels']
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            amp_context = autocast() if self.use_amp else nullcontext()
            
            with amp_context:
                # Main forward pass
                outputs = self.model(
                    static_data=static_data,
                    dynamic_data=dynamic_data,
                    target_indices=target_indices
                )
                
                # Augmented forward pass if available
                aug_outputs = None
                if 'aug_static' in batch:
                    aug_outputs = self.model(
                        static_data=batch['aug_static'],
                        dynamic_data=batch['aug_dynamic'],
                        target_indices=target_indices
                    )
                
                # Compute loss
                loss, loss_dict = self.loss_computer.compute(
                    outputs, labels, aug_outputs
                )
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.training.clip_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.clip_grad_norm
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                if self.config.training.clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.clip_grad_norm
                    )
                
                self.optimizer.step()
            
            # Record losses
            batch_size = labels.size(0)
            for key, value in loss_dict.items():
                losses[key].update(value, batch_size)
            
            # Record predictions
            with torch.no_grad():
                preds = outputs['logits'].argmax(dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
            
            # Update progress bar
            self.global_step += 1
            if self.is_main_process and HAS_TQDM:
                pbar.set_postfix({
                    'loss': f"{losses['total_loss'].avg:.4f}",
                    'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
                })
        
        # Aggregate metrics
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        
        avg_metrics = {key: meter.avg for key, meter in losses.items()}
        avg_metrics['accuracy'] = accuracy_score(all_labels, all_preds)
        avg_metrics['f1_macro'] = f1_score(
            all_labels, all_preds, average='macro', zero_division=0
        )
        
        return avg_metrics
    
    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        compute_uncertainty: bool = True,
        mc_samples: int = DEFAULT_MC_SAMPLES,
        phase: str = "Validation"
    ) -> EvaluationMetrics:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: Data loader for evaluation
            compute_uncertainty: Whether to compute uncertainty
            mc_samples: Number of Monte Carlo samples
            phase: Phase name for logging
            
        Returns:
            EvaluationMetrics object
        """
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        all_epistemic = []
        all_aleatoric = []
        total_loss = 0.0
        num_samples = 0
        
        # Progress bar
        if self.is_main_process and HAS_TQDM:
            pbar = tqdm(data_loader, desc=f"[{phase}]")
        else:
            pbar = data_loader
        
        for batch in pbar:
            batch = self._move_batch_to_device(batch)
            
            static_data = batch['static']
            dynamic_data = batch['dynamic']
            target_indices = batch['target_indices']
            labels = batch['labels']
            
            batch_size = labels.size(0)
            
            if compute_uncertainty and self.config.static_encoder.use_bayesian:
                # Monte Carlo Dropout
                probs, epistemic, aleatoric = self._mc_inference(
                    static_data, dynamic_data, target_indices, mc_samples
                )
                logits = torch.log(probs + 1e-10)
            else:
                outputs = self.model(
                    static_data=static_data,
                    dynamic_data=dynamic_data,
                    target_indices=target_indices,
                    return_uncertainty=True
                )
                probs = outputs['probs']
                epistemic = outputs.get('epistemic_uncertainty')
                aleatoric = outputs.get('aleatoric_uncertainty')
                logits = outputs['logits']
            
            # Compute loss
            loss = F.cross_entropy(logits, labels)
            total_loss += loss.item() * batch_size
            num_samples += batch_size
            
            # Collect results
            preds = probs.argmax(dim=1)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            
            if epistemic is not None:
                all_epistemic.append(epistemic.cpu().numpy())
            if aleatoric is not None:
                all_aleatoric.append(aleatoric.cpu().numpy())
        
        # Concatenate results
        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_preds)
        y_prob = np.concatenate(all_probs)
        
        epistemic = np.concatenate(all_epistemic) if all_epistemic else None
        aleatoric = np.concatenate(all_aleatoric) if all_aleatoric else None
        
        # Compute metrics
        metrics = self.metrics_computer.compute_all(
            y_true, y_pred, y_prob,
            epistemic=epistemic,
            aleatoric=aleatoric,
            loss=total_loss / num_samples,
            compute_ci=self.is_main_process
        )
        
        return metrics
    
    def _mc_inference(
        self,
        static_data: Dict[str, torch.Tensor],
        dynamic_data: Dict[str, Any],
        target_indices: torch.Tensor,
        n_samples: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Monte Carlo inference for uncertainty estimation.
        
        Args:
            static_data: Static graph data
            dynamic_data: Dynamic graph data
            target_indices: Target node indices
            n_samples: Number of MC samples
            
        Returns:
            Tuple of (mean_probs, epistemic_uncertainty, aleatoric_uncertainty)
        """
        # Enable dropout for MC sampling
        def enable_dropout(module):
            if isinstance(module, nn.Dropout):
                module.train()
        
        self.model.apply(enable_dropout)
        
        # Collect MC samples
        mc_probs = []
        
        for _ in range(n_samples):
            outputs = self.model(
                static_data=static_data,
                dynamic_data=dynamic_data,
                target_indices=target_indices,
                return_uncertainty=False
            )
            probs = F.softmax(outputs['logits'], dim=-1)
            mc_probs.append(probs)
        
        # Stack samples [n_samples, batch_size, n_classes]
        mc_probs = torch.stack(mc_probs, dim=0)
        
        # Mean prediction
        mean_probs = mc_probs.mean(dim=0)
        
        # Epistemic uncertainty (variance across MC samples)
        epistemic = mc_probs.var(dim=0).sum(dim=-1)
        
        # Aleatoric uncertainty (predictive entropy)
        aleatoric = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=-1)
        
        return mean_probs, epistemic, aleatoric
    
    def fit_calibration(self, val_loader: DataLoader) -> None:
        """
        Fit non-parametric calibration methods on validation data.
        
        Fits histogram binning and isotonic regression.
        """
        self.model.eval()
        
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                batch = self._move_batch_to_device(batch)
                
                outputs = self.model(
                    static_data=batch['static'],
                    dynamic_data=batch['dynamic'],
                    target_indices=batch['target_indices']
                )
                
                probs = outputs['probs']
                all_probs.append(probs)
                all_labels.append(batch['labels'])
        
        all_probs = torch.cat(all_probs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # Fit calibration methods
        if hasattr(self.base_model, 'calibration'):
            self.base_model.calibration.fit_histogram(all_probs, all_labels)
            self.base_model.calibration.fit_isotonic(all_probs, all_labels)
            
            if self.is_main_process:
                self.logger.info("Calibration methods fitted on validation data")
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader
    ) -> Dict[str, Any]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            
        Returns:
            Training results dictionary
        """
        cfg = self.config.training
        
        if self.is_main_process:
            self.logger.info(f"Starting training for {cfg.epochs} epochs")
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, cfg.epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Learning rate warmup
            self._apply_warmup(epoch)
            
            # Train epoch
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Record training metrics
            for key, value in train_metrics.items():
                self.train_history[key].append(value)
            
            # Validation
            if (epoch + 1) % cfg.val_every == 0:
                val_metrics = self.evaluate(
                    val_loader,
                    compute_uncertainty=True,
                    phase="Validation"
                )
                
                # Record validation metrics
                self.val_history['loss'].append(val_metrics.loss)
                self.val_history['f1_macro'].append(val_metrics.f1_macro)
                self.val_history['ece'].append(val_metrics.ece)
                self.val_history['accuracy'].append(val_metrics.accuracy)
                
                # Scheduler step
                if self.scheduler is not None and epoch >= cfg.warmup_epochs:
                    if isinstance(
                        self.scheduler,
                        torch.optim.lr_scheduler.ReduceLROnPlateau
                    ):
                        self.scheduler.step(val_metrics.f1_macro)
                    else:
                        self.scheduler.step()
                
                # Check for improvement
                improved = self.early_stopping(val_metrics.f1_macro, epoch)
                
                if improved:
                    self.best_metric = val_metrics.f1_macro
                    self.best_epoch = epoch
                    
                    if self.is_main_process:
                        self.save_checkpoint(is_best=True)
                
                # Logging
                if self.is_main_process:
                    epoch_time = time.time() - epoch_start
                    self.logger.info(
                        f"Epoch {epoch} [{epoch_time:.1f}s] | "
                        f"Train Loss: {train_metrics['total_loss']:.4f} | "
                        f"Val F1: {val_metrics.f1_macro:.4f} | "
                        f"Val ECE: {val_metrics.ece:.4f} | "
                        f"Best: {self.best_metric:.4f} @ {self.best_epoch}"
                    )
                
                # Early stopping check
                if cfg.early_stopping and self.early_stopping.should_stop:
                    if self.is_main_process:
                        self.logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            # Periodic checkpoint
            if self.is_main_process and (epoch + 1) % cfg.save_every == 0:
                self.save_checkpoint(is_best=False)
        
        # Fit calibration on validation set
        if self.is_main_process:
            self.fit_calibration(val_loader)
        
        total_time = time.time() - start_time
        
        if self.is_main_process:
            self.logger.info(
                f"Training completed in {total_time / 3600:.2f} hours"
            )
        
        return {
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history),
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'total_time': total_time
        }
    
    def save_checkpoint(self, is_best: bool = False) -> str:
        """Save model checkpoint."""
        model_state = (
            self.model.module.state_dict()
            if hasattr(self.model, 'module')
            else self.model.state_dict()
        )
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'config': self.config.to_dict(),
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history)
        }
        
        checkpoint_dir = Path(self.config.system.checkpoint_dir)
        checkpoint_dir.mkdir(exist_ok=True, parents=True)
        
        if is_best:
            path = checkpoint_dir / f"{self.config.system.experiment_name}_best.pth"
        else:
            path = checkpoint_dir / (
                f"{self.config.system.experiment_name}_epoch{self.current_epoch}.pth"
            )
        
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved: {path}")
        
        return str(path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        model = (
            self.model.module if hasattr(self.model, 'module') else self.model
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint['best_metric']
        self.best_epoch = checkpoint['best_epoch']
        self.train_history = defaultdict(list, checkpoint.get('train_history', {}))
        self.val_history = defaultdict(list, checkpoint.get('val_history', {}))
        
        self.logger.info(
            f"Loaded checkpoint from {path}, resuming from epoch {self.current_epoch}"
        )
    
    def predict(
        self,
        data_loader: DataLoader,
        compute_uncertainty: bool = True,
        mc_samples: int = DEFAULT_MC_SAMPLES
    ) -> Dict[str, np.ndarray]:
        """
        Generate predictions for a dataset.
        
        Args:
            data_loader: Data loader
            compute_uncertainty: Whether to compute uncertainty
            mc_samples: Number of MC samples
            
        Returns:
            Dictionary with predictions, probabilities, and uncertainties
        """
        self.model.eval()
        
        all_preds = []
        all_probs = []
        all_epistemic = []
        all_aleatoric = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting"):
                batch = self._move_batch_to_device(batch)
                
                if compute_uncertainty and self.config.static_encoder.use_bayesian:
                    probs, epistemic, aleatoric = self._mc_inference(
                        batch['static'],
                        batch['dynamic'],
                        batch['target_indices'],
                        mc_samples
                    )
                else:
                    outputs = self.model(
                        static_data=batch['static'],
                        dynamic_data=batch['dynamic'],
                        target_indices=batch['target_indices']
                    )
                    probs = outputs['probs']
                    epistemic = outputs.get('epistemic_uncertainty')
                    aleatoric = outputs.get('aleatoric_uncertainty')
                
                preds = probs.argmax(dim=1)
                
                all_preds.append(preds.cpu().numpy())
                all_probs.append(probs.cpu().numpy())
                
                if epistemic is not None:
                    all_epistemic.append(epistemic.cpu().numpy())
                if aleatoric is not None:
                    all_aleatoric.append(aleatoric.cpu().numpy())
        
        results = {
            'predictions': np.concatenate(all_preds),
            'probabilities': np.concatenate(all_probs)
        }
        
        if all_epistemic:
            results['epistemic_uncertainty'] = np.concatenate(all_epistemic)
        if all_aleatoric:
            results['aleatoric_uncertainty'] = np.concatenate(all_aleatoric)
        
        return results
    
    def analyze_errors(
        self,
        data_loader: DataLoader,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze prediction errors with visualizations.
        
        Args:
            data_loader: Data loader
            output_dir: Directory for saving visualizations
            
        Returns:
            Error analysis dictionary
        """
        metrics = self.evaluate(
            data_loader,
            compute_uncertainty=True,
            phase="Error Analysis"
        )
        
        analysis = {
            'confusion_matrix': metrics.confusion_matrix,
            'per_class_precision': metrics.per_class_precision,
            'per_class_recall': metrics.per_class_recall,
            'per_class_f1': metrics.per_class_f1,
            'ece': metrics.ece,
            'mce': metrics.mce,
            'uncertainty_error_correlation': metrics.uncertainty_error_correlation
        }
        
        # Log per-class metrics
        if self.is_main_process:
            self.logger.info("Per-class Performance:")
            for i, name in enumerate(self.metrics_computer.class_names):
                if i < len(metrics.per_class_f1):
                    self.logger.info(
                        f"  {name}: P={metrics.per_class_precision[i]:.4f}, "
                        f"R={metrics.per_class_recall[i]:.4f}, "
                        f"F1={metrics.per_class_f1[i]:.4f}"
                    )
        
        # Generate visualizations if output directory provided
        if output_dir is not None and self.is_main_process:
            self._generate_visualizations(metrics, output_dir)
        
        return analysis
    
    def _generate_visualizations(
        self,
        metrics: EvaluationMetrics,
        output_dir: str
    ) -> None:
        """Generate visualization plots."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
            
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True, parents=True)
            
            # Confusion matrix
            if metrics.confusion_matrix is not None:
                fig, ax = plt.subplots(figsize=(10, 8))
                
                im = ax.imshow(metrics.confusion_matrix, cmap='Blues')
                
                # Labels
                class_names = self.metrics_computer.class_names
                ax.set_xticks(range(len(class_names)))
                ax.set_yticks(range(len(class_names)))
                ax.set_xticklabels(class_names, rotation=45, ha='right')
                ax.set_yticklabels(class_names)
                
                # Annotations
                for i in range(len(class_names)):
                    for j in range(len(class_names)):
                        text = ax.text(
                            j, i, metrics.confusion_matrix[i, j],
                            ha='center', va='center', color='black'
                        )
                
                ax.set_xlabel('Predicted', fontsize=12)
                ax.set_ylabel('True', fontsize=12)
                ax.set_title('Confusion Matrix', fontsize=14)
                
                plt.colorbar(im)
                plt.tight_layout()
                plt.savefig(
                    output_path / 'confusion_matrix.png',
                    dpi=300, bbox_inches='tight'
                )
                plt.close()
            
            # Training curves
            if self.train_history and self.val_history:
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                
                # Loss
                ax = axes[0]
                if 'total_loss' in self.train_history:
                    ax.plot(self.train_history['total_loss'], label='Train')
                if 'loss' in self.val_history:
                    val_epochs = list(range(
                        0, len(self.val_history['loss']) * self.config.training.val_every,
                        self.config.training.val_every
                    ))
                    ax.plot(val_epochs, self.val_history['loss'], label='Val')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('Loss')
                ax.set_title('Training Loss')
                ax.legend()
                
                # F1 Score
                ax = axes[1]
                if 'f1_macro' in self.train_history:
                    ax.plot(self.train_history['f1_macro'], label='Train')
                if 'f1_macro' in self.val_history:
                    val_epochs = list(range(
                        0, len(self.val_history['f1_macro']) * self.config.training.val_every,
                        self.config.training.val_every
                    ))
                    ax.plot(val_epochs, self.val_history['f1_macro'], label='Val')
                ax.set_xlabel('Epoch')
                ax.set_ylabel('F1 Score')
                ax.set_title('F1 Score')
                ax.legend()
                
                plt.tight_layout()
                plt.savefig(
                    output_path / 'training_curves.png',
                    dpi=300, bbox_inches='tight'
                )
                plt.close()
            
            self.logger.info(f"Visualizations saved to {output_dir}")
            
        except ImportError:
            self.logger.warning("matplotlib not available for visualization")


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    'AverageMeter',
    'EarlyStopping',
    'EvaluationMetrics',
    'MetricsComputer',
    'LossComputer',
    'ETHAUTrainer'
]