#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ETHAU: Ethereum Transaction Heterogeneous Analysis with Uncertainty

A dual-perspective graph neural network framework for Ethereum account 
de-anonymization with Bayesian uncertainty quantification and adaptive calibration.

This main entry point provides:
- Distributed multi-GPU training support
- Comprehensive evaluation with uncertainty quantification
- Adaptive calibration pipeline
- IEEE TIFS reproducibility standards compliance

Authors: [Authors]
Affiliation: University of Electronic Science and Technology of China (UESTC)

Usage:
    Single GPU:
        python ethau.py --config configs/default.yaml
    
    Multi-GPU Distributed:
        torchrun --nproc_per_node=4 ethau.py --config configs/default.yaml --distributed
    
    Evaluation Only:
        python ethau.py --config configs/default.yaml --mode eval --checkpoint path/to/model.pth
"""

import os
import sys
import time
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import GradScaler, autocast
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)

# Local imports
from config import (
    ETHAUConfig, 
    build_config, 
    parse_args,
    setup_logging
)
from data_processor import (
    ETHAUDataset,
    collate_ethau,
    create_dataloaders,
    ACCOUNT_TYPE_NAMES,
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM
)

# Framework version
__version__ = "1.0.0"

# Configure warnings
warnings.filterwarnings('ignore', category=UserWarning)


# =============================================================================
# Reproducibility Utilities
# =============================================================================

def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility across all random sources.
    
    Args:
        seed: Random seed value
        deterministic: Enable deterministic algorithms (may impact performance)
    """
    import random
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Enable deterministic algorithms where available
        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError:
                # Some operations don't have deterministic implementations
                pass
    else:
        torch.backends.cudnn.benchmark = True


def get_device(config: ETHAUConfig, local_rank: int = 0) -> torch.device:
    """
    Get the appropriate device for training/inference.
    
    Args:
        config: ETHAU configuration
        local_rank: Local rank for distributed training
        
    Returns:
        torch.device instance
    """
    if torch.cuda.is_available():
        if config.system.distributed:
            device = torch.device(f'cuda:{local_rank}')
        else:
            device = torch.device(f'cuda:{config.system.gpu_ids[0]}')
    else:
        device = torch.device('cpu')
    
    return device


# =============================================================================
# Distributed Training Utilities
# =============================================================================

def setup_distributed(config: ETHAUConfig) -> Tuple[int, int, bool]:
    """
    Initialize distributed training environment.
    
    Args:
        config: ETHAU configuration
        
    Returns:
        Tuple of (local_rank, world_size, is_main_process)
    """
    if not config.system.distributed:
        return 0, 1, True
    
    # Get distributed environment variables
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    # Initialize process group
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend=config.system.backend,
            init_method='env://'
        )
    
    # Set device for this process
    torch.cuda.set_device(local_rank)
    
    is_main_process = local_rank == 0
    
    return local_rank, world_size, is_main_process


def cleanup_distributed() -> None:
    """Clean up distributed training resources."""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def reduce_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """
    Reduce tensor across all processes for distributed training.
    
    Args:
        tensor: Tensor to reduce
        world_size: Number of processes
        
    Returns:
        Reduced tensor (averaged)
    """
    if world_size == 1:
        return tensor
    
    rt = tensor.clone()
    torch.distributed.all_reduce(rt, op=torch.distributed.ReduceOp.SUM)
    rt /= world_size
    
    return rt


# =============================================================================
# Metrics and Evaluation
# =============================================================================

class MetricsComputer:
    """
    Comprehensive metrics computation for ETHAU evaluation.
    
    Computes all metrics required for IEEE TIFS submission including:
    - Classification metrics (accuracy, precision, recall, F1, AUC)
    - Calibration metrics (ECE, MCE)
    - Uncertainty metrics (correlation with errors)
    - Confidence intervals via bootstrap
    """
    
    def __init__(
        self,
        num_classes: int = 6,
        class_names: Optional[List[str]] = None,
        confidence_level: float = 0.95,
        bootstrap_samples: int = 1000
    ):
        """
        Initialize metrics computer.
        
        Args:
            num_classes: Number of classes
            class_names: Names of classes for reporting
            confidence_level: Confidence level for intervals (default: 0.95)
            bootstrap_samples: Number of bootstrap samples for CI computation
        """
        self.num_classes = num_classes
        self.class_names = class_names or [ACCOUNT_TYPE_NAMES.get(i, f'Class_{i}') for i in range(num_classes)]
        self.confidence_level = confidence_level
        self.bootstrap_samples = bootstrap_samples
    
    def compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute comprehensive classification metrics.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities [N, C]
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Overall metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        per_class_precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        for i, name in enumerate(self.class_names):
            if i < len(per_class_f1):
                metrics[f'f1_{name}'] = per_class_f1[i]
                metrics[f'precision_{name}'] = per_class_precision[i]
                metrics[f'recall_{name}'] = per_class_recall[i]
        
        # AUC metrics (one-vs-rest)
        try:
            if y_prob.shape[1] == self.num_classes:
                metrics['auc_macro'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average='macro'
                )
                metrics['auc_weighted'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average='weighted'
                )
        except ValueError:
            # Handle cases where some classes are missing
            metrics['auc_macro'] = 0.0
            metrics['auc_weighted'] = 0.0
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        
        return metrics
    
    def compute_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 15
    ) -> Dict[str, float]:
        """
        Compute calibration metrics (ECE and MCE).
        
        Args:
            y_true: Ground truth labels
            y_prob: Prediction probabilities [N, C]
            n_bins: Number of bins for calibration
            
        Returns:
            Dictionary with ECE and MCE values
        """
        # Get predicted class and confidence
        confidences = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
        accuracies = (predictions == y_true).astype(float)
        
        # Compute ECE (Expected Calibration Error)
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        mce = 0.0
        
        for i in range(n_bins):
            bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            
            if np.sum(in_bin) > 0:
                bin_accuracy = np.mean(accuracies[in_bin])
                bin_confidence = np.mean(confidences[in_bin])
                bin_size = np.sum(in_bin) / len(y_true)
                
                calibration_error = np.abs(bin_accuracy - bin_confidence)
                ece += bin_size * calibration_error
                mce = max(mce, calibration_error)
        
        return {
            'ece': ece,
            'mce': mce
        }
    
    def compute_uncertainty_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epistemic_uncertainty: np.ndarray,
        aleatoric_uncertainty: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute uncertainty-related metrics.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            epistemic_uncertainty: Epistemic uncertainty estimates
            aleatoric_uncertainty: Aleatoric uncertainty estimates (optional)
            
        Returns:
            Dictionary of uncertainty metrics
        """
        metrics = {}
        
        # Compute errors
        errors = (y_pred != y_true).astype(float)
        
        # Epistemic uncertainty correlation with errors (paper: 0.745)
        if len(np.unique(errors)) > 1 and len(np.unique(epistemic_uncertainty)) > 1:
            correlation, p_value = stats.pearsonr(epistemic_uncertainty, errors)
            metrics['epistemic_error_correlation'] = correlation
            metrics['epistemic_error_pvalue'] = p_value
        else:
            metrics['epistemic_error_correlation'] = 0.0
            metrics['epistemic_error_pvalue'] = 1.0
        
        # Total uncertainty
        total_uncertainty = epistemic_uncertainty
        if aleatoric_uncertainty is not None:
            total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
            
            # Aleatoric uncertainty statistics
            metrics['aleatoric_mean'] = float(np.mean(aleatoric_uncertainty))
            metrics['aleatoric_std'] = float(np.std(aleatoric_uncertainty))
        
        # Epistemic uncertainty statistics
        metrics['epistemic_mean'] = float(np.mean(epistemic_uncertainty))
        metrics['epistemic_std'] = float(np.std(epistemic_uncertainty))
        
        return metrics
    
    def compute_selective_prediction(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        uncertainty: np.ndarray,
        thresholds: Optional[List[float]] = None
    ) -> Dict[str, List[float]]:
        """
        Compute selective prediction metrics at various uncertainty thresholds.
        
        Paper reports: 61.37% coverage at threshold 0.025 achieves 99.95% F1-score.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            uncertainty: Uncertainty estimates
            thresholds: List of uncertainty thresholds
            
        Returns:
            Dictionary with coverage and accuracy at each threshold
        """
        if thresholds is None:
            thresholds = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]
        
        results = {
            'thresholds': thresholds,
            'coverage': [],
            'accuracy': [],
            'f1_score': []
        }
        
        for threshold in thresholds:
            # Select samples with uncertainty below threshold
            mask = uncertainty <= threshold
            coverage = np.mean(mask)
            
            if np.sum(mask) > 0:
                accuracy = accuracy_score(y_true[mask], y_pred[mask])
                f1 = f1_score(y_true[mask], y_pred[mask], average='macro', zero_division=0)
            else:
                accuracy = 0.0
                f1 = 0.0
            
            results['coverage'].append(float(coverage))
            results['accuracy'].append(float(accuracy))
            results['f1_score'].append(float(f1))
        
        return results
    
    def compute_confidence_intervals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        metric_fn: callable,
        **metric_kwargs
    ) -> Tuple[float, float, float]:
        """
        Compute confidence intervals via bootstrap.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            metric_fn: Metric function to compute
            **metric_kwargs: Additional arguments for metric function
            
        Returns:
            Tuple of (point_estimate, ci_lower, ci_upper)
        """
        n_samples = len(y_true)
        bootstrap_scores = []
        
        for _ in range(self.bootstrap_samples):
            # Bootstrap sample
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            score = metric_fn(y_true[indices], y_pred[indices], **metric_kwargs)
            bootstrap_scores.append(score)
        
        bootstrap_scores = np.array(bootstrap_scores)
        point_estimate = metric_fn(y_true, y_pred, **metric_kwargs)
        
        # Compute percentile confidence intervals
        alpha = 1 - self.confidence_level
        ci_lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
        ci_upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
        
        return point_estimate, ci_lower, ci_upper
    
    def compute_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        epistemic_uncertainty: Optional[np.ndarray] = None,
        aleatoric_uncertainty: Optional[np.ndarray] = None,
        compute_ci: bool = True
    ) -> Dict[str, Any]:
        """
        Compute all metrics for comprehensive evaluation.
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities
            epistemic_uncertainty: Epistemic uncertainty estimates
            aleatoric_uncertainty: Aleatoric uncertainty estimates
            compute_ci: Whether to compute confidence intervals
            
        Returns:
            Comprehensive metrics dictionary
        """
        metrics = {}
        
        # Classification metrics
        metrics.update(self.compute_classification_metrics(y_true, y_pred, y_prob))
        
        # Calibration metrics
        metrics.update(self.compute_calibration_metrics(y_true, y_prob))
        
        # Uncertainty metrics
        if epistemic_uncertainty is not None:
            metrics.update(self.compute_uncertainty_metrics(
                y_true, y_pred, epistemic_uncertainty, aleatoric_uncertainty
            ))
            
            # Selective prediction
            total_uncertainty = epistemic_uncertainty
            if aleatoric_uncertainty is not None:
                total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
            
            metrics['selective_prediction'] = self.compute_selective_prediction(
                y_true, y_pred, total_uncertainty
            )
        
        # Confidence intervals for key metrics
        if compute_ci:
            f1_point, f1_lower, f1_upper = self.compute_confidence_intervals(
                y_true, y_pred, 
                lambda yt, yp: f1_score(yt, yp, average='macro', zero_division=0)
            )
            metrics['f1_macro_ci'] = {
                'point': f1_point,
                'lower': f1_lower,
                'upper': f1_upper,
                'confidence_level': self.confidence_level
            }
        
        return metrics


# =============================================================================
# Training Engine
# =============================================================================

class ETHAUTrainer:
    """
    Training engine for ETHAU framework.
    
    Supports distributed training, mixed precision, checkpointing,
    and comprehensive logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: ETHAUConfig,
        device: torch.device,
        local_rank: int = 0,
        world_size: int = 1,
        is_main_process: bool = True
    ):
        """
        Initialize trainer.
        
        Args:
            model: ETHAU model instance
            config: ETHAU configuration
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
        
        # Wrap model for distributed training
        if config.system.distributed and world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True
            )
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if config.training.use_amp else None
        
        # Metrics computer
        self.metrics_computer = MetricsComputer(
            num_classes=config.data.num_classes,
            confidence_level=config.evaluation.confidence_level,
            bootstrap_samples=config.evaluation.bootstrap_samples
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0
        self.early_stopping_counter = 0
        
        # History tracking
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)
        
        # Logger
        self.logger = logging.getLogger('ETHAU.trainer')
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on configuration."""
        cfg = self.config.training
        
        # Get base model for parameter access
        model = self.model.module if hasattr(self.model, 'module') else self.model
        
        if cfg.optimizer.lower() == 'adam':
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=cfg.learning_rate,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay
            )
        elif cfg.optimizer.lower() == 'adamw':
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=cfg.learning_rate,
                betas=cfg.betas,
                eps=cfg.eps,
                weight_decay=cfg.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")
        
        return optimizer
    
    def _create_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        cfg = self.config.training
        
        if not cfg.use_scheduler:
            return None
        
        if cfg.scheduler_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.epochs - cfg.warmup_epochs,
                eta_min=cfg.min_lr
            )
        elif cfg.scheduler_type == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif cfg.scheduler_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=10,
                min_lr=cfg.min_lr
            )
        else:
            return None
        
        return scheduler
    
    def _compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        aug_outputs: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute unified loss function.
        
        L_total = L_cls + λ_KL * L_KL + λ_contrast * L_contrast
        
        Args:
            outputs: Model outputs dictionary
            labels: Ground truth labels
            aug_outputs: Augmented view outputs for contrastive loss
            
        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        cfg = self.config.training
        loss_dict = {}
        
        # Classification loss
        logits = outputs['logits']
        cls_loss = F.cross_entropy(logits, labels)
        loss_dict['cls_loss'] = cls_loss.item()
        
        total_loss = cfg.lambda_cls * cls_loss
        
        # KL divergence loss (for Bayesian layers)
        if 'kl_loss' in outputs and outputs['kl_loss'] is not None:
            kl_loss = outputs['kl_loss']
            loss_dict['kl_loss'] = kl_loss.item()
            total_loss = total_loss + cfg.lambda_kl * kl_loss
        
        # Contrastive loss
        if aug_outputs is not None and 'embeddings' in outputs and 'embeddings' in aug_outputs:
            contrastive_loss = self._compute_contrastive_loss(
                outputs['embeddings'],
                aug_outputs['embeddings'],
                temperature=self.config.contrastive.temperature
            )
            loss_dict['contrastive_loss'] = contrastive_loss.item()
            total_loss = total_loss + cfg.lambda_contrast * contrastive_loss
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def _compute_contrastive_loss(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        temperature: float = 0.07
    ) -> torch.Tensor:
        """
        Compute InfoNCE contrastive loss.
        
        Args:
            z1: Embeddings from original view [B, D]
            z2: Embeddings from augmented view [B, D]
            temperature: Temperature parameter (paper: τ = 0.07)
            
        Returns:
            Contrastive loss value
        """
        # Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        batch_size = z1.size(0)
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(z1, z2.t()) / temperature
        
        # Labels: positive pairs are on diagonal
        labels = torch.arange(batch_size, device=z1.device)
        
        # Cross-entropy loss (symmetric)
        loss_12 = F.cross_entropy(sim_matrix, labels)
        loss_21 = F.cross_entropy(sim_matrix.t(), labels)
        
        return (loss_12 + loss_21) / 2
    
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
            Dictionary of average metrics for the epoch
        """
        self.model.train()
        
        epoch_losses = defaultdict(list)
        num_batches = len(train_loader)
        
        for batch_idx, batch in enumerate(train_loader):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Get labels
            labels = batch['labels']
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with autocast(enabled=self.config.training.use_amp):
                # Forward pass on original data
                outputs = self.model(
                    static_data=batch['static'],
                    dynamic_data=batch['dynamic'],
                    target_indices=batch['target_indices']
                )
                
                # Forward pass on augmented data if available
                aug_outputs = None
                if 'aug_static' in batch:
                    aug_outputs = self.model(
                        static_data=batch['aug_static'],
                        dynamic_data=batch['aug_dynamic'],
                        target_indices=batch['target_indices']
                    )
                
                # Compute loss
                loss, loss_dict = self._compute_loss(outputs, labels, aug_outputs)
            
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
            for key, value in loss_dict.items():
                epoch_losses[key].append(value)
            
            # Logging
            self.global_step += 1
            if self.is_main_process and batch_idx % self.config.system.log_every == 0:
                self.logger.info(
                    f"Epoch {epoch} [{batch_idx}/{num_batches}] "
                    f"Loss: {loss_dict['total_loss']:.4f} "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )
        
        # Compute epoch averages
        avg_metrics = {key: np.mean(values) for key, values in epoch_losses.items()}
        
        return avg_metrics
    
    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        compute_uncertainty: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: Data loader for evaluation
            compute_uncertainty: Whether to compute uncertainty estimates
            
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        all_epistemic = []
        all_aleatoric = []
        total_loss = 0.0
        num_samples = 0
        
        for batch in data_loader:
            batch = self._move_batch_to_device(batch)
            labels = batch['labels']
            
            # Forward pass
            if compute_uncertainty and self.config.static_encoder.use_bayesian:
                # Monte Carlo sampling for uncertainty
                outputs = self._mc_forward(batch)
            else:
                outputs = self.model(
                    static_data=batch['static'],
                    dynamic_data=batch['dynamic'],
                    target_indices=batch['target_indices']
                )
            
            # Compute loss
            loss, _ = self._compute_loss(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            num_samples += labels.size(0)
            
            # Collect predictions
            probs = F.softmax(outputs['logits'], dim=1)
            preds = probs.argmax(dim=1)
            
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            
            # Collect uncertainty estimates
            if compute_uncertainty:
                if 'epistemic_uncertainty' in outputs:
                    all_epistemic.append(outputs['epistemic_uncertainty'].cpu().numpy())
                if 'aleatoric_uncertainty' in outputs:
                    all_aleatoric.append(outputs['aleatoric_uncertainty'].cpu().numpy())
        
        # Concatenate results
        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_preds)
        y_prob = np.concatenate(all_probs)
        
        epistemic = np.concatenate(all_epistemic) if all_epistemic else None
        aleatoric = np.concatenate(all_aleatoric) if all_aleatoric else None
        
        # Compute metrics
        metrics = self.metrics_computer.compute_all_metrics(
            y_true, y_pred, y_prob,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            compute_ci=self.is_main_process
        )
        
        metrics['loss'] = total_loss / num_samples
        
        return metrics
    
    def _mc_forward(
        self,
        batch: Dict[str, Any],
        num_samples: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Monte Carlo forward pass for uncertainty estimation.
        
        Args:
            batch: Input batch
            num_samples: Number of MC samples (default from config)
            
        Returns:
            Outputs with uncertainty estimates
        """
        if num_samples is None:
            num_samples = self.config.uncertainty.mc_samples
        
        # Enable dropout for MC sampling
        def enable_dropout(module):
            if isinstance(module, nn.Dropout):
                module.train()
        
        self.model.apply(enable_dropout)
        
        # Collect MC samples
        mc_logits = []
        for _ in range(num_samples):
            outputs = self.model(
                static_data=batch['static'],
                dynamic_data=batch['dynamic'],
                target_indices=batch['target_indices']
            )
            mc_logits.append(outputs['logits'])
        
        # Stack MC samples [num_samples, batch_size, num_classes]
        mc_logits = torch.stack(mc_logits, dim=0)
        mc_probs = F.softmax(mc_logits, dim=-1)
        
        # Mean prediction
        mean_logits = mc_logits.mean(dim=0)
        mean_probs = mc_probs.mean(dim=0)
        
        # Epistemic uncertainty (model uncertainty)
        # Computed as variance of predictions across MC samples
        epistemic = mc_probs.var(dim=0).sum(dim=-1)
        
        # Aleatoric uncertainty (data uncertainty)
        # Computed from mean predictive entropy
        aleatoric = -(mean_probs * torch.log(mean_probs + 1e-10)).sum(dim=-1)
        
        outputs = {
            'logits': mean_logits,
            'epistemic_uncertainty': epistemic,
            'aleatoric_uncertainty': aleatoric
        }
        
        if hasattr(self.model, 'module'):
            if hasattr(self.model.module, 'kl_loss'):
                outputs['kl_loss'] = self.model.module.kl_loss()
        else:
            if hasattr(self.model, 'kl_loss'):
                outputs['kl_loss'] = self.model.kl_loss()
        
        return outputs
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch data to the appropriate device."""
        def move_tensor(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device, non_blocking=True)
            elif isinstance(x, dict):
                return {k: move_tensor(v) for k, v in x.items()}
            elif isinstance(x, list):
                return [move_tensor(item) for item in x]
            return x
        
        return move_tensor(batch)
    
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
            Training history and best metrics
        """
        cfg = self.config.training
        
        self.logger.info(f"Starting training for {cfg.epochs} epochs")
        start_time = time.time()
        
        for epoch in range(self.current_epoch, cfg.epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            # Learning rate warmup
            if epoch < cfg.warmup_epochs:
                warmup_lr = cfg.learning_rate * (epoch + 1) / cfg.warmup_epochs
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = warmup_lr
            
            # Train epoch
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Record training metrics
            for key, value in train_metrics.items():
                self.train_history[key].append(value)
            
            # Validation
            if (epoch + 1) % cfg.val_every == 0:
                val_metrics = self.evaluate(val_loader, compute_uncertainty=True)
                
                # Record validation metrics
                for key, value in val_metrics.items():
                    if isinstance(value, (int, float)):
                        self.val_history[key].append(value)
                
                # Learning rate scheduler step
                if self.scheduler is not None and epoch >= cfg.warmup_epochs:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics['f1_macro'])
                    else:
                        self.scheduler.step()
                
                # Check for best model
                current_metric = val_metrics['f1_macro']
                if current_metric > self.best_metric:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    self.early_stopping_counter = 0
                    
                    if self.is_main_process:
                        self.save_checkpoint(is_best=True)
                else:
                    self.early_stopping_counter += 1
                
                # Logging
                if self.is_main_process:
                    epoch_time = time.time() - epoch_start
                    self.logger.info(
                        f"Epoch {epoch} completed in {epoch_time:.1f}s | "
                        f"Train Loss: {train_metrics['total_loss']:.4f} | "
                        f"Val F1: {val_metrics['f1_macro']:.4f} | "
                        f"Val ECE: {val_metrics['ece']:.4f} | "
                        f"Best F1: {self.best_metric:.4f} @ Epoch {self.best_epoch}"
                    )
                
                # Early stopping
                if cfg.early_stopping and self.early_stopping_counter >= cfg.patience:
                    self.logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
            
            # Regular checkpoint
            if self.is_main_process and (epoch + 1) % cfg.save_every == 0:
                self.save_checkpoint(is_best=False)
        
        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time / 3600:.2f} hours")
        
        return {
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history),
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'total_time': total_time
        }
    
    def save_checkpoint(self, is_best: bool = False) -> str:
        """Save model checkpoint."""
        model_state = self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict()
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'config': self.config.to_dict(),
            'train_history': dict(self.train_history),
            'val_history': dict(self.val_history)
        }
        
        # Save checkpoint
        checkpoint_dir = Path(self.config.system.checkpoint_dir)
        checkpoint_dir.mkdir(exist_ok=True)
        
        if is_best:
            path = checkpoint_dir / f"{self.config.system.experiment_name}_best.pth"
        else:
            path = checkpoint_dir / f"{self.config.system.experiment_name}_epoch{self.current_epoch}.pth"
        
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved: {path}")
        
        return str(path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        model = self.model.module if hasattr(self.model, 'module') else self.model
        model.load_state_dict(checkpoint['model_state_dict'])
        
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint['best_metric']
        self.best_epoch = checkpoint['best_epoch']
        self.train_history = defaultdict(list, checkpoint.get('train_history', {}))
        self.val_history = defaultdict(list, checkpoint.get('val_history', {}))
        
        self.logger.info(f"Checkpoint loaded from {path}, resuming from epoch {self.current_epoch}")


# =============================================================================
# Results Export
# =============================================================================

def export_results(
    metrics: Dict[str, Any],
    config: ETHAUConfig,
    output_dir: str
) -> None:
    """
    Export results in formats suitable for paper submission.
    
    Args:
        metrics: Evaluation metrics
        config: Configuration
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save full metrics as JSON
    metrics_path = output_path / f"{config.system.experiment_name}_metrics.json"
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    serializable_metrics = convert_to_serializable(metrics)
    
    with open(metrics_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    
    # Generate LaTeX table for paper
    latex_path = output_path / f"{config.system.experiment_name}_table.tex"
    generate_latex_table(metrics, latex_path)
    
    logging.getLogger('ETHAU').info(f"Results exported to {output_dir}")


def generate_latex_table(metrics: Dict[str, Any], output_path: Path) -> None:
    """Generate LaTeX table for paper submission."""
    latex_content = r"""
\begin{table}[htbp]
\centering
\caption{ETHAU Performance on Ethereum Account De-anonymization}
\label{tab:results}
\begin{tabular}{lcc}
\toprule
\textbf{Metric} & \textbf{Value} & \textbf{95\% CI} \\
\midrule
"""
    
    # Add key metrics
    if 'f1_macro_ci' in metrics:
        ci = metrics['f1_macro_ci']
        latex_content += f"F1-Score (Macro) & {ci['point']*100:.2f}\\% & [{ci['lower']*100:.2f}, {ci['upper']*100:.2f}] \\\\\n"
    else:
        latex_content += f"F1-Score (Macro) & {metrics.get('f1_macro', 0)*100:.2f}\\% & - \\\\\n"
    
    latex_content += f"Accuracy & {metrics.get('accuracy', 0)*100:.2f}\\% & - \\\\\n"
    latex_content += f"AUC-ROC & {metrics.get('auc_macro', 0)*100:.2f}\\% & - \\\\\n"
    latex_content += f"ECE & {metrics.get('ece', 0):.4f} & - \\\\\n"
    
    if 'epistemic_error_correlation' in metrics:
        latex_content += f"Uncertainty-Error Corr. & {metrics['epistemic_error_correlation']:.3f} & - \\\\\n"
    
    latex_content += r"""
\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(output_path, 'w') as f:
        f.write(latex_content)


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Main execution function for ETHAU framework."""
    # Parse arguments and build configuration
    args = parse_args()
    config = build_config(args)
    
    # Setup distributed training
    local_rank, world_size, is_main_process = setup_distributed(config)
    
    # Setup logging (main process only)
    if is_main_process:
        logger = setup_logging(
            config.system.log_dir,
            config.system.experiment_name,
            level=getattr(logging, config.system.log_level)
        )
        logger.info(f"ETHAU Framework v{__version__}")
        logger.info(f"Experiment: {config.system.experiment_name}")
        logger.info(f"Configuration:\n{json.dumps(config.to_dict(), indent=2)}")
        
        # Save configuration
        config.save()
    else:
        logger = logging.getLogger('ETHAU')
        logger.setLevel(logging.WARNING)
    
    # Set random seed
    set_seed(config.system.seed, deterministic=config.system.deterministic)
    
    # Get device
    device = get_device(config, local_rank)
    if is_main_process:
        logger.info(f"Device: {device} | World Size: {world_size}")
    
    try:
        # Create data loaders
        if is_main_process:
            logger.info("Creating data loaders...")
        
        train_loader, val_loader, test_loader = create_dataloaders(
            data_root=config.data.data_root,
            batch_size=config.training.batch_size,
            num_workers=config.system.num_workers,
            num_time_steps=config.data.num_time_steps,
            use_augmentation=config.contrastive.enabled,
            augmentation_ratio=config.contrastive.aug_ratio,
            pin_memory=config.system.pin_memory,
            seed=config.system.seed
        )
        
        if is_main_process:
            logger.info(f"Dataset sizes - Train: {len(train_loader.dataset)}, "
                       f"Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")
        
        # Initialize model
        # Note: Import the actual model class when implemented
        # For now, we create a placeholder
        if is_main_process:
            logger.info("Initializing ETHAU model...")
        
        # Placeholder for model initialization
        # Replace with actual model import when models.py is created
        try:
            from models import ETHAUModel
            model = ETHAUModel(config)
        except ImportError:
            logger.warning("ETHAUModel not found. Please implement models.py")
            logger.info("Creating placeholder model for testing...")
            
            # Minimal placeholder model for structure validation
            class PlaceholderModel(nn.Module):
                def __init__(self, config):
                    super().__init__()
                    self.fc = nn.Linear(NODE_FEATURE_DIM, config.data.num_classes)
                    
                def forward(self, static_data, dynamic_data, target_indices):
                    x = static_data['x'][target_indices]
                    logits = self.fc(x)
                    return {'logits': logits, 'embeddings': x}
                
                def kl_loss(self):
                    return torch.tensor(0.0)
            
            model = PlaceholderModel(config)
        
        # Print model summary
        if is_main_process:
            num_params = sum(p.numel() for p in model.parameters())
            num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Model parameters: {num_params:,} total, {num_trainable:,} trainable")
        
        # Initialize trainer
        trainer = ETHAUTrainer(
            model=model,
            config=config,
            device=device,
            local_rank=local_rank,
            world_size=world_size,
            is_main_process=is_main_process
        )
        
        # Determine execution mode
        mode = getattr(args, 'mode', 'train')
        
        if mode == 'train':
            # Training mode
            if is_main_process:
                logger.info("Starting training...")
            
            training_results = trainer.fit(train_loader, val_loader)
            
            if is_main_process:
                logger.info(f"Training completed. Best F1: {training_results['best_metric']:.4f} "
                           f"at epoch {training_results['best_epoch']}")
            
            # Load best model for evaluation
            best_checkpoint = Path(config.system.checkpoint_dir) / f"{config.system.experiment_name}_best.pth"
            if best_checkpoint.exists():
                trainer.load_checkpoint(str(best_checkpoint))
        
        elif mode == 'eval':
            # Evaluation mode - load checkpoint
            if args.checkpoint:
                trainer.load_checkpoint(args.checkpoint)
            else:
                raise ValueError("Checkpoint path required for evaluation mode")
        
        # Final evaluation on test set
        if is_main_process:
            logger.info("Evaluating on test set...")
        
        test_metrics = trainer.evaluate(test_loader, compute_uncertainty=True)
        
        if is_main_process:
            # Log test results
            logger.info("=" * 60)
            logger.info("TEST RESULTS")
            logger.info("=" * 60)
            logger.info(f"Accuracy:     {test_metrics['accuracy']*100:.2f}%")
            logger.info(f"F1 (Macro):   {test_metrics['f1_macro']*100:.2f}%")
            logger.info(f"F1 (Weighted):{test_metrics['f1_weighted']*100:.2f}%")
            logger.info(f"AUC (Macro):  {test_metrics['auc_macro']*100:.2f}%")
            logger.info(f"ECE:          {test_metrics['ece']:.4f}")
            
            if 'epistemic_error_correlation' in test_metrics:
                logger.info(f"Uncertainty-Error Correlation: {test_metrics['epistemic_error_correlation']:.4f}")
            
            if 'f1_macro_ci' in test_metrics:
                ci = test_metrics['f1_macro_ci']
                logger.info(f"F1 95% CI:    [{ci['lower']*100:.2f}%, {ci['upper']*100:.2f}%]")
            
            logger.info("=" * 60)
            
            # Per-class results
            logger.info("\nPer-class F1 Scores:")
            for i, name in enumerate(ACCOUNT_TYPE_NAMES.values()):
                key = f'f1_{name}'
                if key in test_metrics:
                    logger.info(f"  {name}: {test_metrics[key]*100:.2f}%")
            
            # Selective prediction results
            if 'selective_prediction' in test_metrics:
                sp = test_metrics['selective_prediction']
                logger.info("\nSelective Prediction:")
                for i, threshold in enumerate(sp['thresholds']):
                    logger.info(f"  Threshold {threshold}: Coverage={sp['coverage'][i]*100:.2f}%, "
                               f"F1={sp['f1_score'][i]*100:.2f}%")
            
            # Export results
            export_results(test_metrics, config, config.system.output_dir)
            
            logger.info(f"\nResults exported to: {config.system.output_dir}")
            logger.info("ETHAU experiment completed successfully.")
    
    except Exception as e:
        if is_main_process:
            logger.error(f"Error during execution: {e}", exc_info=True)
        raise
    
    finally:
        # Cleanup distributed training
        cleanup_distributed()


if __name__ == "__main__":
    main()