"""
Complete Training Pipeline for Deep Learning Models
===================================================

This module provides a comprehensive training framework with:
- Training loop with validation
- Multiple metrics (accuracy, precision, recall, F1, AUC, MAE, R²)
- Learning rate scheduling
- Early stopping
- Model checkpointing
- TensorBoard logging
- Mixed precision training
- Gradient clipping
- Cross-validation support
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
import logging
from tqdm import tqdm
import time
from datetime import datetime

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

logger = logging.getLogger(__name__)


# ============================================================================
# METRICS CALCULATOR
# ============================================================================

class MetricsCalculator:
    """Calculate various metrics for classification and regression"""
    
    @staticmethod
    def calculate_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        num_classes: int = 2
    ) -> Dict[str, float]:
        """
        Calculate classification metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (for AUC)
            num_classes: Number of classes
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Accuracy
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision, Recall, F1
        if num_classes == 2:
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average='binary', zero_division=0
            )
        else:
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average='macro', zero_division=0
            )
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1
        
        # AUC (if probabilities provided)
        if y_prob is not None:
            try:
                if num_classes == 2:
                    metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics['auc'] = roc_auc_score(
                        y_true, y_prob, multi_class='ovr', average='macro'
                    )
            except Exception as e:
                logger.warning(f"Could not calculate AUC: {e}")
                metrics['auc'] = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm
        
        return metrics
    
    @staticmethod
    def calculate_regression_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Mean Absolute Error
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        
        # Mean Squared Error
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        
        # Root Mean Squared Error
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        # R² Score
        metrics['r2'] = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error (if no zeros in y_true)
        if not np.any(y_true == 0):
            metrics['mape'] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        else:
            metrics['mape'] = np.nan
        
        return metrics


# ============================================================================
# CALLBACKS
# ============================================================================

class EarlyStopping:
    """
    Early stopping to prevent overfitting
    Stops training when monitored metric stops improving
    """
    
    def __init__(self,
                 patience: int = 10,
                 min_delta: float = 0.0,
                 mode: str = 'min',
                 verbose: bool = True):
        """
        Initialize early stopping
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for metrics like loss, 'max' for metrics like accuracy
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
    
    def __call__(self, current_score: float) -> bool:
        """
        Check if training should stop
        
        Args:
            current_score: Current value of monitored metric
            
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = current_score
        elif self.monitor_op(current_score - self.min_delta, self.best_score):
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f'EarlyStopping counter: {self.counter}/{self.patience}')
            
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class ModelCheckpoint:
    """
    Save model checkpoints during training
    Saves best model and optionally regular checkpoints
    """
    
    def __init__(self,
                 filepath: str,
                 monitor: str = 'val_loss',
                 mode: str = 'min',
                 save_best_only: bool = True,
                 verbose: bool = True):
        """
        Initialize model checkpoint
        
        Args:
            filepath: Path to save checkpoints
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_best_only: Only save when metric improves
            verbose: Print messages
        """
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        
        if mode == 'min':
            self.monitor_op = np.less
            self.best = np.Inf
        else:
            self.monitor_op = np.greater
            self.best = -np.Inf
        
        # Create directory if it doesn't exist
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    def __call__(self,
                 model: nn.Module,
                 optimizer: optim.Optimizer,
                 epoch: int,
                 metrics: Dict[str, float]) -> bool:
        """
        Save checkpoint if criteria met
        
        Args:
            model: PyTorch model
            optimizer: Optimizer
            epoch: Current epoch
            metrics: Dictionary of metrics
            
        Returns:
            True if checkpoint was saved
        """
        current = metrics.get(self.monitor)
        
        if current is None:
            logger.warning(f"Metric {self.monitor} not found in metrics")
            return False
        
        if self.save_best_only:
            if self.monitor_op(current, self.best):
                if self.verbose:
                    logger.info(
                        f'Epoch {epoch}: {self.monitor} improved from '
                        f'{self.best:.4f} to {current:.4f}, saving model'
                    )
                
                self.best = current
                self._save_checkpoint(model, optimizer, epoch, metrics)
                return True
        else:
            self._save_checkpoint(model, optimizer, epoch, metrics)
            return True
        
        return False
    
    def _save_checkpoint(self,
                        model: nn.Module,
                        optimizer: optim.Optimizer,
                        epoch: int,
                        metrics: Dict[str, float]):
        """Save checkpoint to file"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }
        
        torch.save(checkpoint, self.filepath)


# ============================================================================
# TRAINER CLASS
# ============================================================================

class Trainer:
    """
    Comprehensive trainer for deep learning models
    Handles training loop, validation, metrics, logging, and callbacks
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 criterion: nn.Module = None,
                 optimizer: optim.Optimizer = None,
                 scheduler: Optional[object] = None,
                 device: str = 'cuda',
                 task_type: str = 'classification',
                 num_classes: int = 2,
                 mixed_precision: bool = True,
                 gradient_clip_val: Optional[float] = 1.0,
                 log_dir: str = './logs',
                 checkpoint_dir: str = './checkpoints'):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use ('cuda' or 'cpu')
            task_type: 'classification' or 'regression'
            num_classes: Number of classes (for classification)
            mixed_precision: Use automatic mixed precision
            gradient_clip_val: Value for gradient clipping
            log_dir: Directory for TensorBoard logs
            checkpoint_dir: Directory for model checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.task_type = task_type
        self.num_classes = num_classes
        self.gradient_clip_val = gradient_clip_val
        
        # Loss function
        if criterion is None:
            if task_type == 'classification':
                self.criterion = nn.CrossEntropyLoss()
            else:
                self.criterion = nn.MSELoss()
        else:
            self.criterion = criterion
        
        # Optimizer
        if optimizer is None:
            self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        else:
            self.optimizer = optimizer
        
        # Scheduler
        self.scheduler = scheduler
        
        # Mixed precision training
        self.mixed_precision = mixed_precision and torch.cuda.is_available()
        if self.mixed_precision:
            self.scaler = GradScaler()
        
        # Logging and checkpointing
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard writer
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.writer = SummaryWriter(log_dir=self.log_dir / timestamp)
        
        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': [],
            'learning_rates': []
        }
        
        logger.info(f"Initialized trainer on {device}")
        logger.info(f"Task type: {task_type}")
        logger.info(f"Mixed precision: {mixed_precision}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            # Handle different batch formats
            if len(batch) == 3:  # (image, label, metadata)
                inputs, labels, _ = batch
                clinical_data = None
            elif len(batch) == 4:  # (image, clinical, label, metadata)
                inputs, clinical_data, labels, _ = batch
            else:
                raise ValueError(f"Unexpected batch format with {len(batch)} elements")
            
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.mixed_precision:
                with autocast():
                    if clinical_data is not None:
                        clinical_data = clinical_data.to(self.device)
                        outputs = self.model(inputs, clinical_data)
                    else:
                        outputs = self.model(inputs)
                    
                    # Calculate loss
                    if self.task_type == 'regression':
                        outputs = outputs.squeeze()
                        labels = labels.float()
                    
                    loss = self.criterion(outputs, labels)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip_val is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Regular training without mixed precision
                if clinical_data is not None:
                    clinical_data = clinical_data.to(self.device)
                    outputs = self.model(inputs, clinical_data)
                else:
                    outputs = self.model(inputs)
                
                if self.task_type == 'regression':
                    outputs = outputs.squeeze()
                    labels = labels.float()
                
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                if self.gradient_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                
                self.optimizer.step()
            
            # Accumulate loss and predictions
            total_loss += loss.item() * inputs.size(0)
            
            if self.task_type == 'classification':
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                all_probs.extend(probs.detach().cpu().numpy())
                all_preds.extend(preds.detach().cpu().numpy())
            else:
                all_preds.extend(outputs.detach().cpu().numpy())
            
            all_labels.extend(labels.detach().cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.train_loader.dataset)
        
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        
        if self.task_type == 'classification':
            all_probs = np.array(all_probs)
            metrics = self.metrics_calc.calculate_classification_metrics(
                all_labels, all_preds, all_probs, self.num_classes
            )
        else:
            metrics = self.metrics_calc.calculate_regression_metrics(
                all_labels, all_preds
            )
        
        metrics['loss'] = avg_loss
        
        return metrics
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Validate for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of validation metrics
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
            
            for batch in pbar:
                # Handle different batch formats
                if len(batch) == 3:
                    inputs, labels, _ = batch
                    clinical_data = None
                elif len(batch) == 4:
                    inputs, clinical_data, labels, _ = batch
                else:
                    raise ValueError(f"Unexpected batch format")
                
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if clinical_data is not None:
                    clinical_data = clinical_data.to(self.device)
                    outputs = self.model(inputs, clinical_data)
                else:
                    outputs = self.model(inputs)
                
                if self.task_type == 'regression':
                    outputs = outputs.squeeze()
                    labels = labels.float()
                
                loss = self.criterion(outputs, labels)
                
                # Accumulate
                total_loss += loss.item() * inputs.size(0)
                
                if self.task_type == 'classification':
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(probs, dim=1)
                    
                    all_probs.extend(probs.cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())
                else:
                    all_preds.extend(outputs.cpu().numpy())
                
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(self.val_loader.dataset)
        
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        
        if self.task_type == 'classification':
            all_probs = np.array(all_probs)
            metrics = self.metrics_calc.calculate_classification_metrics(
                all_labels, all_preds, all_probs, self.num_classes
            )
        else:
            metrics = self.metrics_calc.calculate_regression_metrics(
                all_labels, all_preds
            )
        
        metrics['loss'] = avg_loss
        
        return metrics
    
    def fit(self,
            num_epochs: int,
            early_stopping: Optional[EarlyStopping] = None,
            model_checkpoint: Optional[ModelCheckpoint] = None) -> Dict[str, List]:
        """
        Train the model for specified number of epochs
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping: EarlyStopping callback
            model_checkpoint: ModelCheckpoint callback
            
        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate_epoch(epoch)
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_metrics'].append(train_metrics)
            
            if val_metrics:
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_metrics'].append(val_metrics)
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # Logging
            self._log_epoch(epoch, train_metrics, val_metrics, current_lr)
            
            # TensorBoard logging
            self._tensorboard_log(epoch, train_metrics, val_metrics, current_lr)
            
            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    if val_metrics:
                        self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Model checkpoint
            if model_checkpoint and val_metrics:
                model_checkpoint(self.model, self.optimizer, epoch, 
                               {'val_loss': val_metrics['loss'], **val_metrics})
            
            # Early stopping
            if early_stopping and val_metrics:
                if early_stopping(val_metrics['loss']):
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
            
            epoch_time = time.time() - epoch_start
            logger.info(f"Epoch {epoch} completed in {epoch_time:.2f}s\n")
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s")
        
        # Close TensorBoard writer
        self.writer.close()
        
        return self.history
    
    def _log_epoch(self,
                   epoch: int,
                   train_metrics: Dict,
                   val_metrics: Dict,
                   lr: float):
        """Log epoch metrics"""
        log_str = f"\nEpoch {epoch}:\n"
        log_str += f"  LR: {lr:.6f}\n"
        log_str += f"  Train Loss: {train_metrics['loss']:.4f}\n"
        
        if self.task_type == 'classification':
            log_str += f"  Train Acc: {train_metrics['accuracy']:.4f}\n"
            log_str += f"  Train F1: {train_metrics['f1']:.4f}\n"
        else:
            log_str += f"  Train MAE: {train_metrics['mae']:.4f}\n"
            log_str += f"  Train R²: {train_metrics['r2']:.4f}\n"
        
        if val_metrics:
            log_str += f"  Val Loss: {val_metrics['loss']:.4f}\n"
            if self.task_type == 'classification':
                log_str += f"  Val Acc: {val_metrics['accuracy']:.4f}\n"
                log_str += f"  Val F1: {val_metrics['f1']:.4f}\n"
            else:
                log_str += f"  Val MAE: {val_metrics['mae']:.4f}\n"
                log_str += f"  Val R²: {val_metrics['r2']:.4f}\n"
        
        logger.info(log_str)
    
    def _tensorboard_log(self,
                        epoch: int,
                        train_metrics: Dict,
                        val_metrics: Dict,
                        lr: float):
        """Log to TensorBoard"""
        # Learning rate
        self.writer.add_scalar('Learning_Rate', lr, epoch)
        
        # Loss
        self.writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
        if val_metrics:
            self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        
        # Task-specific metrics
        if self.task_type == 'classification':
            self.writer.add_scalar('Accuracy/train', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('F1/train', train_metrics['f1'], epoch)
            
            if val_metrics:
                self.writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
                self.writer.add_scalar('F1/val', val_metrics['f1'], epoch)
        else:
            self.writer.add_scalar('MAE/train', train_metrics['mae'], epoch)
            self.writer.add_scalar('R2/train', train_metrics['r2'], epoch)
            
            if val_metrics:
                self.writer.add_scalar('MAE/val', val_metrics['mae'], epoch)
                self.writer.add_scalar('R2/val', val_metrics['r2'], epoch)


if __name__ == "__main__":
    logger.info("Training Pipeline Module Ready")
