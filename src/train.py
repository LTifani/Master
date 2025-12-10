"""
src/train.py - Training Module with TensorBoard and AnomalyDetectionLoss

Handles model training, validation, evaluation with comprehensive logging.
"""

import os
import csv
import torch
import logging
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Tuple
from torch.utils.tensorboard import SummaryWriter
from src.evaluation import evaluate_signal_level

logger = logging.getLogger(__name__)


class AnomalyDetectionLoss(nn.Module):
    """
    Multi-component loss function for anomaly detection.
    
    Combines reconstruction loss (MSE + MAE), latent regularization,
    and spectral loss for robust anomaly detection.
    """
    
    def __init__(self, alpha: float = 0.7, beta: float = 0.1, gamma: float = 0.1):
        """
        Initialize AnomalyDetectionLoss.
        
        Args:
            alpha: Weight for MSE vs MAE (higher = more MSE emphasis)
            beta: Weight for latent regularization
            gamma: Weight for spectral loss
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
    def forward(self, reconstructed: torch.Tensor, original: torch.Tensor, 
                latent: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Args:
            reconstructed: Reconstructed signal
            original: Original signal
            latent: Latent representation (optional)
            
        Returns:
            total_loss: Combined loss value
            loss_dict: Dictionary with individual loss components
        """
        # 1. Reconstruction loss (MSE + MAE)
        mse_loss = F.mse_loss(reconstructed, original)
        mae_loss = F.l1_loss(reconstructed, original)
        recon_loss = self.alpha * mse_loss + (1 - self.alpha) * mae_loss
        
        # 2. Latent regularization
        latent_loss = torch.tensor(0.0, device=reconstructed.device)
        if latent is not None:
            latent_loss = torch.mean(latent ** 2)
        
        # 3. Spectral divergence
        spectral_loss = torch.tensor(0.0, device=reconstructed.device)
        try:
            if reconstructed.dim() >= 2:
                fft_original = torch.fft.rfft(original, dim=-1)
                fft_recon = torch.fft.rfft(reconstructed, dim=-1)
                spectral_loss = F.mse_loss(torch.abs(fft_original), torch.abs(fft_recon))
        except Exception as e:
            logger.debug(f"Spectral loss computation failed: {e}")
        
        # Total loss
        total_loss = recon_loss + self.beta * latent_loss + self.gamma * spectral_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'reconstruction': recon_loss.item(),
            'mse': mse_loss.item(),
            'mae': mae_loss.item(),
            'latent': latent_loss.item(),
            'spectral': spectral_loss.item()
        }
        
        return total_loss, loss_dict


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = 'min'):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.early_stop = False
    
    def __call__(self, value: float) -> bool:
        """Check if training should stop."""
        if self.mode == 'min':
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = value
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False


class MetricsLogger:
    """Logs training metrics to CSV file."""
    
    def __init__(self, log_path: str):
        """
        Initialize metrics logger.
        
        Args:
            log_path: Path to CSV file for logging metrics
        """
        self.log_path = log_path
        self.fieldnames = ['epoch', 'train_loss', 'train_mse', 'train_mae', 
                          'val_loss', 'val_mse', 'val_mae', 'learning_rate']
        
        # Create CSV file with headers
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
    
    def log(self, metrics: Dict[str, Any]):
        """Log metrics to CSV."""
        with open(self.log_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)


class Trainer:
    """Handles model training and evaluation with TensorBoard integration."""
    
    def __init__(self, 
                 model: nn.Module,
                 config,
                 device: torch.device,
                 writer: SummaryWriter,
                 loss_alpha: float = 0.7,
                 loss_beta: float = 0.1,
                 loss_gamma: float = 0.1):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            config: ExperimentConfig instance
            device: Device to train on
            writer: TensorBoard SummaryWriter
            loss_alpha: MSE vs MAE weight
            loss_beta: Latent regularization weight
            loss_gamma: Spectral loss weight
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.writer = writer
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup AnomalyDetectionLoss
        self.criterion = AnomalyDetectionLoss(
            alpha=loss_alpha,
            beta=loss_beta,
            gamma=loss_gamma
        )
        logger.info(f"Using AnomalyDetectionLoss (alpha={loss_alpha}, beta={loss_beta}, gamma={loss_gamma})")
        
        # Setup learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Setup early stopping
        self.early_stopping = EarlyStopping(
            patience=config.training.early_stopping_patience,
            min_delta=config.training.min_delta,
            mode='min'
        )
        
        # Setup metrics logger
        log_path = os.path.join(config.experiment_dir, 'metrics.csv')
        self.metrics_logger = MetricsLogger(log_path)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer from config."""
        optimizer_name = self.config.training.optimizer.lower()
        lr = self.config.training.learning_rate
        weight_decay = self.config.training.weight_decay
        
        if optimizer_name == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'sgd':
            return optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[Any]:
        """Create learning rate scheduler from config."""
        scheduler_name = self.config.training.scheduler
        
        if scheduler_name is None:
            return None
        elif scheduler_name == 'reduce_on_plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        elif scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.training.num_epochs
            )
        else:
            logger.warning(f"Unknown scheduler: {scheduler_name}, using None")
            return None
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary with average training losses
        """
        self.model.train()
        epoch_losses = {
            'total': 0.0,
            'reconstruction': 0.0,
            'mse': 0.0,
            'mae': 0.0,
            'latent': 0.0,
            'spectral': 0.0
        }
        num_batches = 0
        
        for batch_idx, batch_data in enumerate(train_loader):
            inputs, targets, labels, _, _ = batch_data
            
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Get reconstruction and latent
            if hasattr(self.model, 'encode'):
                latent = self.model.encode(inputs)
                outputs = self.model(inputs)
            else:
                outputs = self.model(inputs)
                latent = None
            
            # Compute loss with AnomalyDetectionLoss
            loss, loss_dict = self.criterion(outputs, targets, latent)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Accumulate losses
            for key in epoch_losses:
                epoch_losses[key] += loss_dict.get(key, 0.0)
            
            # TensorBoard logging (every 10 steps)
            if self.global_step % 10 == 0:
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f'train_step/{key}', value, self.global_step)
            
            self.global_step += 1
            num_batches += 1
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= max(num_batches, 1)
        
        return epoch_losses
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary with average validation losses
        """
        self.model.eval()
        epoch_losses = {
            'total': 0.0,
            'reconstruction': 0.0,
            'mse': 0.0,
            'mae': 0.0,
            'latent': 0.0,
            'spectral': 0.0
        }
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in val_loader:
                inputs, targets, _, _, _ = batch_data
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Get reconstruction and latent
                if hasattr(self.model, 'encode'):
                    latent = self.model.encode(inputs)
                    outputs = self.model(inputs)
                else:
                    outputs = self.model(inputs)
                    latent = None
                
                # Compute loss
                loss, loss_dict = self.criterion(outputs, targets, latent)
                
                for key in epoch_losses:
                    epoch_losses[key] += loss_dict.get(key, 0.0)
                
                num_batches += 1
        
        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= max(num_batches, 1)
        
        return epoch_losses
    
    def evaluate_anomaly_detection(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate anomaly detection performance using signal level evaluation.
        """
        logger.info("Evaluating anomaly detection on test set ...")
        
        metrics = evaluate_signal_level(
            model=self.model, 
            loader=test_loader, 
            config=self.config,
            threshold_percentile=95
        )
        
        return metrics
    
    def train(self, 
             train_loader: DataLoader,
             val_loader: DataLoader,
             test_loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        """
        Complete training loop with TensorBoard logging.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader (optional)
            
        Returns:
            Dictionary with training results
        """
        logger.info("="*80)
        logger.info("STARTING TRAINING")
        logger.info("="*80)
        logger.info(f"Experiment: {self.config.experiment_name}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Create checkpoint directory
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch(train_loader)
            
            # Validate
            val_losses = self.validate(val_loader)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log to TensorBoard
            for key in train_losses:
                self.writer.add_scalar(f'train_epoch/{key}', train_losses[key], epoch)
                self.writer.add_scalar(f'val_epoch/{key}', val_losses[key], epoch)
            self.writer.add_scalar('learning_rate', current_lr, epoch)
            
            # Log to CSV
            metrics = {
                'epoch': epoch + 1,
                'train_loss': train_losses['total'],
                'train_mse': train_losses['mse'],
                'train_mae': train_losses['mae'],
                'val_loss': val_losses['total'],
                'val_mse': val_losses['mse'],
                'val_mae': val_losses['mae'],
                'learning_rate': current_lr
            }
            self.metrics_logger.log(metrics)
            
            logger.info(
                f"Epoch {epoch+1}/{self.config.training.num_epochs} - "
                f"Train Loss: {train_losses['total']:.6f} (MSE: {train_losses['mse']:.6f}, MAE: {train_losses['mae']:.6f}) | "
                f"Val Loss: {val_losses['total']:.6f} (MSE: {val_losses['mse']:.6f}, MAE: {val_losses['mae']:.6f})"
            )
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_losses['total'])
                else:
                    self.scheduler.step()
            
            # Save best model
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                best_model_path = os.path.join(self.config.checkpoint_dir, 'best_model.pt')
                self.model.save_checkpoint(
                    best_model_path,
                    epoch=epoch,
                    optimizer_state=self.optimizer.state_dict(),
                    metrics={'val_loss': val_losses['total'], 'train_loss': train_losses['total']}
                )
                logger.info(f"[BEST] Model saved (val_loss: {val_losses['total']:.6f})")
            
            # Check early stopping
            if self.early_stopping(val_losses['total']):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Save final model
        final_model_path = os.path.join(self.config.checkpoint_dir, 'final_model.pt')
        self.model.save_checkpoint(
            final_model_path,
            epoch=self.current_epoch,
            optimizer_state=self.optimizer.state_dict()
        )
        
        # Evaluate on test set if provided
        test_metrics = {}
        if test_loader is not None:
            logger.info("="*80)
            logger.info("EVALUATING ON TEST SET")
            logger.info("="*80)
            test_metrics = self.evaluate_anomaly_detection(test_loader)
            
            # Log test metrics to TensorBoard
            for key, value in test_metrics.items():
                self.writer.add_scalar(f'test/{key}', value, self.current_epoch)
                logger.info(f"{key}: {value:.6f}")
        
        logger.info("="*80)
        logger.info("TRAINING COMPLETED")
        logger.info("="*80)
        
        return {
            'best_val_loss': self.best_val_loss,
            'final_epoch': self.current_epoch + 1,
            'test_metrics': test_metrics
        }


def train_model_with_tensorboard(config, train_loader, val_loader, 
                                test_loader, writer, 
                                loss_alpha=0.7, loss_beta=0.1, loss_gamma=0.1):
    """
    Main training function with TensorBoard integration.
    
    Args:
        config: ExperimentConfig instance
        train_loader: Training data loader
        val_loader: Validation data loader  
        test_loader: Test data loader
        writer: TensorBoard SummaryWriter
        loss_alpha: Weight for MSE vs MAE
        loss_beta: Weight for latent regularization
        loss_gamma: Weight for spectral loss
        
    Returns:
        Trained model and results
    """
    from src.models import create_model
    
    # Setup device
    device = torch.device(config.training.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model based on architecture
    model = create_model(config)
    logger.info(f"Created model: {config.model.architecture}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        device=device,
        writer=writer,
        loss_alpha=loss_alpha,
        loss_beta=loss_beta,
        loss_gamma=loss_gamma
    )
    
    # Train
    results = trainer.train(train_loader, val_loader, test_loader)
    
    return model, results