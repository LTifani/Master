"""
main.py - Main Training Pipeline with TensorBoard Integration

Professional implementation with comprehensive logging, TensorBoard integration,
AnomalyDetectionLoss, and model selection.
"""

import os
import sys
import torch
import logging
import argparse
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.config import ExperimentConfig, create_default_config
from src.datasets import create_data_loaders
from src.train import train_model_with_tensorboard
from src.evaluation import evaluate_signal_level
from src.models import create_model
from src.utils import setup_logging
from src.hyperparameter_tuning import run_optuna_study


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='EMG Anomaly Detection Training with TensorBoard'
    )
    
    # Experiment settings
    parser.add_argument('--name', type=str, default='emg_anomaly',
                       help='Experiment name')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'tune', 'evaluate'],
                       help='Execution mode')
    
    # Model architecture selection
    parser.add_argument('--architecture', type=str, default='tcn',
                       choices=['tcn', 'lstm', 'vae'],
                       help='Model architecture to use')
    parser.add_argument('--latent_dim', type=int, default=128,
                       help='Latent dimension')
    parser.add_argument('--num_filters', type=int, default=64,
                       help='Number of filters')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=1,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'adamw', 'sgd'],
                       help='Optimizer')
    
    # Loss function parameters
    parser.add_argument('--loss_alpha', type=float, default=0.7,
                       help='Weight for MSE vs MAE in loss')
    parser.add_argument('--loss_beta', type=float, default=0.1,
                       help='Weight for latent regularization')
    parser.add_argument('--loss_gamma', type=float, default=0.1,
                       help='Weight for spectral loss')
    
    # Data parameters
    parser.add_argument('--window_ms', type=float, default=10.0,
                       help='Window size in milliseconds')
    parser.add_argument('--hop_percentage', type=float, default=0.5,
                       help='Hop percentage')
    
    # Optuna tuning
    parser.add_argument('--n_trials', type=int, default=50,
                       help='Number of Optuna trials')
    parser.add_argument('--timeout', type=int, default=None,
                       help='Timeout in seconds for Optuna study')
    
    # Paths
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Log directory')
    parser.add_argument('--config_path', type=str, default=None,
                       help='Path to existing config file')
    
    return parser.parse_args()


def main():
    """Main execution function with TensorBoard integration."""
    args = parse_args()
    
    # Create or load configuration
    if args.config_path and os.path.exists(args.config_path):
        config = ExperimentConfig.load(args.config_path)
        print(f"Loaded configuration from {args.config_path}")
    else:
        config = create_default_config()
        config.experiment_name = args.name
        
        # Update model config from args
        config.model.architecture = args.architecture
        config.model.latent_dim = args.latent_dim
        config.model.num_filters = args.num_filters
        config.model.dropout_rate = args.dropout
        
        # Update training config from args
        config.training.num_epochs = args.epochs
        config.training.batch_size = args.batch_size
        config.training.learning_rate = args.lr
        config.training.optimizer = args.optimizer
        
        # Update data config from args
        config.data.window_ms = args.window_ms
        config.data.hop_percentage = args.hop_percentage
    
    # Setup experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config.experiment_dir = os.path.join(args.log_dir, f"{timestamp}_{args.name}")
    config.checkpoint_dir = os.path.join(config.experiment_dir, "checkpoints")
    os.makedirs(config.experiment_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    # Setup logging with UTF-8 encoding
    setup_logging(
        log_dir=config.experiment_dir,
        log_filename='training.log',
        level=config.log_level
    )
    logger = logging.getLogger(__name__)
    
    # Save configuration
    config.save()
    
    # Execute mode
    if args.mode == 'train':
        logger.info("="*80)
        logger.info("MODE: TRAINING WITH TENSORBOARD")
        logger.info("="*80)
        logger.info(f"Architecture: {args.architecture}")
        
        # Create TensorBoard writer
        tensorboard_dir = os.path.join(config.experiment_dir, "tensorboard")
        writer = SummaryWriter(log_dir=tensorboard_dir)
        logger.info(f"TensorBoard logs: {tensorboard_dir}")
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(config)
        
        # Train model with TensorBoard
        model, results = train_model_with_tensorboard(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            writer=writer,
            loss_alpha=args.loss_alpha,
            loss_beta=args.loss_beta,
            loss_gamma=args.loss_gamma
        )

        logger.info(f"Training results: {results}")
        
        # Log final hyperparameters and metrics to TensorBoard
        hparams = {
            'architecture': args.architecture,
            'latent_dim': args.latent_dim,
            'num_filters': args.num_filters,
            'dropout': args.dropout,
            'learning_rate': args.lr,
            'batch_size': args.batch_size,
            'optimizer': args.optimizer,
            'loss_alpha': args.loss_alpha,
            'loss_beta': args.loss_beta,
            'loss_gamma': args.loss_gamma,
            'window_ms': args.window_ms,
            'hop_percentage': args.hop_percentage
        }
        
        metrics = {}
        metrics['hparam/best_val_loss'] = float(results.get('best_val_loss', 0.0))
        metrics['hparam/final_epoch'] = int(results.get('final_epoch', 0))

        # Füge test_metrics mit hparam/ Präfix hinzu und konvertiere Typen
        if 'test_metrics' in results and isinstance(results['test_metrics'], dict):
            for key, value in results['test_metrics'].items():
                if isinstance(value, torch.Tensor):
                    metrics[f'hparam/{key}'] = value.item()
                elif hasattr(value, 'item') and callable(value.item):
                    metrics[f'hparam/{key}'] = value.item()
                else:
                    try:
                        metrics[f'hparam/{key}'] = float(value)
                    except (TypeError, ValueError):
                        metrics[f'hparam/{key}'] = 0.0
        
        # Logge HPARAMS und METRICS
        writer.add_hparams(hparams, metrics)
        writer.flush()
        writer.close()
        
        logger.info("Training completed successfully")
        logger.info(f"Best validation loss: {results['best_val_loss']:.6f}")
        
       
        if 'test_metrics' in results and results['test_metrics']:
            logger.info("Test Metrics:")
            for k, v in results['test_metrics'].items():
                logger.info(f"  {k}: {v}")

        logger.info(f"TensorBoard: tensorboard --logdir={tensorboard_dir}")
    
    elif args.mode == 'tune':
        logger.info("="*80)
        logger.info("MODE: HYPERPARAMETER TUNING")
        logger.info("="*80)
        
        best_params = run_optuna_study(
            config=config,
            n_trials=args.n_trials,
            timeout=args.timeout
        )
        
        logger.info("Hyperparameter tuning completed")
        logger.info(f"Best parameters: {best_params}")
    
    elif args.mode == 'evaluate':
        logger.info("="*80)
        logger.info("MODE: EVALUATION")
        logger.info("="*80)
        
        checkpoint_path = os.path.join(config.checkpoint_dir, 'best_model.pt')
        
        if not os.path.exists(checkpoint_path):
            logger.error(f"No checkpoint found at {checkpoint_path}")
            checkpoint_path = os.path.join(config.experiment_dir, 'checkpoints', 'best_model.pt')
            if not os.path.exists(checkpoint_path):
                 logger.error("Could not find checkpoint. Please ensure config points to a valid experiment.")
                 return

        logger.info(f"Loading checkpoint from {checkpoint_path}")

        _, _, test_loader = create_data_loaders(config)
        
        
        device = torch.device(config.training.device if torch.cuda.is_available() else 'cpu')
        model = create_model(config)
        
    
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
    
        results = evaluate_signal_level(model, test_loader, config)
        
        logger.info("Evaluation completed")
        for key, value in results.items():
            logger.info(f"{key}: {value}")


if __name__ == '__main__':
    main()


"""
USAGE EXAMPLES:

# Basic training with TCN:
python main.py --name tcn_exp --mode train --architecture tcn --epochs 100

# Training with LSTM:
python main.py --name lstm_exp --mode train --architecture lstm --latent_dim 256

# Training with VAE:
python main.py --name vae_exp --mode train --architecture vae --dropout 0.3

# Custom loss weights:
python main.py --name custom_loss --mode train \\
    --loss_alpha 0.8 --loss_beta 0.15 --loss_gamma 0.05

# View TensorBoard:
tensorboard --logdir=logs/20251204_094115_tcn_exp/tensorboard
"""