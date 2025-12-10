"""
=== src/hyperparameter_tuning.py ===
Optuna Hyperparameter Optimization
"""

import optuna
from optuna.trial import Trial
import logging
from typing import Dict, Any
import torch
import os
from torch.utils.tensorboard import SummaryWriter 

logger = logging.getLogger(__name__)


def objective(trial: Trial, base_config, create_loaders_fn) -> float:
    """
    Optuna objective function for hyperparameter optimization.
    """
    from src.config import create_config_from_optuna_params
    from src.train import train_model_with_tensorboard
    

    architecture_type = base_config.model.architecture 
    logger.info(f"Starting trial {trial.number} for architecture: {architecture_type}")
    
    params = {}
    
    # 1. Architektur-spezifische Parameter wählen (KEIN CONDITIONAL SAMPLING MEHR NÖTIG)
    if architecture_type in ['tcn', 'vae']:
        # TCN/VAE-spezifische Parameter (Conv-basiert)
        params['num_filters'] = trial.suggest_categorical('conv_num_filters', [32, 64, 128])
        params['kernel_size'] = trial.suggest_categorical('conv_kernel_size', [3, 5, 7])
        params['num_dilation_layers'] = trial.suggest_int('conv_num_dilation_layers', 3, 6)
        
    elif architecture_type == 'lstm':
        # LSTM-spezifische Parameter
        params['num_filters'] = trial.suggest_categorical('lstm_hidden_size', [32, 64, 128])
        # 'num_dilation_layers' wird als 'num_layers' für LSTM verwendet
        params['num_dilation_layers'] = trial.suggest_int('lstm_num_layers', 1, 3)
        params['kernel_size'] = 3 # Platzhalter für config.py (wird für LSTM ignoriert)
        
    # 2. Allgemeine Modell- und Trainingsparameter
    params['latent_dim'] = trial.suggest_categorical('latent_dim', [64, 128, 256])
    params['dropout'] = trial.suggest_float('dropout', 0.1, 0.4)
    params['batch_size'] = trial.suggest_categorical('batch_size', [16, 32, 64])
    params['learning_rate'] = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    
    # 3. Loss-Hyperparameter
    params['loss_alpha'] = trial.suggest_float('loss_alpha', 0.6, 0.9, step=0.05)
    params['loss_beta'] = trial.suggest_float('loss_beta', 1e-5, 1e-2, log=True)
    params['loss_gamma'] = trial.suggest_float('loss_gamma', 1e-5, 1e-2, log=True)
    
    # Konfiguration erstellen
    config = create_config_from_optuna_params(params, base_config)
    config.training.num_epochs = 30
    config.experiment_name = f"optuna_{architecture_type}_trial_{trial.number}"
    
    # Temporären TensorBoard Writer für diesen Trial erstellen
    # Separate Logs pro Architektur sind nun einfacher zu organisieren
    trial_log_dir = os.path.join(base_config.experiment_dir, f"optuna_logs/{architecture_type}/{trial.number}")
    os.makedirs(trial_log_dir, exist_ok=True)
    trial_writer = SummaryWriter(log_dir=trial_log_dir)
    
    try:
        # Daten-Loader erstellen
        train_loader, val_loader, _ = create_loaders_fn(config)
        
        # Modell trainieren
        _, results = train_model_with_tensorboard(
            config, 
            train_loader, 
            val_loader, 
            test_loader=None,
            writer=trial_writer, 
            loss_alpha=params['loss_alpha'],
            loss_beta=params['loss_beta'],
            loss_gamma=params['loss_gamma']
        )
        
        trial_writer.close()
        trial.report(results['best_val_loss'], config.training.num_epochs) 
        
        return results['best_val_loss']
    
    except Exception as e:
        trial_writer.close()
        logger.error(f"Trial {trial.number} failed: {e}", exc_info=True)
        return float('inf')


def run_optuna_study(config, n_trials: int = 15, 
                     timeout: int = None) -> Dict[str, Any]:
    """
    Run Optuna hyperparameter optimization study.
    """
    from src.datasets import create_data_loaders
    
    architecture_type = config.model.architecture
    logger.info(f"Starting Optuna study for architecture: {architecture_type} with {n_trials} trials")
    
    # Füge Pruning hinzu (empfohlen)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5, interval_steps=2)

    # Create study
    study = optuna.create_study(
        direction='minimize',
        study_name=f"{config.experiment_name}_{architecture_type}_optuna", # Namenskonvention anpassen
        load_if_exists=True,
        pruner=pruner
    )
    
    # Optimize
    study.optimize(
        lambda trial: objective(trial, config, create_data_loaders),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True
    )
    
    # ... (Log- und Speicherlogik bleibt gleich) ...
    logger.info("="*80)
    logger.info("OPTUNA STUDY COMPLETED")
    logger.info("="*80)
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best value: {study.best_value:.6f}")
    logger.info(f"Best params: {study.best_params}")
    
    study_path = os.path.join(config.experiment_dir, f"optuna_study_{architecture_type}.pkl")
    optuna.study.save_study(study, study_path)
    
    return study.best_params

