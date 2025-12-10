"""
EMG Anomaly Detection Package

Temporal Convolutional Network-based anomaly detection for EMG signals.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .config import ExperimentConfig, create_default_config
from .models import TCNAutoencoder, LSTMAutoencoder, VAEAutoencoder
from .datasets import EMGSegmentDataset, create_data_loaders
from .augmentation import AudioAugmenter
from .utils import normalize_segment, setup_logging
from .train import Trainer, AnomalyDetectionLoss, EarlyStopping, MetricsLogger, train_model_with_tensorboard

__all__ = [
    'ExperimentConfig',
    'create_default_config',
    'TCNAutoencoder',
    'EMGSegmentDataset',
    'create_data_loaders',
    'Trainer',
    'AnomalyDetectionLoss',
    'AudioAugmenter',
    'normalize_segment',
    'setup_logging',
    'EarlyStopping',
    'MetricsLogger',
    'train_model_with_tensorboard',
    'LSTMAutoencoder',
    'VAEAutoencoder'
]