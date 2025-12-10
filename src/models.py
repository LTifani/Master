"""
Autoencoder for EMG Signal Reconstruction

This module implements a TCN-based autoencoder for reconstructing EMG signals.
Anomalies are detected based on reconstruction error.
"""

import os
import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple


logger = logging.getLogger(__name__)


class TCNBlock(nn.Module):
    """Single TCN block with dilated convolution, normalization, and residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ):
        """
        Initialize TCN block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            dilation: Dilation rate
            dropout: Dropout probability
        """
        super().__init__()

        # Calculate padding for same output length
        padding = (kernel_size - 1) * dilation // 2

        # First conv layer
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout1 = nn.Dropout(dropout)

        # Second conv layer
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout)

        # Residual connection
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through TCN block."""
        residual = x

        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout1(out)

        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout2(out)

        # Residual connection
        if self.downsample is not None:
            residual = self.downsample(residual)

        out = F.relu(out + residual)
        return out


class TCNEncoder(nn.Module):
    """TCN-based encoder for signal compression."""

    def __init__(
        self,
        input_channels: int,
        num_filters: int,
        kernel_size: int,
        dilations: List[int],
        dropout: float,
    ):
        """Initialize TCN encoder."""
        super().__init__()

        layers = []
        in_channels = input_channels

        for dilation in dilations:
            layers.append(
                TCNBlock(in_channels, num_filters, kernel_size, dilation, dropout)
            )
            in_channels = num_filters

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input signal."""
        return self.network(x)


class TCNDecoder(nn.Module):
    """TCN-based decoder for signal reconstruction."""

    def __init__(
        self,
        num_filters: int,
        output_channels: int,
        kernel_size: int,
        dilations: List[int],
        dropout: float,
    ):
        """Initialize TCN decoder."""
        super().__init__()

        layers = []
        reversed_dilations = list(reversed(dilations))

        for i, dilation in enumerate(reversed_dilations):
            out_ch = num_filters if i < len(reversed_dilations) - 1 else output_channels
            layers.append(TCNBlock(num_filters, out_ch, kernel_size, dilation, dropout))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode latent representation."""
        return self.network(x)


class TCNAutoencoder(nn.Module):
    """
    TCN-based autoencoder for EMG signal reconstruction.

    This model learns to reconstruct normal EMG signals. Anomalies are
    detected based on high reconstruction error.
    """

    def __init__(
        self,
        input_channels: int = 1,
        num_filters: int = 64,
        kernel_size: int = 7,
        dilations: List[int] = [1, 2, 4, 8],
        dropout_rate: float = 0.2,
        latent_dim: int = 128,
    ):
        """Initialize TCN autoencoder."""
        super().__init__()

        self.input_channels = input_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.dropout_rate = dropout_rate
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = TCNEncoder(
            input_channels, num_filters, kernel_size, dilations, dropout_rate
        )

        # Latent bottleneck
        self.to_latent = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(num_filters, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        # Decoder starting point
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, num_filters * 8), nn.ReLU(), nn.Dropout(dropout_rate)
        )

        # Decoder
        self.decoder = TCNDecoder(
            num_filters, input_channels, kernel_size, dilations, dropout_rate
        )

        # Final reconstruction layer
        self.output_conv = nn.Conv1d(input_channels, input_channels, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation."""
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.encoder(x)
        latent = self.to_latent(x)
        return latent

    def decode(self, latent: torch.Tensor, target_length: int) -> torch.Tensor:
        """Decode latent representation to signal."""
        batch_size = latent.size(0)

        x = self.from_latent(latent)
        x = x.view(batch_size, self.num_filters, 8)

        # Upsample to target length
        x = F.interpolate(x, size=target_length, mode="linear", align_corners=False)

        x = self.decoder(x)
        x = self.output_conv(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode and decode."""
        original_shape = x.shape
        target_length = original_shape[-1]

        latent = self.encode(x)
        reconstruction = self.decode(latent, target_length)

        if len(original_shape) == 2:
            reconstruction = reconstruction.squeeze(1)

        return reconstruction

    def compute_reconstruction_error(
        self,
        x: torch.Tensor,
        reconstruction: Optional[torch.Tensor] = None,
        reduction: str = "none",
    ) -> torch.Tensor:
        """Compute reconstruction error (MSE by default)."""
        if reconstruction is None:
            reconstruction = self.forward(x)

        error = F.mse_loss(reconstruction, x, reduction="none")
        error = error.view(error.size(0), -1).mean(dim=1)

        if reduction == "mean":
            return error.mean()
        elif reduction == "sum":
            return error.sum()
        else:
            return error

    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        optimizer_state: Optional[Dict] = None,
        metrics: Optional[Dict] = None,
    ):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "model_config": {
                "input_channels": self.input_channels,
                "num_filters": self.num_filters,
                "kernel_size": self.kernel_size,
                "dilations": self.dilations,
                "dropout_rate": self.dropout_rate,
                "latent_dim": self.latent_dim,
            },
        }

        if optimizer_state is not None:
            checkpoint["optimizer_state_dict"] = optimizer_state

        if metrics is not None:
            checkpoint["metrics"] = metrics

        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    @classmethod
    def load_checkpoint(
        cls, filepath: str, device: Optional[torch.device] = None
    ) -> tuple:
        """Load model from checkpoint."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(filepath, map_location=device)

        model = cls(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        logger.info(
            f"Model loaded from {filepath} (epoch {checkpoint.get('epoch', 'unknown')})"
        )

        return model, checkpoint

    def get_config(self) -> Dict[str, Any]:
        """Get model configuration as dictionary."""
        return {
            "input_channels": self.input_channels,
            "num_filters": self.num_filters,
            "kernel_size": self.kernel_size,
            "dilations": self.dilations,
            "dropout_rate": self.dropout_rate,
            "latent_dim": self.latent_dim,
        }


class LSTMAutoencoder(nn.Module):
    """
    LSTM-based Autoencoder for EMG signal reconstruction.

    Uses bidirectional LSTM for encoding and standard LSTM for decoding.
    """

    def __init__(
        self,
        input_channels: int = 1,
        latent_dim: int = 128,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        """
        Initialize LSTM Autoencoder.

        Args:
            input_channels: Number of input channels
            latent_dim: Dimension of latent space
            hidden_size: Hidden size of LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super().__init__()

        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        # Encoder LSTM (bidirectional)
        self.encoder_lstm = nn.LSTM(
            input_channels,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )

        # Latent space projection
        self.to_latent = nn.Sequential(
            nn.Linear(hidden_size * 2, latent_dim),  # *2 for bidirectional
            nn.Tanh(),
            nn.Dropout(dropout),
        )

        # Decoder starting point
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, hidden_size), nn.ReLU(), nn.Dropout(dropout)
        )

        # Decoder LSTM
        self.decoder_lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Output projection
        self.output_layer = nn.Linear(hidden_size, input_channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent representation.

        Args:
            x: Input tensor [batch, channels, length] or [batch, length]

        Returns:
            Latent representation [batch, latent_dim]
        """
        # Reshape if needed
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch, 1, length]

        # Transpose to [batch, length, channels]
        x = x.permute(0, 2, 1)

        # Encode
        encoded, (h_n, c_n) = self.encoder_lstm(x)

        # Use last hidden state from both directions
        # h_n shape: [num_layers * 2, batch, hidden_size]
        forward_hidden = h_n[-2, :, :]  # Last layer, forward direction
        backward_hidden = h_n[-1, :, :]  # Last layer, backward direction
        combined = torch.cat([forward_hidden, backward_hidden], dim=1)

        # Project to latent space
        latent = self.to_latent(combined)

        return latent

    def decode(self, latent: torch.Tensor, target_length: int) -> torch.Tensor:
        """
        Decode latent representation to signal.

        Args:
            latent: Latent representation [batch, latent_dim]
            target_length: Target output length

        Returns:
            Reconstructed signal [batch, channels, length]
        """
        batch_size = latent.size(0)

        # Project from latent
        decoder_input = self.from_latent(latent)

        # Repeat for sequence length
        decoder_input = decoder_input.unsqueeze(1).repeat(1, target_length, 1)

        # Decode
        decoded, _ = self.decoder_lstm(decoder_input)

        # Project to output
        output = self.output_layer(decoded)

        # Transpose back to [batch, channels, length]
        output = output.permute(0, 2, 1)

        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: encode and decode.

        Args:
            x: Input tensor

        Returns:
            Reconstructed signal
        """
        original_shape = x.shape
        target_length = original_shape[-1]

        # Encode
        latent = self.encode(x)

        # Decode
        reconstruction = self.decode(latent, target_length)

        # Match original shape
        if len(original_shape) == 2:
            reconstruction = reconstruction.squeeze(1)

        return reconstruction

    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        optimizer_state: Optional[Dict] = None,
        metrics: Optional[Dict] = None,
    ):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "model_config": {
                "input_channels": self.input_channels,
                "latent_dim": self.latent_dim,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout_rate,
            },
            "architecture": "lstm",
        }

        if optimizer_state is not None:
            checkpoint["optimizer_state_dict"] = optimizer_state

        if metrics is not None:
            checkpoint["metrics"] = metrics

        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)

        torch.save(checkpoint, filepath)
        logger.info(f"LSTM checkpoint saved to {filepath}")

    @classmethod
    def load_checkpoint(cls, filepath: str, device: Optional[torch.device] = None):
        """Load model from checkpoint."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(filepath, map_location=device)

        model = cls(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        logger.info(
            f"LSTM model loaded from {filepath} (epoch {checkpoint.get('epoch', 'unknown')})"
        )

        return model, checkpoint


class VAEAutoencoder(nn.Module):
    """
    Variational Autoencoder for EMG signal reconstruction.

    Uses TCN architecture with variational bottleneck for more robust
    latent representations.
    """

    def __init__(
        self,
        input_channels: int = 1,
        num_filters: int = 64,
        kernel_size: int = 7,
        dilations: list = [1, 2, 4, 8],
        dropout_rate: float = 0.2,
        latent_dim: int = 128,
    ):
        """
        Initialize VAE Autoencoder.

        Args:
            input_channels: Number of input channels
            num_filters: Number of convolutional filters
            kernel_size: Convolution kernel size
            dilations: List of dilation rates
            dropout_rate: Dropout probability
            latent_dim: Dimension of latent space
        """
        super().__init__()

        self.input_channels = input_channels
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.dropout_rate = dropout_rate
        self.latent_dim = latent_dim

        # Import TCN components from models.py
        from src.models import TCNEncoder, TCNDecoder

        # Encoder
        self.encoder = TCNEncoder(
            input_channels, num_filters, kernel_size, dilations, dropout_rate
        )

        # VAE parameters (mean and log variance)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_mu = nn.Linear(num_filters, latent_dim)
        self.fc_logvar = nn.Linear(num_filters, latent_dim)

        # Decoder starting point
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, num_filters * 8), nn.ReLU(), nn.Dropout(dropout_rate)
        )

        # Decoder
        self.decoder = TCNDecoder(
            num_filters, input_channels, kernel_size, dilations, dropout_rate
        )

        # Final output layer
        self.output_conv = nn.Conv1d(input_channels, input_channels, 1)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for VAE.

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution

        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution.

        Args:
            x: Input tensor

        Returns:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            z: Sampled latent vector
        """
        # Reshape if needed
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # Encode
        encoded = self.encoder(x)

        # Pool to fixed size
        pooled = self.pool(encoded).squeeze(-1)

        # Get distribution parameters
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)

        # Sample
        z = self.reparameterize(mu, logvar)

        return mu, logvar, z

    def decode(self, z: torch.Tensor, target_length: int) -> torch.Tensor:
        """
        Decode latent vector to signal.

        Args:
            z: Latent vector
            target_length: Target output length

        Returns:
            Reconstructed signal
        """
        batch_size = z.size(0)

        # Project from latent
        x = self.from_latent(z)
        x = x.view(batch_size, self.num_filters, 8)

        # Upsample to target length
        x = F.interpolate(x, size=target_length, mode="linear", align_corners=False)

        # Decode
        x = self.decoder(x)
        x = self.output_conv(x)

        return x

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: encode and decode.

        Args:
            x: Input tensor

        Returns:
            reconstruction: Reconstructed signal
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
        """
        original_shape = x.shape
        target_length = original_shape[-1]

        # Encode
        mu, logvar, z = self.encode(x)

        # Decode
        reconstruction = self.decode(z, target_length)

        # Match original shape
        if len(original_shape) == 2:
            reconstruction = reconstruction.squeeze(1)

        return reconstruction, mu, logvar

    def compute_vae_loss(
        self,
        x: torch.Tensor,
        reconstruction: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 0.001,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute VAE loss (reconstruction + KL divergence).

        Args:
            x: Original input
            reconstruction: Reconstructed output
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
            beta: Weight for KL divergence term

        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with loss components
        """
        # Reconstruction loss
        recon_loss = F.mse_loss(reconstruction, x, reduction="mean")

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

        # Total loss
        total_loss = recon_loss + beta * kl_loss

        loss_dict = {
            "total": total_loss.item(),
            "reconstruction": recon_loss.item(),
            "kl_divergence": kl_loss.item(),
        }

        return total_loss, loss_dict

    def save_checkpoint(
        self,
        filepath: str,
        epoch: int,
        optimizer_state: Optional[Dict] = None,
        metrics: Optional[Dict] = None,
    ):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "model_config": {
                "input_channels": self.input_channels,
                "num_filters": self.num_filters,
                "kernel_size": self.kernel_size,
                "dilations": self.dilations,
                "dropout_rate": self.dropout_rate,
                "latent_dim": self.latent_dim,
            },
            "architecture": "vae",
        }

        if optimizer_state is not None:
            checkpoint["optimizer_state_dict"] = optimizer_state

        if metrics is not None:
            checkpoint["metrics"] = metrics

        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)

        torch.save(checkpoint, filepath)
        logger.info(f"VAE checkpoint saved to {filepath}")

    @classmethod
    def load_checkpoint(cls, filepath: str, device: Optional[torch.device] = None):
        """Load model from checkpoint."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(filepath, map_location=device)

        model = cls(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        logger.info(
            f"VAE model loaded from {filepath} (epoch {checkpoint.get('epoch', 'unknown')})"
        )

        return model, checkpoint


def create_model(config):
    """
    Factory function to create model based on configuration.

    Args:
        config: ExperimentConfig instance

    Returns:
        Model instance (TCNAutoencoder, LSTMAutoencoder, or VAEAutoencoder)
    """
    architecture = config.model.architecture.lower()

    logger.info(f"Creating model with architecture: {architecture}")

    if architecture == "tcn":
        # from src.models import TCNAutoencoder
        model = TCNAutoencoder(
            input_channels=config.model.input_channels,
            num_filters=config.model.num_filters,
            kernel_size=config.model.kernel_size,
            dilations=config.model.dilations,
            dropout_rate=config.model.dropout_rate,
            latent_dim=config.model.latent_dim,
        )
        logger.info("TCN Autoencoder created successfully")

    elif architecture == "lstm":
        model = LSTMAutoencoder(
            input_channels=config.model.input_channels,
            latent_dim=config.model.latent_dim,
            hidden_size=config.model.num_filters,
            num_layers=len(config.model.dilations),
            dropout=config.model.dropout_rate,
        )
        logger.info("LSTM Autoencoder created successfully")

    elif architecture == "vae":
        model = VAEAutoencoder(
            input_channels=config.model.input_channels,
            num_filters=config.model.num_filters,
            kernel_size=config.model.kernel_size,
            dilations=config.model.dilations,
            dropout_rate=config.model.dropout_rate,
            latent_dim=config.model.latent_dim,
        )
        logger.info("VAE Autoencoder created successfully")

    else:
        raise ValueError(
            f"Unknown architecture: {architecture}. Choose from: tcn, lstm, vae"
        )

    # Log model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    return model
