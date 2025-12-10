

"""
=== src/utils.py ===
Utility Functions
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import wavfile
from typing import List, Tuple


def setup_logging(log_dir: str = "logs", 
                 log_filename: str = "training.log",
                 level: str = "INFO"):
    """
    Configure logging with UTF-8 encoding to handle special characters.
    
    Args:
        log_dir: Directory for log files
        log_filename: Name of the log file
        level: Logging level
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # Clear existing handlers
    logger = logging.getLogger()
    logger.handlers.clear()
    
    # File handler with UTF-8 encoding
    file_handler = logging.FileHandler(
        os.path.join(log_dir, log_filename),
        mode='w',
        encoding='utf-8'  # Fix for Unicode characters
    )
    file_handler.setLevel(getattr(logging, level.upper()))
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    
    # Console handler with UTF-8 encoding
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)
    
    # Configure root logger
    logger.setLevel(getattr(logging, level.upper()))
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def normalize_segment(segment: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalize segment to zero mean and unit variance.
    
    Args:
        segment: Input segment
        eps: Small epsilon to prevent division by zero
        
    Returns:
        Normalized segment
    """
    mean = np.mean(segment)
    std = np.std(segment)
    
    if std < eps:
        return segment - mean
    
    normalized = (segment - mean) / std
    return normalized.astype(np.float32)


def load_anomaly_annotations(csv_filepath: str) -> List[Tuple[float, float]]:
    """Load anomaly time ranges from CSV file."""
    logger = logging.getLogger(__name__)
    
    try:
        df = pd.read_csv(csv_filepath)
        df["Start"] = pd.to_numeric(df["Start"], errors='coerce')
        df["End"] = pd.to_numeric(df["End"], errors='coerce')
        
        if "Start" not in df.columns or "End" not in df.columns:
            raise KeyError("Columns 'Start' or 'End' not found.")
        
        df = df.dropna(subset=["Start", "End"])
        
    except (FileNotFoundError, KeyError, pd.errors.EmptyDataError) as e:
        logger.debug(f"Failed to read {csv_filepath} with header: {e}")
        try:
            df = pd.read_csv(csv_filepath, header=None, usecols=[0, 1])
            df.columns = ["Start", "End"]
            df["Start"] = pd.to_numeric(df["Start"], errors='coerce')
            df["End"] = pd.to_numeric(df["End"], errors='coerce')
            df = df.dropna(subset=["Start", "End"])
        except Exception as e:
            logger.error(f"Could not read CSV {csv_filepath}: {e}")
            return []
    
    df.sort_values('Start', inplace=True)
    anomaly_list = df[["Start", "End"]].values.tolist()
    
    return anomaly_list


def generate_audio_segments(total_duration_sec: float, 
                           segment_duration_sec: float, 
                           overlap_percentage: float) -> List[Tuple[float, float]]:
    """Generate overlapping time segments."""
    if not (0.0 <= overlap_percentage < 1.0):
        raise ValueError(f"overlap_percentage must be in [0.0, 1.0), got {overlap_percentage}")
    
    segments = []
    step_size = segment_duration_sec * (1.0 - overlap_percentage)
    
    if step_size <= 0:
        step_size = segment_duration_sec
    
    start_time = 0.0
    while start_time + segment_duration_sec <= total_duration_sec:
        segments.append((start_time, start_time + segment_duration_sec))
        start_time += step_size
    
    return segments


def compute_segment_labels(audio_segments: List[Tuple[float, float]], 
                          anomalies: List[Tuple[float, float]], 
                          min_overlap_threshold: float,
                          eps: float = 1e-9) -> List[int]:
    """Label segments as anomalous or normal based on overlap."""
    num_segments = len(audio_segments)
    
    if num_segments == 0 or len(anomalies) == 0:
        return [0] * num_segments
    
    segment_starts = np.array([s for s, e in audio_segments], dtype=np.float64)
    segment_ends = np.array([e for s, e in audio_segments], dtype=np.float64)
    segment_durations = segment_ends - segment_starts
    
    labels = np.zeros(num_segments, dtype=np.uint8)
    step_size = segment_starts[1] - segment_starts[0] if num_segments > 1 else segment_durations[0]
    
    for anomaly_start, anomaly_end in anomalies:
        idx_start = max(0, int(np.floor((anomaly_start - segment_durations[0]) / step_size)) + 1)
        idx_end = min(num_segments - 1, int(np.ceil(anomaly_end / step_size)) - 1)
        
        if idx_start > idx_end:
            continue
        
        indices = np.arange(idx_start, idx_end + 1)
        unlabeled_mask = labels[indices] == 0
        indices = indices[unlabeled_mask]
        
        if indices.size == 0:
            continue
        
        seg_starts = segment_starts[indices]
        seg_ends = segment_ends[indices]
        seg_durs = segment_durations[indices]
        
        intersection_left = np.maximum(seg_starts, anomaly_start)
        intersection_right = np.minimum(seg_ends, anomaly_end)
        intersection_length = np.where(
            intersection_right - intersection_left > eps,
            intersection_right - intersection_left,
            0.0
        )
        
        valid_overlap_mask = intersection_length > eps
        overlap_fractions = np.zeros_like(intersection_length)
        
        if np.any(valid_overlap_mask):
            overlap_fractions[valid_overlap_mask] = (
                intersection_length[valid_overlap_mask] / seg_durs[valid_overlap_mask]
            )
            anomaly_mask = overlap_fractions >= (min_overlap_threshold - eps)
            labels[indices[anomaly_mask]] = 1
    
    return labels.tolist()

def load_audio_file(wav_path: str) -> Tuple[int, np.ndarray]:
        """Load audio file and convert to mono float32."""
        sample_rate, audio = wavfile.read(wav_path)
        
        # Convert multi-channel to mono by averaging
        if audio.ndim > 1:
            audio = audio.astype(np.float32).mean(axis=1)
        else:
            audio = audio.astype(np.float32)
        
        return sample_rate, audio

if __name__ == "__main__":
    window_ms = 10
    hop_percentage = 0.5
    min_overlap_threshold = 0.2
    csv_path = "TT/Labels/filtered_BA0803901_segment_1.csv"
    audio_name = "./test_audio/filtered_BA0803901_segment_1.wav"

    # Load audio file
    sample_rate, audio = load_audio_file(audio_name)
    total_duration = len(audio) / sample_rate

    
    # Generate segments
    window_sec = window_ms / 1000.0
    segment_times = generate_audio_segments(total_duration, window_sec, hop_percentage)
    
    # Load anomalies and compute labels if annotations available
    if csv_path and os.path.exists(csv_path):
        anomaly_ranges = load_anomaly_annotations(csv_path)
        labels = compute_segment_labels(segment_times, anomaly_ranges, min_overlap_threshold)