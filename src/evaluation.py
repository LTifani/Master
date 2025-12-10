"""
src/evaluation.py - Event-Based Evaluation
"""
import torch
import numpy as np
import logging
import os
from collections import defaultdict
from sklearn.metrics import accuracy_score, f1_score
from src.utils import load_anomaly_annotations

logger = logging.getLogger(__name__)

def compute_iou(pred_start, pred_end, true_start, true_end):
    """Berechnet Intersection over Union zwischen zwei Zeitintervallen."""
    intersect_start = max(pred_start, true_start)
    intersect_end = min(pred_end, true_end)
    intersection = max(0, intersect_end - intersect_start)
    
    pred_dur = pred_end - pred_start
    true_dur = true_end - true_start
    union = pred_dur + true_dur - intersection
    
    return intersection / union if union > 0 else 0.0

def evaluate_signal_level(model, loader, config, threshold=None, threshold_percentile=98):
    """
    Rekonstruiert Signale, findet Events und berechnet Signal-Level Metriken.
    
    Args:
        model: Das trainierte PyTorch Modell
        loader: DataLoader (Test oder Validation)
        config: ExperimentConfig Objekt
        threshold: Optionaler fester Threshold. Falls None, wird er berechnet.
        threshold_percentile: Perzentil für die Threshold-Berechnung (z.B. 98).
    """
    model.eval()
    device = next(model.parameters()).device
    
    # Speichert Vorhersagen gruppiert nach Dateiname
    file_predictions = defaultdict(list)
    
    logger.info("Starting evaluation loop...")

    # 1. Inference Loop: Fehler berechnen
    with torch.no_grad():
        for batch in loader:
            inputs, targets, labels, filenames, start_times = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward Pass: Unterscheidung VAE vs. TCN/LSTM
            if hasattr(model, 'encode') and hasattr(model, 'decode') and config.model.architecture == 'vae':
                 outputs, _, _ = model(inputs)
            else:
                 outputs = model(inputs)
            
    
            loss_tensor = (outputs - targets) ** 2
           
            errors_tensor = torch.mean(loss_tensor, dim=-1)
            
           
            if errors_tensor.dim() > 1:
                errors_tensor = torch.mean(errors_tensor, dim=-1)
            
            # Sicherstellen, dass es ein 1D-Array ist (Batch_Size,)
            errors = errors_tensor.cpu().numpy()
            
            # Fallback für Skalare (falls Batch Size 1 und Squeeze passierte)
            if errors.ndim == 0:
                errors = np.expand_dims(errors, axis=0)
           
            
            # Zuordnen zu Dateien
            for fname, start, err, lbl in zip(filenames, start_times, errors, labels):
                file_predictions[fname].append({
                    'start': start,
                    'error': float(err),
                    'label': lbl.item() # Segment label (0/1)
                })

    # Threshold bestimmen 
    if threshold is None:
        all_normal_errors = []
        for fname, preds in file_predictions.items():
            for p in preds:
                # Wir nutzen Segment-Labels (0=Normal) zur Bestimmung der Baseline
                if p['label'] == 0:
                    all_normal_errors.append(p['error'])
        
        if all_normal_errors:
            threshold = np.percentile(all_normal_errors, threshold_percentile)
        else:
            threshold = 0.5 
            logger.warning("Keine normalen Daten gefunden. Nutze Fallback-Threshold 0.5")
            
    logger.info(f"Evaluated with Threshold: {threshold:.6f}")

    # 3. Event Detection & Matching
    detected_true_positives = 0
    detected_false_positives = 0
    total_true_events = 0
    
    # Listen für Datei-Level Klassifikation (Krank vs Gesund)
    file_y_true = []
    file_y_pred = []

    window_sec = config.data.window_ms / 1000.0

    for fname, segments in file_predictions.items():
        # Segmente zeitlich sortieren
        segments.sort(key=lambda x: x['start'])
        
    
        csv_path = os.path.join(config.data.anomaly_csv_dir, fname + ".csv")
        true_events = load_anomaly_annotations(csv_path) if os.path.exists(csv_path) else []
        
        # Label für Datei-Level Metriken: Ist die Datei krank?
        has_anomaly = len(true_events) > 0
        file_y_true.append(1 if has_anomaly else 0)
        
        # Predicted Events bilden 
        pred_events = []
        current_event_start = None
        last_seg_end = 0
        
        for seg in segments:
            is_anomaly = seg['error'] > threshold
            seg_end = seg['start'] + window_sec
            
            if is_anomaly:
                if current_event_start is None:
                    current_event_start = seg['start']

                last_seg_end = seg_end
            else:
                if current_event_start is not None:
                    # Lücke gefunden -> Event abschließen
                    pred_events.append((current_event_start, last_seg_end))
                    current_event_start = None
        
        # Letztes offenes Event schließen
        if current_event_start is not None:
            pred_events.append((current_event_start, last_seg_end))
            
        # Prediction für Datei-Level: Haben wir was gefunden?
        file_y_pred.append(1 if len(pred_events) > 0 else 0)

        # Matching (IoU mit Ground Truth)
        matched_true_indices = set()
        
        for p_start, p_end in pred_events:
            hit = False
            for i, (t_start, t_end) in enumerate(true_events):
                iou = compute_iou(p_start, p_end, t_start, t_end)
                # IoU > 0.05 bedeutet: Wenn sie sich auch nur leicht berühren, gilt es als Treffer
                if iou > 0.05: 
                    hit = True
                    matched_true_indices.add(i)
            
            if hit:
                detected_true_positives += 1
            else:
                detected_false_positives += 1
                
        total_true_events += len(true_events)

    # Metriken berechnen
    
    # Event-Level Metriken
    precision = detected_true_positives / (detected_true_positives + detected_false_positives + 1e-10)
    # Recall Approximation: Gefundene Events / Totale echte Events
    recall = detected_true_positives / (total_true_events + 1e-10) 
    f1_event = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    # File-Level Metriken
    file_acc = accuracy_score(file_y_true, file_y_pred)
    file_f1 = f1_score(file_y_true, file_y_pred, zero_division=0)

    metrics = {
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1_event,
        "file_accuracy": file_acc,
        "file_f1": file_f1,
        "total_true_events": total_true_events,
        "detected_fps": detected_false_positives,
        "detected_tps": detected_true_positives,
        "threshold_used": threshold
    }
    
    return metrics