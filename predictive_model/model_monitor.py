#!/usr/bin/env python
"""
Model performance monitoring utilities.
Tracks prediction logs and evaluates model accuracy over time.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from config import MODEL_DIR

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _prediction_logs_dir() -> str:
    """Return the shared prediction-log directory for this checkout."""
    configured = os.getenv(
        "PREDICTION_LOGS_DIR",
        os.path.join(PROJECT_ROOT, "logs"),
    )
    if not os.path.isabs(configured):
        configured = os.path.join(PROJECT_ROOT, configured)
    return configured



def log_prediction(symbol: str, mode: str, predicted_prob: float, price: float, prediction_details: dict = None):
    """
    ✨ ENHANCED: Log predictions with optional multi-class details
    
    Args:
        symbol: Stock symbol
        mode: Model mode (daily, intraday_mr, intraday_mom)
        predicted_prob: Final probability (0-1)
        price: Current price
        prediction_details: Optional dict with multi-class breakdown
    """
    from datetime import datetime
    import os
    import pandas as pd
    
    log_dir = _prediction_logs_dir()
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f"predictions_{symbol}.csv")
    
    # Build log entry
    entry = {
        'timestamp': datetime.now().isoformat(),
        'symbol': symbol,
        'mode': mode,
        'predicted_prob': predicted_prob,
        'price': price,
    }
    
    # ✨ NEW: Add multi-class details if available
    if prediction_details and isinstance(prediction_details, dict):
        entry['predicted_class'] = prediction_details.get('predicted_class')
        entry['predicted_class_name'] = prediction_details.get('predicted_class_name')
        entry['confidence'] = prediction_details.get('confidence')
        entry['bullish_prob'] = prediction_details.get('bullish_prob')
        entry['bearish_prob'] = prediction_details.get('bearish_prob')
        entry['flat_prob'] = prediction_details.get('flat_prob')
        entry['movement_prob'] = prediction_details.get('movement_prob')
        entry['movement_threshold'] = prediction_details.get('movement_threshold')
        entry['target_horizon'] = prediction_details.get('target_horizon')
        entry['target_min_move'] = prediction_details.get('target_min_move')
        entry['target_contract_version'] = prediction_details.get('target_contract_version')
        # Score the meaningful-up event used by the corrected training contract.
        # The strategy's conditional direction score remains separately visible.
        if (prediction_details.get('target_contract_version') == 2
                and prediction_details.get('model_type') == 'two_stage'):
            entry['strategy_probability'] = predicted_prob
            entry['predicted_prob'] = prediction_details['bullish_prob']

        
        # Class breakdown
        breakdown = prediction_details.get('class_breakdown', {})
        entry['prob_strong_down'] = breakdown.get('strong_down')
        entry['prob_weak_down'] = breakdown.get('weak_down')
        entry['prob_flat'] = breakdown.get('flat')
        entry['prob_weak_up'] = breakdown.get('weak_up')
        entry['prob_strong_up'] = breakdown.get('strong_up')
    
    # Pooled forecasts are defined at completed-bar availability, not at the
    # five-minute polling time/current quote. Keep their 60-minute labels aligned.
    if (prediction_details or {}).get("feature_contract") in {"pooled_compact_intraday_v1", "pooled_compact_daily_v1"}:
        timestamp = pd.Timestamp(prediction_details["feature_available_at"])
        if timestamp.tzinfo is None:
            raise ValueError("Pooled prediction availability must be timezone aware")
        entry["timestamp"] = timestamp.isoformat()
        entry["price"] = float(prediction_details["feature_close_price"])
        if os.path.exists(log_file):
            previous = pd.read_csv(log_file, usecols=lambda name: name in {"timestamp", "mode"})
            same_time = pd.to_datetime(previous["timestamp"], utc=True, format="mixed", errors="coerce").eq(timestamp)
            if (same_time & previous["mode"].eq(mode)).any():
                return  # Repeated polling of the same completed feature bar.

    # Append to CSV
    df_entry = pd.DataFrame([entry])
    
    if os.path.exists(log_file):
        existing_columns = list(pd.read_csv(log_file, nrows=0).columns)
        new_columns = [column for column in df_entry.columns if column not in existing_columns]
        if new_columns:
            existing = pd.read_csv(log_file)
            for column in new_columns:
                existing[column] = np.nan
            existing_columns.extend(new_columns)
            existing.to_csv(log_file, mode='w', header=True, index=False)
        df_entry = df_entry.reindex(columns=existing_columns)
        df_entry.to_csv(log_file, mode='a', header=False, index=False)
    else:
        df_entry.to_csv(log_file, mode='w', header=True, index=False)



def evaluate_predictions(
    symbol: str,
    mode: str,
    lookback_days: int = 7,
    logs_dir: str = None,
) -> Dict:
    """
    Evaluate model performance from logged predictions.

    Args:
        symbol: Stock symbol
        mode: Model mode
        lookback_days: Days of history to analyze
        logs_dir: Directory containing logs

    Returns:
        Dict with metrics (accuracy, brier_score, calibration_error, etc.)
    """
    logs_dir = logs_dir or _prediction_logs_dir()
    filename = f"predictions_{symbol.upper()}.csv"
    path = os.path.join(logs_dir, filename)

    if not os.path.exists(path):
        return {
            'sample_size': 0,
            'accuracy': 0.0,
            'brier_score': 1.0,
            'calibration_error': 0.0,
            'log_loss': 10.0
        }

    try:
        df = pd.read_csv(path)

        # Fresh prediction logs do not have outcome columns until
        # outcome_tracker.py has resolved at least one prediction horizon.
        # That is a normal monitoring state, not an evaluation error.
        required_columns = {'actual_outcome', 'predicted_prob'}
        if not required_columns.issubset(df.columns):
            return {
                'sample_size': 0,
                'accuracy': 0.0,
                'brier_score': 1.0,
                'calibration_error': 0.0,
                'log_loss': 10.0
            }

        # ✅ Convert timestamp to datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
            df = df.dropna(subset=['timestamp'])

        # Filter by lookback
        cutoff = pd.Timestamp.utcnow() - timedelta(days=lookback_days)
        df = df[df['timestamp'] >= cutoff].copy()

        if 'mode' in df.columns:
            df = df[df['mode'] == mode].copy()

        # Outcomes must be populated by the horizon-aware outcome tracker.
        df = df.dropna(subset=['actual_outcome', 'predicted_prob'])

        if len(df) < 5:
            return {
                'sample_size': len(df),
                'accuracy': 0.0,
                'brier_score': 1.0,
                'calibration_error': 0.0,
                'log_loss': 10.0
            }

        y_true = df['actual_outcome'].astype(int).values
        y_pred_prob = df['predicted_prob'].values
        y_pred = (y_pred_prob >= 0.5).astype(int)

        # Calculate metrics
        acc = accuracy_score(y_true, y_pred)
        brier = brier_score_loss(y_true, y_pred_prob)

        try:
            ll = log_loss(y_true, y_pred_prob, labels=[0, 1])
        except:
            ll = 10.0

        # Calibration error
        avg_pred = float(np.mean(y_pred_prob))
        actual_rate = float(np.mean(y_true))
        calib_error = abs(avg_pred - actual_rate)

        return {
            'sample_size': len(df),
            'accuracy': float(acc),
            'brier_score': float(brier),
            'calibration_error': float(calib_error),
            'log_loss': float(ll),
            'avg_predicted_prob': avg_pred,
            'actual_win_rate': actual_rate
        }

    except Exception as e:
        print(f"[ERROR] evaluate_predictions({symbol}, {mode}): {e}")
        return {
            'sample_size': 0,
            'accuracy': 0.0,
            'brier_score': 1.0,
            'calibration_error': 0.0,
            'log_loss': 10.0
        }


class ModelMonitor:
    def __init__(self, logs_dir: str = None):
        self.logs_dir = logs_dir or _prediction_logs_dir()
        os.makedirs(self.logs_dir, exist_ok=True)


    def _get_prediction_log_path(self, symbol: str, mode: str) -> str:
        """Get path to prediction log CSV."""
        return os.path.join(self.logs_dir, f"predictions_{symbol.upper()}.csv")


    def _load_prediction_log(self, symbol: str, lookback_days: int = 7) -> pd.DataFrame:
        """
        Load prediction log with proper datetime handling.

        ✅ FIX: Convert timestamp column to datetime BEFORE any comparisons.
        """
        path = self._get_prediction_log_path(symbol, "")

        if not os.path.exists(path):
            return pd.DataFrame()

        try:
            df = pd.read_csv(path)

            # ✅ CRITICAL FIX: Convert timestamp to datetime IMMEDIATELY
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
                df = df.dropna(subset=['timestamp'])  # Remove invalid timestamps
            else:
                return pd.DataFrame()

            # Now safe to do datetime comparisons
            cutoff = pd.Timestamp.utcnow() - timedelta(days=lookback_days)
            df = df[df['timestamp'] >= cutoff].copy()

            return df.sort_values('timestamp')

        except Exception as e:
            print(f"[ERROR] _load_prediction_log({symbol}): {e}")
            return pd.DataFrame()


    def get_performance_metrics(
        self,
        symbol: str,
        mode: str,
        lookback_days: int = 7
    ) -> Dict:
        """
        Calculate model performance metrics from prediction logs.

        Args:
            symbol: Stock symbol
            mode: 'daily', 'intraday_mr', or 'intraday_mom'
            lookback_days: Days of history to analyze

        Returns:
            Dict with accuracy, calibration_error, brier_score, etc.
        """
        df = self._load_prediction_log(symbol, lookback_days)

        if df.empty or len(df) < 5:
            return {
                'sample_size': 0,
                'accuracy': 0.0,
                'calibration_error': 0.0,
                'brier_score': 1.0,
                'log_loss': 10.0,
                'avg_predicted_prob': 0.5,
                'actual_win_rate': 0.5
            }

        prob_col = 'predicted_prob'
        required = {'mode', 'actual_outcome', prob_col}
        if not required.issubset(df.columns):
            return {
                'sample_size': 0,
                'accuracy': 0.0,
                'calibration_error': 0.0,
                'brier_score': 1.0,
                'log_loss': 10.0,
                'avg_predicted_prob': 0.5,
                'actual_win_rate': 0.5
            }

        df = df[df['mode'] == mode].copy()
        df = df.dropna(subset=['actual_outcome', prob_col])

        if len(df) < 5:
            return {
                'sample_size': len(df),
                'accuracy': 0.0,
                'calibration_error': 0.0,
                'brier_score': 1.0,
                'log_loss': 10.0,
                'avg_predicted_prob': 0.5,
                'actual_win_rate': 0.5
            }

        y_true = df['actual_outcome'].astype(int).values
        y_pred_prob = df[prob_col].values
        y_pred = (y_pred_prob >= 0.5).astype(int)

        # Metrics
        acc = accuracy_score(y_true, y_pred)
        brier = brier_score_loss(y_true, y_pred_prob)

        try:
            ll = log_loss(y_true, y_pred_prob, labels=[0, 1])
        except:
            ll = 10.0

        # Calibration error (expected vs actual)
        avg_pred = float(np.mean(y_pred_prob))
        actual_win_rate = float(np.mean(y_true))
        calib_error = abs(avg_pred - actual_win_rate)

        return {
            'sample_size': len(df),
            'accuracy': float(acc),
            'calibration_error': float(calib_error),
            'brier_score': float(brier),
            'log_loss': float(ll),
            'avg_predicted_prob': avg_pred,
            'actual_win_rate': actual_win_rate
        }


    def needs_retraining(
        self,
        symbol: str,
        mode: str,
        lookback_days: int = 7
    ) -> Tuple[bool, str]:
        """
        Determine if a model needs retraining based on performance.

        Returns:
            (needs_retrain: bool, reason: str)
        """
        metrics = self.get_performance_metrics(symbol, mode, lookback_days)

        if metrics['sample_size'] < 5:
            return False, "Insufficient data"

        # Thresholds
        if metrics['accuracy'] < 0.48:
            return True, f"Low accuracy: {metrics['accuracy']:.2%}"

        if metrics['calibration_error'] > 0.15:
            return True, f"Poor calibration: {metrics['calibration_error']:.2%}"

        if metrics['brier_score'] > 0.30:
            return True, f"High Brier score: {metrics['brier_score']:.4f}"

        return False, "Performing well"


    def cleanup_old_logs(self, days_to_keep: int = 30):
        """Remove prediction logs older than specified days."""
        cutoff = pd.Timestamp.utcnow() - timedelta(days=days_to_keep)

        for filename in os.listdir(self.logs_dir):
            if not filename.startswith("predictions_") or not filename.endswith(".csv"):
                continue

            path = os.path.join(self.logs_dir, filename)

            try:
                df = pd.read_csv(path)

                # ✅ FIX: Convert timestamp before comparison
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
                    df = df.dropna(subset=['timestamp'])

                    # Keep only recent data
                    df_clean = df[df['timestamp'] >= cutoff]

                    if len(df_clean) < len(df):
                        df_clean.to_csv(path, index=False)
                        print(f"✅ Cleaned {filename}: {len(df)} → {len(df_clean)} rows")

            except Exception as e:
                print(f"⚠️ Error cleaning {filename}: {e}")


# Add this near the bottom of model_monitor.py, after the ModelMonitor class definition
_monitor_instance = None

def get_monitor(logs_dir: str = "logs") -> ModelMonitor:
    """
    Get or create singleton ModelMonitor instance.
    
    Args:
        logs_dir: Directory for prediction logs
        
    Returns:
        ModelMonitor instance
    """
    global _monitor_instance
    
    if _monitor_instance is None:
        _monitor_instance = ModelMonitor(logs_dir=logs_dir)
    
    return _monitor_instance
