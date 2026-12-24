"""Prediction interval calibration (CQR) and comprehensive evaluation metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)


@dataclass(frozen=True)
class CQRCalibrationResult:
    nominal_coverage: float
    alpha: float
    finite_sample_level: float
    q_hat_log: float
    calibration_size: int
    raw_val_coverage: float
    calibrated_val_coverage: float
    val_quantile_crossing_rate: float


def compute_empirical_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> float:
    """Fraction of observed targets falling inside [y_lower, y_upper]."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute empirical coverage on an empty array.")
    covered = (y_true >= y_lower) & (y_true <= y_upper)
    return float(np.mean(covered))


def compute_pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float,
) -> float:
    """Standard pinball (quantile) loss."""
    if not (0.0 < quantile < 1.0):
        raise ValueError("Quantile must be strictly between 0 and 1.")
    if len(y_true) == 0:
        raise ValueError("Cannot compute pinball loss on an empty array.")
    errors = y_true - y_pred
    loss = np.maximum(quantile * errors, (quantile - 1.0) * errors)
    return float(np.mean(loss))


def compute_quantile_crossing_rate(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> float:
    """Fraction of predictions violating p10 <= p50 <= p90."""
    if len(p50) == 0:
        raise ValueError("Cannot compute crossing rate on empty arrays.")
    crossed = (p10 > p50) | (p50 > p90) | (p10 > p90)
    return float(np.mean(crossed))


def enforce_quantile_order(
    lower: np.ndarray,
    median: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce non-crossing non-negative quantiles lower <= median <= upper."""
    stacked = np.vstack([lower, median, upper])
    sorted_q = np.sort(stacked, axis=0)
    low_out = np.maximum(0.0, sorted_q[0])
    med_out = np.maximum(0.0, sorted_q[1])
    high_out = np.maximum(0.0, sorted_q[2])
    return low_out, med_out, high_out


def fit_cqr_log_calibrator(
    y_val_log: np.ndarray,
    raw_low_log: np.ndarray,
    raw_med_log: np.ndarray,
    raw_high_log: np.ndarray,
    alpha: float = 0.20,
) -> CQRCalibrationResult:
    """Fit Conformalized Quantile Regression (Romano et al., 2019) on validation residuals in log1p space.

    Operating in log1p space keeps interval widening scale-invariant across
    creators spanning multiple orders of magnitude in view counts.
    """
    n = len(y_val_log)
    if n == 0:
        raise ValueError("Validation set for calibration cannot be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    crossing_rate = compute_quantile_crossing_rate(raw_low_log, raw_med_log, raw_high_log)
    low_ord, med_ord, high_ord = enforce_quantile_order(raw_low_log, raw_med_log, raw_high_log)
    raw_cov = compute_empirical_coverage(y_val_log, low_ord, high_ord)

    scores = np.maximum(low_ord - y_val_log, y_val_log - high_ord)
    finite_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat_log = float(np.quantile(scores, finite_level, method="higher"))

    cal_low, _, cal_high = apply_cqr_log_bounds(low_ord, med_ord, high_ord, q_hat_log)
    cal_cov = compute_empirical_coverage(y_val_log, cal_low, cal_high)

    return CQRCalibrationResult(
        nominal_coverage=round(1.0 - alpha, 4),
        alpha=alpha,
        finite_sample_level=round(finite_level, 6),
        q_hat_log=q_hat_log,
        calibration_size=n,
        raw_val_coverage=round(raw_cov, 6),
        calibrated_val_coverage=round(cal_cov, 6),
        val_quantile_crossing_rate=round(crossing_rate, 6),
    )


def apply_cqr_log_bounds(
    raw_low_log: np.ndarray,
    raw_med_log: np.ndarray,
    raw_high_log: np.ndarray,
    q_hat_log: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply CQR log-space shift and enforce non-crossing quantile ordering."""
    low_ord, med_ord, high_ord = enforce_quantile_order(raw_low_log, raw_med_log, raw_high_log)
    cal_low = np.maximum(0.0, low_ord - q_hat_log)
    cal_high = np.maximum(0.0, high_ord + q_hat_log)
    # Keep median inside [cal_low, cal_high] if q_hat_log < 0 narrowed bounds
    cal_low = np.minimum(cal_low, med_ord)
    cal_high = np.maximum(cal_high, med_ord)
    return cal_low, med_ord, cal_high


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute point prediction metrics in view space and log1p space (RMSLE)."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute point metrics on empty arrays.")
    y_true_clean = np.maximum(0.0, y_true.astype(float))
    y_pred_clean = np.maximum(0.0, y_pred.astype(float))

    mae = float(mean_absolute_error(y_true_clean, y_pred_clean))
    med_ae = float(median_absolute_error(y_true_clean, y_pred_clean))
    rmse = float(root_mean_squared_error(y_true_clean, y_pred_clean))
    rmsle = float(root_mean_squared_error(np.log1p(y_true_clean), np.log1p(y_pred_clean)))
    r2 = float(r2_score(y_true_clean, y_pred_clean)) if len(y_true_clean) >= 2 else 0.0
    r2_log = (
        float(r2_score(np.log1p(y_true_clean), np.log1p(y_pred_clean)))
        if len(y_true_clean) >= 2
        else 0.0
    )
    mape_mask = y_true_clean > 0
    mape_pct = (
        float(np.mean(np.abs(y_true_clean[mape_mask] - y_pred_clean[mape_mask]) / y_true_clean[mape_mask]) * 100.0)
        if np.any(mape_mask)
        else 0.0
    )

    return {
        "mae": round(mae, 2),
        "median_ae": round(med_ae, 2),
        "rmse": round(rmse, 2),
        "rmsle": round(rmsle, 6),
        "r2": round(r2, 6),
        "r2_log": round(r2_log, 6),
        "mape_pct": round(mape_pct, 2),
    }
