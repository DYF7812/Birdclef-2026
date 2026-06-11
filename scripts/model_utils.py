"""
Some common utility functions used often in model training and inference
"""

import pandas as pd
import numpy as np

# ============================================================================
# Evaluation Metric Calculation Functions
# Inner: Pure math logic, accelerated by Numba (prefixed with underscore)
# ==========================================
# Check if Numba is installed
import multiprocessing
NUMBA_ENABLED = False
try:
    from numba import njit
    NUMBA_ENABLED = True
    if multiprocessing.current_process().name == 'MainProcess':
        print("[Numba] Installed, using Numba for acceleration")
except ImportError:
    if multiprocessing.current_process().name == 'MainProcess':
        print("[Numba] Not installed, using pure Numpy version")
    pass

# Numpy version of fast_auc, used when Numba is not installed
def _fast_auc_numpy(y_true, y_prob):
    idx = np.argsort(y_prob)
    y_true_sorted = y_true[idx]
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    rank = np.arange(1, len(y_true) + 1)
    pos_rank_sum = np.sum(rank[y_true_sorted == 1])
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

def _fast_logloss_numpy(y_true, y_prob):
    eps = 1e-15
    # Clip probabilities to [eps, 1 - eps] to prevent log(0)
    p = np.clip(y_prob, eps, 1.0 - eps)
    
    # Vectorized calculation using Numpy C-backend for speed
    loss = -np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return loss

# Numba accelerated version of fast_auc, used when Numba is installed
if NUMBA_ENABLED:
    @njit
    def _fast_auc_numba(y_true, y_prob):
        n = len(y_true)
        
        # Sort indices by y_prob in descending order
        idx = np.argsort(y_prob)[::-1]
        y_true_sorted = y_true[idx]
        y_prob_sorted = y_prob[idx]
        
        tp = 0.0
        fp = 0.0
        tp_prev = 0.0
        fp_prev = 0.0
        area = 0.0
        
        for i in range(n):
            if y_true_sorted[i] == 1:
                tp += 1.0
            else:
                fp += 1.0
                
            # Accumulate trapezoidal area when end is reached or prob change detected
            if i == n - 1 or y_prob_sorted[i] != y_prob_sorted[i+1]:
                area += (fp - fp_prev) * (tp + tp_prev) / 2.0
                tp_prev = tp
                fp_prev = fp
                
        if tp == 0 or fp == 0:
            return 0.5
            
        return area / (tp * fp)

    @njit
    def _fast_logloss_numba(y_true, y_prob):
        n = len(y_true)
        loss_sum = 0.0
        eps = 1e-15
        
        # Compared to Numpy, Numba avoids overhead of creating temporary clipped arrays
        for i in range(n):
            p = y_prob[i]
            # Manual clip
            if p < eps:
                p = eps
            elif p > 1.0 - eps:
                p = 1.0 - eps
                
            # Accumulate log loss
            if y_true[i] == 1:
                loss_sum -= np.log(p)
            else:
                loss_sum -= np.log(1.0 - p)
                
        return loss_sum / n

# ==========================================
# Outer: Regular Python functions, handling data cleaning and multi-label
# ==========================================
def fast_auc(y_true, y_prob, skip_empty=False):
    """
    Fast AUC calculation wrapper. Supports 1D and 2D (multi-label macro average).
    - skip_empty: If True, ignore classes with zero positive samples (sum == 0).
    Automatically handles Pandas Series, DataFrames, lists, or Numpy arrays.
    """
    if not NUMBA_ENABLED:
        _func = _fast_auc_numpy
    else:
        _func = _fast_auc_numba
    
    # Handle y_true
    if isinstance(y_true, (pd.Series, pd.DataFrame)):
        y_true_np = y_true.values
    else:
        y_true_np = np.asarray(y_true)
        
    # Handle y_prob
    if isinstance(y_prob, (pd.Series, pd.DataFrame)):
        y_prob_np = y_prob.values
    else:
        y_prob_np = np.asarray(y_prob)
        
    # Multi-label or 1D check
    if y_true_np.ndim == 1 or (y_true_np.ndim == 2 and y_true_np.shape[1] == 1):
        try:
            return _func(y_true_np.ravel(), y_prob_np.ravel())
        except:
            return 0.5
    else:
        # Multi-label: compute macro AUC (average of column-wise AUCs)
        n_labels = y_true_np.shape[1]
        n_samples = y_true_np.shape[0]
        scores = []
        
        # Pre-compute sums if skip_empty is requested
        col_sums = y_true_np.sum(axis=0) if skip_empty else None
        
        for i in range(n_labels):
            if skip_empty:
                s = col_sums[i]
                # Skip if class has no positives (all-negative) or no negatives (all-positive):
                # AUC is undefined in both cases; forcing 0.5 would bias the macro average.
                if s == 0 or s == n_samples:
                    continue
            
            try:
                scores.append(_func(y_true_np[:, i], y_prob_np[:, i]))
            except Exception:
                pass
                
        return np.mean(scores) if scores else float("nan")


def fast_logloss(y_true, y_prob):
    """
    Fast LogLoss calculation wrapper. Supports 1D and 2D (multi-label macro average).
    """
    # Handle y_true
    if isinstance(y_true, (pd.Series, pd.DataFrame)):
        y_true_np = y_true.values
    else:
        y_true_np = np.asarray(y_true)
        
    # Handle y_prob
    if isinstance(y_prob, (pd.Series, pd.DataFrame)):
        y_prob_np = y_prob.values
    else:
        y_prob_np = np.asarray(y_prob)
        
    # Multi-label or 1D check
    if y_true_np.ndim == 1 or (y_true_np.ndim == 2 and y_true_np.shape[1] == 1):
        if NUMBA_ENABLED:
            return _fast_logloss_numba(y_true_np.ravel(), y_prob_np.ravel())
        else:
            return _fast_logloss_numpy(y_true_np.ravel(), y_prob_np.ravel())
    else:
        # Multi-label case
        if NUMBA_ENABLED:
            n_labels = y_true_np.shape[1]
            total_loss = 0.0
            for i in range(n_labels):
                total_loss += _fast_logloss_numba(y_true_np[:, i], y_prob_np[:, i])
            return total_loss / n_labels
        else:
            # Vectorized multi-label calculation in Numpy
            return _fast_logloss_numpy(y_true_np, y_prob_np)


def macro_fast_auc(y_true, y_score):
    """
    Convenience wrapper for Macro AUC, skipping classes with no positive samples.
    """
    return fast_auc(y_true, y_score, skip_empty=True)

