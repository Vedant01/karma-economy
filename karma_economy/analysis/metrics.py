"""
Metrics module for Karma Economy analysis.

Provides functions for computing inequality measures, network statistics,
and other quantitative metrics.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from scipy import stats


def compute_gini(values: np.ndarray) -> float:
    """
    Compute Gini coefficient for a distribution.
    
    Args:
        values: Array of values (e.g., karma distribution)
        
    Returns:
        Gini coefficient in [0, 1] (0 = perfect equality, 1 = perfect inequality)
    """
    values = np.asarray(values).flatten()
    if len(values) == 0:
        return 0.0
    
    # Handle negative values by shifting
    values = values - values.min() + 1e-10
    
    # Sort values
    sorted_values = np.sort(values)
    n = len(values)
    
    # Compute Gini using the formula: G = (2 * sum(i * x_i) - (n+1) * sum(x_i)) / (n * sum(x_i))
    cumsum = np.cumsum(sorted_values)
    total = cumsum[-1]
    
    if total == 0:
        return 0.0
    
    gini = (2 * np.sum((np.arange(1, n + 1) * sorted_values)) - (n + 1) * total) / (n * total)
    return float(np.clip(gini, 0, 1))


def compute_theil(values: np.ndarray) -> float:
    """
    Compute Theil index (generalized entropy index with α=1).
    
    The Theil index is more sensitive to changes at the top of the distribution.
    
    Args:
        values: Array of positive values
        
    Returns:
        Theil index (0 = perfect equality, higher = more inequality)
    """
    values = np.asarray(values).flatten()
    values = values[values > 0]  # Filter non-positive
    
    if len(values) == 0:
        return 0.0
    
    mean_val = np.mean(values)
    if mean_val <= 0:
        return 0.0
    
    # Theil = (1/n) * sum(x_i / μ * ln(x_i / μ))
    ratios = values / mean_val
    theil = np.mean(ratios * np.log(ratios))
    
    return float(max(0, theil))


def compute_pareto_exponent(values: np.ndarray, x_min: Optional[float] = None) -> Tuple[float, float]:
    """
    Estimate Pareto exponent (power-law tail) using MLE.
    
    For distributions following P(x) ∝ x^(-α), estimates α.
    
    Args:
        values: Array of values
        x_min: Minimum value threshold (auto-estimated if None)
        
    Returns:
        Tuple of (alpha, x_min)
    """
    values = np.asarray(values).flatten()
    values = values[values > 0]
    
    if len(values) < 10:
        return (2.0, 1.0)  # Default
    
    # Auto-estimate x_min as median
    if x_min is None:
        x_min = np.median(values)
    
    # Filter to tail
    tail = values[values >= x_min]
    
    if len(tail) < 5:
        x_min = np.percentile(values, 50)
        tail = values[values >= x_min]
    
    if len(tail) < 2:
        return (2.0, float(x_min))
    
    # MLE estimator: α = 1 + n / sum(ln(x_i / x_min))
    n = len(tail)
    log_sum = np.sum(np.log(tail / x_min))
    
    if log_sum <= 0:
        return (2.0, float(x_min))
    
    alpha = 1 + n / log_sum
    
    return (float(alpha), float(x_min))


def compute_lorenz_curve(values: np.ndarray, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Lorenz curve for a distribution.
    
    Args:
        values: Array of values
        n_points: Number of points on the curve
        
    Returns:
        Tuple of (cumulative_population_fraction, cumulative_value_fraction)
    """
    values = np.asarray(values).flatten()
    values = np.sort(values)
    
    if len(values) == 0:
        return np.array([0, 1]), np.array([0, 1])
    
    n = len(values)
    cumsum = np.cumsum(values)
    total = cumsum[-1]
    
    if total == 0:
        return np.linspace(0, 1, n_points), np.linspace(0, 1, n_points)
    
    # Interpolate to fixed number of points
    pop_fractions = np.linspace(0, 1, n_points)
    indices = (pop_fractions * (n - 1)).astype(int)
    value_fractions = cumsum[indices] / total
    
    # Ensure starts at 0, ends at 1
    pop_fractions[0], pop_fractions[-1] = 0, 1
    value_fractions[0], value_fractions[-1] = 0, 1
    
    return pop_fractions, value_fractions


def compute_palma_ratio(values: np.ndarray) -> float:
    """
    Compute Palma ratio: share of top 10% / share of bottom 40%.
    
    Args:
        values: Array of values
        
    Returns:
        Palma ratio (higher = more inequality)
    """
    values = np.asarray(values).flatten()
    if len(values) < 10:
        return 1.0
    
    sorted_values = np.sort(values)
    n = len(values)
    
    bottom_40_idx = int(n * 0.4)
    top_10_idx = int(n * 0.9)
    
    bottom_40_sum = sorted_values[:bottom_40_idx].sum()
    top_10_sum = sorted_values[top_10_idx:].sum()
    
    if bottom_40_sum == 0:
        return float('inf')
    
    return float(top_10_sum / bottom_40_sum)


def compute_reciprocity_index(edge_weights: Dict[Tuple[int, int], float]) -> float:
    """
    Compute reciprocity index based on edge weights.
    
    Args:
        edge_weights: Dictionary mapping (node1, node2) -> trust weight
        
    Returns:
        Average trust weight (proxy for reciprocity)
    """
    if not edge_weights:
        return 0.0
    
    return float(np.mean(list(edge_weights.values())))


def compute_trust_dispersion(trust_values: List[float]) -> float:
    """
    Compute dispersion (coefficient of variation) of trust values.
    
    Args:
        trust_values: List of trust values
        
    Returns:
        Coefficient of variation (std / mean)
    """
    if not trust_values:
        return 0.0
    
    values = np.array(trust_values)
    mean_val = np.mean(values)
    
    if mean_val == 0:
        return 0.0
    
    return float(np.std(values) / mean_val)


def sliding_window_statistics(
    timeseries: np.ndarray,
    window_size: int = 100
) -> Dict[str, np.ndarray]:
    """
    Compute sliding window statistics on a timeseries.
    
    Args:
        timeseries: 1D array of values over time
        window_size: Size of sliding window
        
    Returns:
        Dictionary with 'mean', 'std', 'min', 'max' arrays
    """
    timeseries = np.asarray(timeseries)
    n = len(timeseries)
    
    if n < window_size:
        return {
            'mean': np.array([np.mean(timeseries)]),
            'std': np.array([np.std(timeseries)]),
            'min': np.array([np.min(timeseries)]),
            'max': np.array([np.max(timeseries)]),
        }
    
    # Use cumsum for efficient sliding window
    cumsum = np.cumsum(np.insert(timeseries, 0, 0))
    means = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
    
    # For std, min, max we need to iterate (or use stride tricks)
    n_windows = n - window_size + 1
    stds = np.zeros(n_windows)
    mins = np.zeros(n_windows)
    maxs = np.zeros(n_windows)
    
    for i in range(n_windows):
        window = timeseries[i:i + window_size]
        stds[i] = np.std(window)
        mins[i] = np.min(window)
        maxs[i] = np.max(window)
    
    return {
        'mean': means,
        'std': stds,
        'min': mins,
        'max': maxs,
    }


def detect_phase_transition(
    timeseries: np.ndarray,
    threshold: float = 3.0
) -> List[int]:
    """
    Detect phase transitions as points where derivative exceeds threshold standard deviations.
    
    Args:
        timeseries: 1D array of values over time
        threshold: Number of standard deviations for detection
        
    Returns:
        List of timesteps where transitions detected
    """
    timeseries = np.asarray(timeseries)
    if len(timeseries) < 10:
        return []
    
    # Compute derivative
    derivative = np.diff(timeseries)
    
    # Detect outliers (beyond threshold standard deviations)
    mean_deriv = np.mean(derivative)
    std_deriv = np.std(derivative)
    
    if std_deriv == 0:
        return []
    
    z_scores = np.abs((derivative - mean_deriv) / std_deriv)
    transitions = np.where(z_scores > threshold)[0].tolist()
    
    return transitions


def compute_network_metrics(graph) -> Dict[str, float]:
    """
    Compute standard network metrics.
    
    Args:
        graph: NetworkX graph
        
    Returns:
        Dictionary of network metrics
    """
    import networkx as nx
    
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    
    if n_nodes == 0:
        return {
            'n_nodes': 0,
            'n_edges': 0,
            'density': 0,
            'clustering': 0,
            'avg_degree': 0,
        }
    
    degrees = [d for n, d in graph.degree()]
    
    return {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'density': nx.density(graph),
        'clustering': nx.average_clustering(graph),
        'avg_degree': float(np.mean(degrees)),
        'max_degree': int(np.max(degrees)) if degrees else 0,
        'n_components': nx.number_connected_components(graph),
    }


def bootstrap_confidence_interval(
    values: np.ndarray,
    statistic_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a statistic.
    
    Args:
        values: Array of values
        statistic_fn: Function to compute statistic
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level
        seed: Random seed
        
    Returns:
        Tuple of (point_estimate, lower_bound, upper_bound)
    """
    values = np.asarray(values)
    n = len(values)
    
    rng = np.random.default_rng(seed)
    
    # Point estimate
    point_estimate = statistic_fn(values)
    
    # Bootstrap
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        bootstrap_stats.append(statistic_fn(sample))
    
    bootstrap_stats = np.array(bootstrap_stats)
    
    # Confidence interval
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
    upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)
    
    return (float(point_estimate), float(lower), float(upper))
