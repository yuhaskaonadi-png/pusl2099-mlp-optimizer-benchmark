"""
data.py - Data Pipeline and Feature Engineering Module
Owner: Member 1 (Data Lead)

Responsibilities:
1. Load and parse raw datasets (or generate synthetic TSP instances).
2. Clean, validate, and normalise/scale continuous spatial and route features.
3. Formulate the TSP decision task as an MLP classification problem
   (e.g., input = current city state + remaining unvisited mask; label = next city).
4. Perform deterministic train / validation / test splits using a fixed random seed.
5. Provide a unified get_data() function returning consistent numpy arrays for benchmarking.
"""

from typing import Dict, Tuple, Optional
import numpy as np


def load_dataset(file_path: str) -> np.ndarray:
    """
    Load raw city coordinates or routing records from a CSV/text file.

    Parameters
    ----------
    file_path : str
        Path to the dataset file.

    Returns
    -------
    np.ndarray
        Raw data array containing coordinates and/or tour information.

    Notes
    -----
    TODO [Member 1]: Implement file reading (e.g., using pandas or numpy.genfromtxt),
    handle missing values, and validate column schemas.
    """
    raise NotImplementedError("TODO [Member 1]: Implement load_dataset().")


def generate_synthetic_tsp_data(
    num_cities: int = 10,
    num_samples: int = 1000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic TSP routing instances to test algorithmic hypotheses and scaling.

    Parameters
    ----------
    num_cities : int, default=10
        Number of cities to visit in the TSP tour instance.
    num_samples : int, default=1000
        Number of routing decision state-action pairs to generate.
    seed : int, default=42
        Deterministic random seed for reproducibility.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        X: Feature matrix of shape (num_samples, feature_dim), e.g., current city coordinates,
           distance vector to other cities, and binary mask of unvisited cities.
        y: Target label vector/matrix of shape (num_samples,) or one-hot (num_samples, num_cities)
           representing the optimal or heuristic next city index.

    Notes
    -----
    TODO [Member 1]: Implement synthetic instance generation using Euclidean 2D coordinates,
    solve via heuristic (e.g., Nearest Neighbour or 2-opt) to extract target step decisions,
    and generate small (n=100) and large (n=100,000) datasets for correctness and runtime tests.
    """
    raise NotImplementedError("TODO [Member 1]: Implement generate_synthetic_tsp_data().")


def normalize_features(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    method: str = "standard"
) -> Tuple[np.ndarray, ...]:
    """
    Normalize or scale feature matrices using statistics computed strictly on the training set.

    Parameters
    ----------
    X_train : np.ndarray
        Training feature matrix of shape (N_train, feature_dim).
    X_val : Optional[np.ndarray], default=None
        Validation feature matrix of shape (N_val, feature_dim).
    X_test : Optional[np.ndarray], default=None
        Test feature matrix of shape (N_test, feature_dim).
    method : str, default="standard"
        Scaling method: "standard" (z-score: mean 0, variance 1) or "minmax" ([0, 1]).

    Returns
    -------
    Tuple[np.ndarray, ...]
        Tuple of normalized feature arrays (X_train_norm, X_val_norm, X_test_norm).

    Notes
    -----
    TODO [Member 1]: Compute mean/std (or min/max) solely on X_train to prevent data leakage,
    then apply the transformation across val and test sets.
    """
    raise NotImplementedError("TODO [Member 1]: Implement normalize_features().")


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Partition feature matrix and labels into train, validation, and test splits with a fixed seed.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (N, feature_dim).
    y : np.ndarray
        Target labels of shape (N,) or (N, num_classes).
    train_ratio : float, default=0.70
        Fraction of data for model training.
    val_ratio : float, default=0.15
        Fraction of data for hyperparameter validation.
    test_ratio : float, default=0.15
        Fraction of data for unbiased final evaluation.
    seed : int, default=42
        Deterministic random seed.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        X_train, y_train, X_val, y_val, X_test, y_test.

    Notes
    -----
    TODO [Member 1]: Implement deterministic shuffling and slicing based on seed.
    """
    raise NotImplementedError("TODO [Member 1]: Implement split_data().")


def get_data(
    dataset_path: Optional[str] = None,
    num_samples: int = 2000,
    num_cities: int = 10,
    seed: int = 42
) -> Dict[str, np.ndarray]:
    """
    Unified entry point for the training and experiment pipelines.

    Returns a standardized dictionary containing consistent, scaled train/val/test splits.

    Parameters
    ----------
    dataset_path : Optional[str], default=None
        Path to real dataset if available; if None, synthetic generator is used.
    num_samples : int, default=2000
        Number of samples to generate if synthetic.
    num_cities : int, default=10
        Number of candidate destination cities / classes.
    seed : int, default=42
        Deterministic seed for reproducibility.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary with keys:
        'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test',
        'feature_dim', 'num_classes'.

    Notes
    -----
    TODO [Member 1]: Complete this unified interface to provide data to Member 3 & Member 5.
    Must return identical arrays whenever called with the same seed.
    """
    raise NotImplementedError("TODO [Member 1]: Implement get_data().")
