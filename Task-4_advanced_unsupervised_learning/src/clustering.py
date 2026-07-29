"""
Reusable clustering algorithms for the Advanced Unsupervised Learning project.

Implemented algorithms:

- K-Means
- Hierarchical Agglomerative Clustering
- DBSCAN
- Gaussian Mixture Model
- Mean Shift
- Spectral Clustering
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
    MeanShift,
    SpectralClustering
)
from sklearn.mixture import GaussianMixture

try:
    from .data_loader import (
        find_project_root,
        load_processed_features,
        validate_numeric_matrix
    )
except ImportError:
    from data_loader import (
        find_project_root,
        load_processed_features,
        validate_numeric_matrix
    )


SHOPPERS_SELECTED_CONFIGURATIONS = {
    "kmeans": {
        "n_clusters": 2,
        "init": "random",
        "max_iter": 100,
        "n_init": 10
    },
    "hierarchical": {
        "n_clusters": 2,
        "linkage": "average",
        "metric": "manhattan"
    },
    "dbscan": {
        "eps": 2.2772407560680823,
        "min_samples": 15
    },
    "gmm": {
        "n_components": 2,
        "covariance_type": "tied"
    },
    "meanshift": {
        "bandwidth": 4.6656,
        "bin_seeding": False
    },
    "spectral": {
        "n_clusters": 2,
        "affinity": "nearest_neighbors",
        "assign_labels": "kmeans",
        "n_neighbors": 10,
        "n_init": 10
    }
}


DIGITS_SELECTED_CONFIGURATIONS = {
    "kmeans": {
        "n_clusters": 9,
        "init": "random",
        "max_iter": 100,
        "n_init": 10
    },
    "hierarchical": {
        "n_clusters": 9,
        "linkage": "ward",
        "metric": "euclidean"
    },
    "dbscan": {
        "eps": 1.6251313963951766,
        "min_samples": 10
    },
    "gmm": {
        "n_components": 8,
        "covariance_type": "full"
    },
    "meanshift": {
        "bandwidth": 2.0162,
        "bin_seeding": False
    },
    "spectral": {
        "n_clusters": 9,
        "affinity": "rbf",
        "assign_labels": "kmeans",
        "gamma": 0.10626047935809994,
        "n_init": 20
    }
}


@dataclass
class ClusteringResult:
    """
    Standard output returned by clustering functions.

    Attributes
    ----------
    labels : numpy.ndarray
        Cluster assignment for every observation.

    model : object
        Fitted scikit-learn clustering model.

    metadata : dict
        Algorithm name, parameters and diagnostic information.

    probabilities : numpy.ndarray, optional
        Cluster-membership probabilities for probabilistic models.
    """

    labels: np.ndarray
    model: Any
    metadata: Dict[str, Any]
    probabilities: Optional[np.ndarray] = None


def prepare_clustering_matrix(features):
    """
    Validate and convert features into a numerical array.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input feature matrix.

    Returns
    -------
    numpy.ndarray
        Validated numerical matrix.
    """

    if isinstance(features, pd.DataFrame):
        validate_numeric_matrix(
            features,
            matrix_name="clustering feature matrix"
        )

        feature_array = features.to_numpy(
            dtype=float
        )

    else:
        feature_array = np.asarray(
            features,
            dtype=float
        )

        if feature_array.ndim != 2:
            raise ValueError(
                "Clustering features must be a "
                "two-dimensional matrix."
            )

        if feature_array.shape[0] == 0:
            raise ValueError(
                "Clustering feature matrix is empty."
            )

        if not np.isfinite(feature_array).all():
            raise ValueError(
                "Clustering feature matrix contains "
                "missing or infinite values."
            )

    if feature_array.shape[0] < 2:
        raise ValueError(
            "At least two observations are required."
        )

    return feature_array


def summarize_cluster_sizes(labels):
    """
    Create a cluster-size summary.

    Parameters
    ----------
    labels : array-like
        Cluster labels. DBSCAN noise should use -1.

    Returns
    -------
    pandas.DataFrame
        Cluster counts and percentages.
    """

    label_series = pd.Series(
        np.asarray(labels),
        name="Cluster"
    )

    summary = (
        label_series
        .value_counts()
        .sort_index()
        .rename("Samples")
        .reset_index()
    )

    summary["Percentage"] = (
        summary["Samples"]
        / len(label_series)
        * 100
    )

    summary["Group_Type"] = np.where(
        summary["Cluster"] == -1,
        "Noise",
        "Cluster"
    )

    return summary


def count_clusters(labels):
    """
    Count clusters while excluding DBSCAN noise.

    Parameters
    ----------
    labels : array-like
        Cluster assignments.

    Returns
    -------
    int
        Number of non-noise clusters.
    """

    unique_labels = set(
        np.asarray(labels).tolist()
    )

    unique_labels.discard(-1)

    return len(unique_labels)


def fit_kmeans(
    features,
    n_clusters,
    init="k-means++",
    max_iter=300,
    n_init=10,
    random_state=42
):
    """
    Fit K-Means clustering.

    Returns
    -------
    ClusteringResult
        Fitted model, labels and metadata.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    if not 2 <= n_clusters < len(feature_array):
        raise ValueError(
            "n_clusters must be at least 2 and smaller "
            "than the number of observations."
        )

    model = KMeans(
        n_clusters=n_clusters,
        init=init,
        max_iter=max_iter,
        n_init=n_init,
        random_state=random_state
    )

    labels = model.fit_predict(
        feature_array
    )

    metadata = {
        "algorithm": "K-Means",
        "n_clusters": n_clusters,
        "init": init,
        "max_iter": max_iter,
        "n_init": n_init,
        "actual_iterations": model.n_iter_,
        "inertia": model.inertia_,
        "random_state": random_state
    }

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata
    )


def fit_hierarchical(
    features,
    n_clusters,
    linkage="ward",
    metric="euclidean"
):
    """
    Fit Hierarchical Agglomerative Clustering.

    Ward linkage is only compatible with Euclidean distance.

    Returns
    -------
    ClusteringResult
        Fitted model, labels and metadata.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    if linkage == "ward" and metric != "euclidean":
        raise ValueError(
            "Ward linkage requires Euclidean distance."
        )

    model_parameters = {
        "n_clusters": n_clusters,
        "linkage": linkage
    }

    try:
        model = AgglomerativeClustering(
            metric=metric,
            **model_parameters
        )

    except TypeError:
        # Compatibility with older scikit-learn versions.
        model = AgglomerativeClustering(
            affinity=metric,
            **model_parameters
        )

    labels = model.fit_predict(
        feature_array
    )

    metadata = {
        "algorithm": "Hierarchical",
        "n_clusters": n_clusters,
        "linkage": linkage,
        "metric": metric
    }

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata
    )


def fit_dbscan(
    features,
    eps,
    min_samples,
    metric="euclidean",
    n_jobs=-1
):
    """
    Fit DBSCAN density-based clustering.

    Label -1 represents observations classified as noise.

    Returns
    -------
    ClusteringResult
        Fitted model, labels and metadata.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    if eps <= 0:
        raise ValueError(
            "eps must be greater than zero."
        )

    if min_samples < 2:
        raise ValueError(
            "min_samples must be at least 2."
        )

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric=metric,
        n_jobs=n_jobs
    )

    labels = model.fit_predict(
        feature_array
    )

    number_of_clusters = count_clusters(
        labels
    )

    noise_percentage = (
        np.mean(labels == -1) * 100
    )

    metadata = {
        "algorithm": "DBSCAN",
        "eps": eps,
        "min_samples": min_samples,
        "metric": metric,
        "number_of_clusters": number_of_clusters,
        "noise_percentage": noise_percentage,
        "coverage_percentage":
            100 - noise_percentage
    }

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata
    )


def fit_gmm(
    features,
    n_components,
    covariance_type="full",
    max_iter=200,
    n_init=3,
    random_state=42
):
    """
    Fit a Gaussian Mixture Model.

    Returns both hard cluster assignments and soft membership
    probabilities.

    Returns
    -------
    ClusteringResult
        Labels, fitted model, metadata and probabilities.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=max_iter,
        n_init=n_init,
        random_state=random_state
    )

    labels = model.fit_predict(
        feature_array
    )

    probabilities = model.predict_proba(
        feature_array
    )

    metadata = {
        "algorithm": "Gaussian Mixture Model",
        "n_components": n_components,
        "covariance_type": covariance_type,
        "max_iter": max_iter,
        "n_init": n_init,
        "converged": model.converged_,
        "iterations": model.n_iter_,
        "bic": model.bic(feature_array),
        "aic": model.aic(feature_array),
        "average_maximum_probability":
            probabilities.max(axis=1).mean(),
        "random_state": random_state
    }

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata,
        probabilities=probabilities
    )


def fit_mean_shift(
    features,
    bandwidth,
    bin_seeding=False,
    cluster_all=True,
    n_jobs=-1
):
    """
    Fit Mean Shift clustering.

    bin_seeding defaults to False because sparse seed bins caused
    failures during the Digits experiments.

    Returns
    -------
    ClusteringResult
        Fitted model, labels and metadata.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    if bandwidth <= 0:
        raise ValueError(
            "bandwidth must be greater than zero."
        )

    model = MeanShift(
        bandwidth=bandwidth,
        bin_seeding=bin_seeding,
        cluster_all=cluster_all,
        n_jobs=n_jobs
    )

    labels = model.fit_predict(
        feature_array
    )

    metadata = {
        "algorithm": "Mean Shift",
        "bandwidth": bandwidth,
        "bin_seeding": bin_seeding,
        "cluster_all": cluster_all,
        "number_of_clusters": count_clusters(labels)
    }

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata
    )


def fit_spectral(
    features,
    n_clusters,
    affinity="nearest_neighbors",
    assign_labels="kmeans",
    n_neighbors=10,
    gamma=1.0,
    n_init=10,
    random_state=42,
    n_jobs=-1
):
    """
    Fit Spectral Clustering.

    Parameters such as n_neighbors and gamma are used according
    to the selected affinity.

    Returns
    -------
    ClusteringResult
        Fitted model, labels and metadata.
    """

    feature_array = prepare_clustering_matrix(
        features
    )

    model_parameters = {
        "n_clusters": n_clusters,
        "affinity": affinity,
        "assign_labels": assign_labels,
        "n_init": n_init,
        "eigen_solver": "arpack",
        "random_state": random_state,
        "n_jobs": n_jobs
    }

    if affinity == "nearest_neighbors":
        model_parameters["n_neighbors"] = (
            n_neighbors
        )

    if affinity in {"rbf", "poly", "sigmoid"}:
        model_parameters["gamma"] = gamma

    model = SpectralClustering(
        **model_parameters
    )

    labels = model.fit_predict(
        feature_array
    )

    metadata = {
        "algorithm": "Spectral Clustering",
        "n_clusters": n_clusters,
        "affinity": affinity,
        "assign_labels": assign_labels,
        "n_init": n_init,
        "random_state": random_state
    }

    if affinity == "nearest_neighbors":
        metadata["n_neighbors"] = n_neighbors

    if affinity in {"rbf", "poly", "sigmoid"}:
        metadata["gamma"] = gamma

    return ClusteringResult(
        labels=labels,
        model=model,
        metadata=metadata
    )


def fit_selected_configuration(
    features,
    dataset_name,
    algorithm_name
):
    """
    Fit a previously selected experiment configuration.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input features.

    dataset_name : str
        'online_shoppers' or 'digits'.

    algorithm_name : str
        kmeans, hierarchical, dbscan, gmm, meanshift or spectral.

    Returns
    -------
    ClusteringResult
        Selected fitted clustering result.
    """

    dataset_key = (
        dataset_name
        .strip()
        .lower()
        .replace(" ", "_")
    )

    algorithm_key = (
        algorithm_name
        .strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )

    algorithm_aliases = {
        "kmeans": "kmeans",
        "hierarchical": "hierarchical",
        "agglomerative": "hierarchical",
        "dbscan": "dbscan",
        "gmm": "gmm",
        "gaussianmixture": "gmm",
        "meanshift": "meanshift",
        "spectral": "spectral",
        "spectralclustering": "spectral"
    }

    if algorithm_key not in algorithm_aliases:
        raise ValueError(
            f"Unknown algorithm: {algorithm_name}"
        )

    resolved_algorithm = algorithm_aliases[
        algorithm_key
    ]

    configuration_sets = {
        "online_shoppers":
            SHOPPERS_SELECTED_CONFIGURATIONS,
        "digits":
            DIGITS_SELECTED_CONFIGURATIONS
    }

    if dataset_key not in configuration_sets:
        raise ValueError(
            "dataset_name must be 'online_shoppers' "
            "or 'digits'."
        )

    selected_parameters = configuration_sets[
        dataset_key
    ][resolved_algorithm].copy()

    fitting_functions = {
        "kmeans": fit_kmeans,
        "hierarchical": fit_hierarchical,
        "dbscan": fit_dbscan,
        "gmm": fit_gmm,
        "meanshift": fit_mean_shift,
        "spectral": fit_spectral
    }

    return fitting_functions[
        resolved_algorithm
    ](
        features,
        **selected_parameters
    )


if __name__ == "__main__":
    project_root = find_project_root()

    shoppers_features = load_processed_features(
        "online_shoppers",
        project_root
    )

    digits_features = load_processed_features(
        "digits",
        project_root
    )

    shoppers_kmeans = fit_selected_configuration(
        shoppers_features,
        dataset_name="online_shoppers",
        algorithm_name="kmeans"
    )

    digits_kmeans = fit_selected_configuration(
        digits_features,
        dataset_name="digits",
        algorithm_name="kmeans"
    )

    print(
        "Online Shoppers K-Means clusters:",
        count_clusters(
            shoppers_kmeans.labels
        )
    )

    print(
        "Online Shoppers K-Means inertia:",
        f"{shoppers_kmeans.metadata['inertia']:.4f}"
    )

    print(
        "Online Shoppers cluster sizes:"
    )

    print(
        summarize_cluster_sizes(
            shoppers_kmeans.labels
        ).to_string(index=False)
    )

    print(
        "\nDigits K-Means clusters:",
        count_clusters(
            digits_kmeans.labels
        )
    )

    print(
        "Digits K-Means inertia:",
        f"{digits_kmeans.metadata['inertia']:.4f}"
    )

    print(
        "\nAll clustering validations passed."
    )
