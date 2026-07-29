"""
Dimensionality-reduction utilities for the project.

Implemented techniques:

- Principal Component Analysis (PCA)
- Kernel PCA
- Independent Component Analysis (ICA)
- t-SNE
- UMAP
"""

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from scipy.stats import kurtosis

from sklearn.decomposition import (
    FastICA,
    KernelPCA,
    PCA
)
from sklearn.manifold import (
    TSNE,
    trustworthiness
)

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


SHOPPERS_REDUCTION_CONFIGURATIONS = {
    "pca": {
        "n_components": 2
    },
    "kernel_pca": {
        "n_components": 2,
        "kernel": "poly",
        "degree": 3
    },
    "ica": {
        "n_components": 2,
        "fun": "cube"
    },
    "tsne": {
        "n_components": 2,
        "perplexity": 50,
        "learning_rate": "auto"
    },
    "umap": {
        "n_components": 2,
        "n_neighbors": 50,
        "min_dist": 0.0
    }
}


DIGITS_REDUCTION_CONFIGURATIONS = {
    "pca": {
        "n_components": 2
    },
    "kernel_pca": {
        "n_components": 2,
        "kernel": "rbf",
        # Twice the default 1 / 48 feature scale.
        "gamma": 2.0 / 48.0
    },
    "ica": {
        "n_components": 2,
        "fun": "logcosh"
    },
    "tsne": {
        "n_components": 2,
        "perplexity": 30,
        "learning_rate": 100
    },
    "umap": {
        "n_components": 2,
        "n_neighbors": 15,
        "min_dist": 0.0
    }
}


@dataclass
class ReductionResult:
    """
    Standard output from dimensionality-reduction functions.

    Attributes
    ----------
    transformed_data : pandas.DataFrame
        Reduced numerical representation.

    model : object
        Fitted reduction model.

    metadata : dict
        Method parameters and diagnostic information.
    """

    transformed_data: pd.DataFrame
    model: Any
    metadata: Dict[str, Any]


def prepare_reduction_matrix(features):
    """
    Validate and convert a feature matrix.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input features.

    Returns
    -------
    numpy.ndarray
        Validated two-dimensional numerical matrix.
    """

    if isinstance(features, pd.DataFrame):
        validate_numeric_matrix(
            features,
            matrix_name="dimensionality-reduction matrix"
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
                "Features must be a two-dimensional matrix."
            )

        if not np.isfinite(feature_array).all():
            raise ValueError(
                "Features contain missing or infinite values."
            )

    if len(feature_array) < 3:
        raise ValueError(
            "At least three observations are required."
        )

    return feature_array


def create_component_dataframe(
    transformed_values,
    prefix
):
    """
    Convert reduced values into a labelled dataframe.

    Parameters
    ----------
    transformed_values : numpy.ndarray
        Reduced representation.

    prefix : str
        Component-name prefix.

    Returns
    -------
    pandas.DataFrame
        Labelled component dataframe.
    """

    transformed_values = np.asarray(
        transformed_values
    )

    component_names = [
        f"{prefix}_{component_number}"
        for component_number in range(
            1,
            transformed_values.shape[1] + 1
        )
    ]

    return pd.DataFrame(
        transformed_values,
        columns=component_names
    )


def calculate_required_pca_components(
    features,
    variance_thresholds=(0.80, 0.90, 0.95)
):
    """
    Calculate components required for variance thresholds.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input feature matrix.

    variance_thresholds : tuple of float
        Cumulative explained-variance thresholds.

    Returns
    -------
    pandas.DataFrame
        Required components for each threshold.
    """

    feature_array = prepare_reduction_matrix(
        features
    )

    full_pca = PCA(
        random_state=42
    )

    full_pca.fit(feature_array)

    cumulative_variance = np.cumsum(
        full_pca.explained_variance_ratio_
    )

    results = []

    for threshold in variance_thresholds:
        if not 0 < threshold <= 1:
            raise ValueError(
                "Variance thresholds must be between 0 and 1."
            )

        required_components = (
            np.searchsorted(
                cumulative_variance,
                threshold
            )
            + 1
        )

        results.append({
            "Variance_Threshold": threshold,
            "Required_Components":
                required_components
        })

    return pd.DataFrame(results)


def fit_pca(
    features,
    n_components=2,
    random_state=42
):
    """
    Fit Principal Component Analysis.

    Returns
    -------
    ReductionResult
        Reduced representation and PCA diagnostics.
    """

    feature_array = prepare_reduction_matrix(
        features
    )

    model = PCA(
        n_components=n_components,
        random_state=random_state
    )

    transformed_values = model.fit_transform(
        feature_array
    )

    transformed_data = create_component_dataframe(
        transformed_values,
        prefix="PC"
    )

    metadata = {
        "method": "PCA",
        "n_components": n_components,
        "explained_variance_ratio":
            model.explained_variance_ratio_.tolist(),
        "total_explained_variance":
            model.explained_variance_ratio_.sum(),
        "random_state": random_state
    }

    return ReductionResult(
        transformed_data=transformed_data,
        model=model,
        metadata=metadata
    )


def fit_kernel_pca(
    features,
    n_components=2,
    kernel="rbf",
    gamma=None,
    degree=3,
    coef0=1.0,
    random_state=42
):
    """
    Fit Kernel PCA for nonlinear dimensionality reduction.

    Returns
    -------
    ReductionResult
        Reduced representation and fitted Kernel PCA model.
    """

    feature_array = prepare_reduction_matrix(
        features
    )

    model = KernelPCA(
        n_components=n_components,
        kernel=kernel,
        gamma=gamma,
        degree=degree,
        coef0=coef0,
        eigen_solver="arpack",
        fit_inverse_transform=False,
        random_state=random_state,
        n_jobs=-1
    )

    transformed_values = model.fit_transform(
        feature_array
    )

    transformed_data = create_component_dataframe(
        transformed_values,
        prefix="KPC"
    )

    metadata = {
        "method": "Kernel PCA",
        "n_components": n_components,
        "kernel": kernel,
        "gamma": gamma,
        "degree": degree,
        "coef0": coef0,
        "random_state": random_state
    }

    return ReductionResult(
        transformed_data=transformed_data,
        model=model,
        metadata=metadata
    )


def fit_ica(
    features,
    n_components=2,
    fun="logcosh",
    max_iter=1000,
    tolerance=0.0001,
    random_state=42
):
    """
    Fit Independent Component Analysis.

    Returns
    -------
    ReductionResult
        Independent components and kurtosis diagnostics.
    """

    feature_array = prepare_reduction_matrix(
        features
    )

    model = FastICA(
        n_components=n_components,
        algorithm="parallel",
        whiten="unit-variance",
        fun=fun,
        max_iter=max_iter,
        tol=tolerance,
        random_state=random_state
    )

    transformed_values = model.fit_transform(
        feature_array
    )

    transformed_data = create_component_dataframe(
        transformed_values,
        prefix="IC"
    )

    component_kurtosis = kurtosis(
        transformed_values,
        axis=0,
        fisher=True,
        bias=False
    )

    metadata = {
        "method": "ICA",
        "n_components": n_components,
        "fun": fun,
        "max_iter": max_iter,
        "tolerance": tolerance,
        "iterations": model.n_iter_,
        "component_kurtosis":
            component_kurtosis.tolist(),
        "average_absolute_kurtosis":
            np.abs(component_kurtosis).mean(),
        "random_state": random_state
    }

    return ReductionResult(
        transformed_data=transformed_data,
        model=model,
        metadata=metadata
    )


def fit_tsne(
    features,
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    max_iter=1000,
    initialization="pca",
    random_state=42
):
    """
    Fit t-SNE.

    t-SNE is mainly intended for visualization and does not
    provide a stable transform method for unseen observations.

    Returns
    -------
    ReductionResult
        t-SNE embedding and quality diagnostics.
    """

    feature_array = prepare_reduction_matrix(
        features
    )

    if perplexity >= len(feature_array):
        raise ValueError(
            "t-SNE perplexity must be smaller than "
            "the number of observations."
        )

    tsne_parameters = {
        "n_components": n_components,
        "perplexity": perplexity,
        "learning_rate": learning_rate,
        "init": initialization,
        "random_state": random_state
    }

    try:
        model = TSNE(
            max_iter=max_iter,
            **tsne_parameters
        )

    except TypeError:
        # Compatibility with older scikit-learn versions.
        model = TSNE(
            n_iter=max_iter,
            **tsne_parameters
        )

    transformed_values = model.fit_transform(
        feature_array
    )

    transformed_data = create_component_dataframe(
        transformed_values,
        prefix="TSNE"
    )

    embedding_trustworthiness = trustworthiness(
        feature_array,
        transformed_values,
        n_neighbors=min(
            10,
            len(feature_array) - 1
        )
    )

    metadata = {
        "method": "t-SNE",
        "n_components": n_components,
        "perplexity": perplexity,
        "learning_rate": learning_rate,
        "max_iter": max_iter,
        "initialization": initialization,
        "trustworthiness":
            embedding_trustworthiness,
        "kl_divergence": model.kl_divergence_,
        "random_state": random_state,
        "supports_unseen_transform": False
    }

    return ReductionResult(
        transformed_data=transformed_data,
        model=model,
        metadata=metadata
    )


def fit_umap(
    features,
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    random_state=42
):
    """
    Fit UMAP dimensionality reduction.

    UMAP preserves local neighbourhoods and can transform
    unseen observations after fitting.

    Returns
    -------
    ReductionResult
        UMAP embedding and quality diagnostics.
    """

    try:
        import umap
    except ImportError as error:
        raise ImportError(
            "UMAP is not installed. Run: "
            "pip install umap-learn"
        ) from error

    feature_array = prepare_reduction_matrix(
        features
    )

    model = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
        n_jobs=1
    )

    transformed_values = model.fit_transform(
        feature_array
    )

    transformed_data = create_component_dataframe(
        transformed_values,
        prefix="UMAP"
    )

    embedding_trustworthiness = trustworthiness(
        feature_array,
        transformed_values,
        n_neighbors=min(
            10,
            len(feature_array) - 1
        )
    )

    metadata = {
        "method": "UMAP",
        "n_components": n_components,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "metric": metric,
        "trustworthiness":
            embedding_trustworthiness,
        "random_state": random_state,
        "supports_unseen_transform": True
    }

    return ReductionResult(
        transformed_data=transformed_data,
        model=model,
        metadata=metadata
    )


def fit_selected_reducer(
    features,
    dataset_name,
    method_name
):
    """
    Fit the selected reduction configuration for a dataset.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Input feature matrix.

    dataset_name : str
        'online_shoppers' or 'digits'.

    method_name : str
        pca, kernel_pca, ica, tsne or umap.

    Returns
    -------
    ReductionResult
        Fitted dimensionality-reduction result.
    """

    dataset_key = (
        dataset_name
        .strip()
        .lower()
        .replace(" ", "_")
    )

    normalized_method = (
        method_name
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    method_aliases = {
        "pca": "pca",
        "kernel_pca": "kernel_pca",
        "kernelpca": "kernel_pca",
        "kpca": "kernel_pca",
        "ica": "ica",
        "tsne": "tsne",
        "t_sne": "tsne",
        "umap": "umap"
    }

    if normalized_method not in method_aliases:
        raise ValueError(
            f"Unknown reduction method: {method_name}"
        )

    resolved_method = method_aliases[
        normalized_method
    ]

    configuration_sets = {
        "online_shoppers":
            SHOPPERS_REDUCTION_CONFIGURATIONS,
        "digits":
            DIGITS_REDUCTION_CONFIGURATIONS
    }

    if dataset_key not in configuration_sets:
        raise ValueError(
            "dataset_name must be 'online_shoppers' "
            "or 'digits'."
        )

    parameters = configuration_sets[
        dataset_key
    ][resolved_method].copy()

    reduction_functions = {
        "pca": fit_pca,
        "kernel_pca": fit_kernel_pca,
        "ica": fit_ica,
        "tsne": fit_tsne,
        "umap": fit_umap
    }

    return reduction_functions[
        resolved_method
    ](
        features,
        **parameters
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

    shoppers_pca = fit_selected_reducer(
        shoppers_features,
        dataset_name="online_shoppers",
        method_name="pca"
    )

    digits_pca = fit_selected_reducer(
        digits_features,
        dataset_name="digits",
        method_name="pca"
    )

    shoppers_variance_table = (
        calculate_required_pca_components(
            shoppers_features
        )
    )

    digits_variance_table = (
        calculate_required_pca_components(
            digits_features
        )
    )

    assert shoppers_pca.transformed_data.shape == (
        12205,
        2
    )

    assert digits_pca.transformed_data.shape == (
        1797,
        2
    )

    print(
        "Online Shoppers PCA shape:",
        shoppers_pca.transformed_data.shape
    )

    print(
        "Online Shoppers explained variance:",
        f"{shoppers_pca.metadata['total_explained_variance']:.4f}"
    )

    print(
        "Online Shoppers PCA requirements:"
    )

    print(
        shoppers_variance_table.to_string(
            index=False
        )
    )

    print(
        "\nDigits PCA shape:",
        digits_pca.transformed_data.shape
    )

    print(
        "Digits explained variance:",
        f"{digits_pca.metadata['total_explained_variance']:.4f}"
    )

    print(
        "Digits PCA requirements:"
    )

    print(
        digits_variance_table.to_string(
            index=False
        )
    )

    print(
        "\nAll dimensionality-reduction "
        "validations passed."
    )
