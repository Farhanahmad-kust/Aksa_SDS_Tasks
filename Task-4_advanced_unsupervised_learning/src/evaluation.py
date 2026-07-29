"""
Clustering evaluation utilities.

Supported internal metrics:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Inertia
- Cluster coverage
- Noise percentage

Supported external metrics:

- Adjusted Rand Index
- Normalized Mutual Information
- Cluster Purity
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score
)
from sklearn.metrics.cluster import (
    contingency_matrix
)

try:
    from .clustering import (
        count_clusters,
        fit_selected_configuration
    )
    from .data_loader import (
        find_project_root,
        load_digits_true_labels,
        load_processed_features,
        validate_feature_label_alignment
    )
except ImportError:
    from clustering import (
        count_clusters,
        fit_selected_configuration
    )
    from data_loader import (
        find_project_root,
        load_digits_true_labels,
        load_processed_features,
        validate_feature_label_alignment
    )


def prepare_evaluation_inputs(
    features,
    cluster_labels
):
    """
    Validate clustering features and labels.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Feature matrix.

    cluster_labels : array-like
        Cluster assignments.

    Returns
    -------
    tuple
        Numerical feature array and cluster-label array.
    """

    feature_array = np.asarray(
        features,
        dtype=float
    )

    label_array = np.asarray(
        cluster_labels
    )

    if feature_array.ndim != 2:
        raise ValueError(
            "Features must be a two-dimensional matrix."
        )

    if label_array.ndim != 1:
        label_array = label_array.ravel()

    if len(feature_array) != len(label_array):
        raise ValueError(
            "Feature-label row mismatch: "
            f"{len(feature_array)} feature rows and "
            f"{len(label_array)} cluster labels."
        )

    if not np.isfinite(feature_array).all():
        raise ValueError(
            "Feature matrix contains missing or "
            "infinite values."
        )

    if pd.isna(label_array).any():
        raise ValueError(
            "Cluster labels contain missing values."
        )

    return feature_array, label_array


def calculate_cluster_purity(
    true_labels,
    cluster_labels
):
    """
    Calculate cluster purity.

    Purity measures the proportion of observations belonging
    to the dominant true class within each cluster.

    Parameters
    ----------
    true_labels : array-like
        Ground-truth labels.

    cluster_labels : array-like
        Predicted cluster assignments.

    Returns
    -------
    float
        Purity score between 0 and 1.
    """

    true_array = np.asarray(
        true_labels
    ).ravel()

    cluster_array = np.asarray(
        cluster_labels
    ).ravel()

    if len(true_array) != len(cluster_array):
        raise ValueError(
            "True and cluster labels must have "
            "the same length."
        )

    contingency = contingency_matrix(
        true_array,
        cluster_array
    )

    dominant_class_total = (
        np.max(
            contingency,
            axis=0
        )
        .sum()
    )

    return (
        dominant_class_total
        / contingency.sum()
    )


def calculate_cluster_balance(
    cluster_labels,
    exclude_noise=True
):
    """
    Calculate the smallest cluster percentage.

    Parameters
    ----------
    cluster_labels : array-like
        Cluster assignments.

    exclude_noise : bool, default=True
        Whether label -1 should be excluded.

    Returns
    -------
    float
        Smallest cluster percentage.
    """

    labels = pd.Series(
        np.asarray(cluster_labels)
    )

    if exclude_noise:
        labels = labels[
            labels != -1
        ]

    if labels.empty:
        return np.nan

    cluster_percentages = (
        labels
        .value_counts(normalize=True)
        * 100
    )

    return cluster_percentages.min()


def calculate_coverage(cluster_labels):
    """
    Calculate clustered coverage and noise percentage.

    Returns
    -------
    tuple
        Coverage percentage and noise percentage.
    """

    label_array = np.asarray(
        cluster_labels
    )

    noise_percentage = (
        np.mean(label_array == -1)
        * 100
    )

    coverage_percentage = (
        100 - noise_percentage
    )

    return (
        coverage_percentage,
        noise_percentage
    )


def evaluate_clustering(
    features,
    cluster_labels,
    true_labels=None,
    inertia=None,
    ignore_noise_for_internal_metrics=True,
    silhouette_sample_size=None,
    random_state=42
):
    """
    Evaluate one clustering solution.

    For DBSCAN, noise points can be excluded from internal
    geometric metrics while remaining included in external
    metrics such as ARI and NMI.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Evaluation feature matrix.

    cluster_labels : array-like
        Cluster assignments.

    true_labels : array-like, optional
        Ground-truth labels for external evaluation.

    inertia : float, optional
        K-Means inertia.

    ignore_noise_for_internal_metrics : bool, default=True
        Exclude DBSCAN noise from Silhouette, Davies-Bouldin
        and Calinski-Harabasz calculations.

    silhouette_sample_size : int, optional
        Maximum observations used for Silhouette Score.

    random_state : int, default=42
        Random state for silhouette sampling.

    Returns
    -------
    dict
        Complete metric dictionary.
    """

    (
        feature_array,
        label_array
    ) = prepare_evaluation_inputs(
        features,
        cluster_labels
    )

    coverage_percentage, noise_percentage = (
        calculate_coverage(label_array)
    )

    if (
        ignore_noise_for_internal_metrics
        and -1 in label_array
    ):
        internal_mask = label_array != -1

        internal_features = feature_array[
            internal_mask
        ]

        internal_labels = label_array[
            internal_mask
        ]

    else:
        internal_features = feature_array
        internal_labels = label_array

    number_of_clusters = count_clusters(
        label_array
    )

    smallest_cluster_percentage = (
        calculate_cluster_balance(
            label_array,
            exclude_noise=True
        )
    )

    internal_unique_labels = np.unique(
        internal_labels
    )

    valid_internal_solution = (
        len(internal_unique_labels) >= 2
        and
        len(internal_unique_labels)
        < len(internal_labels)
    )

    if valid_internal_solution:
        actual_sample_size = (
            silhouette_sample_size
            if (
                silhouette_sample_size is not None
                and silhouette_sample_size
                < len(internal_features)
            )
            else None
        )

        silhouette = silhouette_score(
            internal_features,
            internal_labels,
            sample_size=actual_sample_size,
            random_state=random_state
        )

        davies_bouldin = (
            davies_bouldin_score(
                internal_features,
                internal_labels
            )
        )

        calinski_harabasz = (
            calinski_harabasz_score(
                internal_features,
                internal_labels
            )
        )

    else:
        silhouette = np.nan
        davies_bouldin = np.nan
        calinski_harabasz = np.nan

    results = {
        "Number of Clusters":
            number_of_clusters,

        "Evaluation Samples":
            len(feature_array),

        "Internal Metric Samples":
            len(internal_features),

        "Coverage Percentage":
            coverage_percentage,

        "Noise Percentage":
            noise_percentage,

        "Smallest Cluster Percentage":
            smallest_cluster_percentage,

        "Silhouette Score":
            silhouette,

        "Davies-Bouldin Index":
            davies_bouldin,

        "Calinski-Harabasz Index":
            calinski_harabasz,

        "Inertia":
            inertia
    }

    if true_labels is not None:
        true_array = np.asarray(
            true_labels
        ).ravel()

        if len(true_array) != len(label_array):
            raise ValueError(
                "Ground-truth labels and cluster labels "
                "must have equal lengths."
            )

        results.update({
            "Adjusted Rand Index":
                adjusted_rand_score(
                    true_array,
                    label_array
                ),

            "Normalized Mutual Information":
                normalized_mutual_info_score(
                    true_array,
                    label_array
                ),

            "Cluster Purity":
                calculate_cluster_purity(
                    true_array,
                    label_array
                )
        })

    return results


def evaluate_clustering_result(
    features,
    clustering_result,
    true_labels=None,
    **evaluation_parameters
):
    """
    Evaluate a ClusteringResult object.

    Inertia is extracted automatically when available.

    Parameters
    ----------
    features : pandas.DataFrame or numpy.ndarray
        Evaluation features.

    clustering_result : ClusteringResult
        Result returned by src/clustering.py.

    true_labels : array-like, optional
        Ground-truth labels.

    Returns
    -------
    dict
        Algorithm metadata and evaluation metrics.
    """

    inertia = clustering_result.metadata.get(
        "inertia"
    )

    metrics = evaluate_clustering(
        features=features,
        cluster_labels=clustering_result.labels,
        true_labels=true_labels,
        inertia=inertia,
        **evaluation_parameters
    )

    return {
        "Method":
            clustering_result.metadata.get(
                "algorithm",
                "Unknown"
            ),
        **metrics
    }


def create_comparison_table(
    evaluation_results
):
    """
    Convert evaluation dictionaries into a dataframe.

    Parameters
    ----------
    evaluation_results : list of dict
        Algorithm evaluation dictionaries.

    Returns
    -------
    pandas.DataFrame
        Comparison table.
    """

    if not evaluation_results:
        raise ValueError(
            "At least one evaluation result is required."
        )

    return pd.DataFrame(
        evaluation_results
    )


def rank_comparison_table(
    comparison_table,
    include_external_metrics=False
):
    """
    Rank clustering algorithms using available metrics.

    Lower values are preferred for Davies-Bouldin.
    Higher values are preferred for other evaluation metrics.

    Parameters
    ----------
    comparison_table : pandas.DataFrame
        Algorithm comparison table.

    include_external_metrics : bool, default=False
        Include ARI, NMI and Purity in the ranking.

    Returns
    -------
    pandas.DataFrame
        Ranked comparison table.
    """

    ranked_table = comparison_table.copy()

    metric_directions: Dict[str, bool] = {
        # True means lower values are better.
        "Silhouette Score": False,
        "Davies-Bouldin Index": True,
        "Calinski-Harabasz Index": False,
        "Coverage Percentage": False
    }

    if include_external_metrics:
        metric_directions.update({
            "Adjusted Rand Index": False,
            "Normalized Mutual Information": False,
            "Cluster Purity": False
        })

    rank_columns = []

    for metric, lower_is_better in (
        metric_directions.items()
    ):
        if metric not in ranked_table.columns:
            continue

        if ranked_table[metric].notna().sum() == 0:
            continue

        rank_name = (
            metric
            .replace(" ", "_")
            .replace("-", "_")
            + "_Rank"
        )

        ranked_table[rank_name] = (
            ranked_table[metric]
            .rank(
                method="min",
                ascending=lower_is_better,
                na_option="bottom"
            )
        )

        rank_columns.append(rank_name)

    if not rank_columns:
        raise ValueError(
            "No suitable evaluation metrics were found."
        )

    ranked_table[
        "Average Evaluation Rank"
    ] = (
        ranked_table[rank_columns]
        .mean(axis=1)
    )

    ranked_table = (
        ranked_table
        .sort_values(
            [
                "Average Evaluation Rank",
                "Method"
            ],
            ascending=[True, True]
        )
        .reset_index(drop=True)
    )

    return ranked_table


def create_business_cluster_summary(
    cluster_labels,
    outcome_labels,
    outcome_name="Purchases"
):
    """
    Summarize a binary business outcome by cluster.

    Revenue is used only for post-clustering interpretation,
    not as an input to clustering.

    Parameters
    ----------
    cluster_labels : array-like
        Cluster assignments.

    outcome_labels : array-like
        Binary outcomes such as purchase/no purchase.

    outcome_name : str, default='Purchases'
        Name used in the output table.

    Returns
    -------
    pandas.DataFrame
        Cluster size and outcome-rate summary.
    """

    cluster_array = np.asarray(
        cluster_labels
    ).ravel()

    outcome_array = np.asarray(
        outcome_labels
    ).ravel()

    if len(cluster_array) != len(outcome_array):
        raise ValueError(
            "Cluster and outcome labels must have "
            "equal lengths."
        )

    summary_data = pd.DataFrame({
        "Cluster": cluster_array,
        "Outcome": outcome_array
    })

    summary = (
        summary_data
        .groupby("Cluster")
        .agg(
            Samples=("Outcome", "size"),
            Positive_Outcomes=("Outcome", "sum"),
            Outcome_Rate=("Outcome", "mean")
        )
        .reset_index()
    )

    summary = summary.rename(
        columns={
            "Positive_Outcomes": outcome_name
        }
    )

    summary["Percentage"] = (
        summary["Samples"]
        / len(summary_data)
        * 100
    )

    summary[
        "Outcome_Rate_Percentage"
    ] = (
        summary["Outcome_Rate"]
        * 100
    )

    summary["Group Type"] = np.where(
        summary["Cluster"] == -1,
        "Noise",
        "Cluster"
    )

    return summary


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

    digits_true_labels = (
        load_digits_true_labels(
            project_root
        )
    )

    validate_feature_label_alignment(
        digits_features,
        digits_true_labels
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

    # Exact full-dataset evaluation.
    shoppers_metrics = evaluate_clustering_result(
        shoppers_features,
        shoppers_kmeans
    )

    digits_metrics = evaluate_clustering_result(
        digits_features,
        digits_kmeans,
        true_labels=digits_true_labels
    )

    print(
        "Online Shoppers K-Means "
        "full-dataset evaluation:"
    )

    print(
        pd.Series(
            shoppers_metrics
        ).to_string()
    )

    print(
        "\nDigits K-Means evaluation:"
    )

    print(
        pd.Series(
            digits_metrics
        ).to_string()
    )

    # Full-dataset silhouette is 0.5746.
    # The notebook's 0.5873 result was based on
    # sampled silhouette evaluation.
    assert round(
        shoppers_metrics["Silhouette Score"],
        4
    ) == 0.5746

    assert round(
        shoppers_metrics[
            "Davies-Bouldin Index"
        ],
        4
    ) == 0.6048

    assert round(
        shoppers_metrics[
            "Calinski-Harabasz Index"
        ],
        2
    ) == 6817.35

    assert round(
        digits_metrics[
            "Silhouette Score"
        ],
        4
    ) == 0.1896

    assert round(
        digits_metrics[
            "Adjusted Rand Index"
        ],
        3
    ) >= 0.590

    assert round(
        digits_metrics[
            "Normalized Mutual Information"
        ],
        3
    ) >= 0.715

    print(
        "\nNote: Online Shoppers uses the exact "
        "full-dataset silhouette score. The notebook "
        "reported a sampled estimate."
    )

    print(
        "\nAll evaluation validations passed."
    )
