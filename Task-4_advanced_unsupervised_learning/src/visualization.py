"""
Reusable visualization utilities for clustering and
dimensionality-reduction experiments.

Supported plots:

- Correlation heatmap
- Pair plot
- Cluster scatter plot
- PCA/t-SNE/UMAP projections
- K-Means elbow plot
- Silhouette plot
- Hierarchical dendrogram
- Evaluation metric comparison
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.cluster.hierarchy import (
    dendrogram,
    linkage
)

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_samples,
    silhouette_score
)

try:
    from .clustering import (
        fit_selected_configuration
    )
    from .data_loader import (
        find_project_root,
        load_processed_features
    )
    from .dimensionality_reduction import (
        fit_pca
    )
except ImportError:
    from clustering import (
        fit_selected_configuration
    )
    from data_loader import (
        find_project_root,
        load_processed_features
    )
    from dimensionality_reduction import (
        fit_pca
    )


sns.set_theme(
    style="whitegrid",
    context="notebook"
)


def prepare_output_path(
    filename,
    project_root=None
):
    """
    Create and return a figure output path.

    Parameters
    ----------
    filename : str
        Figure filename.

    project_root : str or pathlib.Path, optional
        Project root directory.

    Returns
    -------
    pathlib.Path
        Complete figure path.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    figure_directory = (
        root / "outputs" / "figures"
    )

    figure_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return figure_directory / filename


def save_and_finish_figure(
    figure,
    output_path=None,
    show=True,
    dpi=300
):
    """
    Save, optionally display, and close a figure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to process.

    output_path : str or pathlib.Path, optional
        Figure output path.

    show : bool, default=True
        Whether the plot should be displayed.

    dpi : int, default=300
        Saved image resolution.
    """

    figure.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        figure.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    else:
        plt.close(figure)


def plot_correlation_heatmap(
    dataframe,
    features=None,
    title="Feature Correlation Heatmap",
    figsize=(12, 9),
    output_path=None,
    show=True
):
    """
    Plot a correlation heatmap for numerical features.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Source dataframe.

    features : list of str, optional
        Specific numerical features to display.
    """

    if features is None:
        numerical_data = (
            dataframe
            .select_dtypes(include=np.number)
        )

    else:
        numerical_data = dataframe[features]

    if numerical_data.empty:
        raise ValueError(
            "No numerical features are available."
        )

    correlation_matrix = (
        numerical_data.corr()
    )

    figure, axis = plt.subplots(
        figsize=figsize
    )

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        square=False,
        linewidths=0.3,
        ax=axis
    )

    axis.set_title(
        title,
        fontsize=15,
        pad=15
    )

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return figure


def plot_pairplot(
    dataframe,
    features,
    hue=None,
    sample_size=1000,
    random_state=42,
    output_path=None,
    show=True
):
    """
    Create a bounded pair plot.

    Large datasets are sampled because pair plots become
    expensive and visually overcrowded.
    """

    selected_columns = list(features)

    if hue is not None:
        selected_columns.append(hue)

    plotting_data = dataframe[
        selected_columns
    ].dropna()

    if len(plotting_data) > sample_size:
        plotting_data = plotting_data.sample(
            n=sample_size,
            random_state=random_state
        )

    pair_grid = sns.pairplot(
        plotting_data,
        vars=features,
        hue=hue,
        corner=True,
        diag_kind="hist",
        plot_kws={
            "alpha": 0.65,
            "s": 25
        }
    )

    pair_grid.figure.suptitle(
        "Selected Feature Relationships",
        fontsize=15,
        y=1.02
    )

    if output_path is not None:
        pair_grid.figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    else:
        plt.close(pair_grid.figure)

    return pair_grid


def plot_cluster_scatter(
    reduced_data,
    cluster_labels,
    x_column=None,
    y_column=None,
    title="Cluster Projection",
    noise_label=-1,
    output_path=None,
    show=True
):
    """
    Plot cluster assignments in a two-dimensional space.

    Noise points are displayed in grey when label -1 exists.
    """

    if isinstance(
        reduced_data,
        pd.DataFrame
    ):
        plotting_data = reduced_data.copy()

        if x_column is None:
            x_column = plotting_data.columns[0]

        if y_column is None:
            y_column = plotting_data.columns[1]

    else:
        reduced_array = np.asarray(
            reduced_data
        )

        if (
            reduced_array.ndim != 2
            or reduced_array.shape[1] < 2
        ):
            raise ValueError(
                "Reduced data must contain at least "
                "two components."
            )

        plotting_data = pd.DataFrame({
            "Component 1": reduced_array[:, 0],
            "Component 2": reduced_array[:, 1]
        })

        x_column = "Component 1"
        y_column = "Component 2"

    label_array = np.asarray(
        cluster_labels
    )

    if len(plotting_data) != len(label_array):
        raise ValueError(
            "Reduced data and cluster labels "
            "must have equal lengths."
        )

    plotting_data["Cluster"] = (
        label_array.astype(str)
    )

    figure, axis = plt.subplots(
        figsize=(10, 7)
    )

    unique_labels = sorted(
        np.unique(label_array)
    )

    standard_labels = [
        label
        for label in unique_labels
        if label != noise_label
    ]

    palette = sns.color_palette(
        "tab10",
        n_colors=max(
            len(standard_labels),
            1
        )
    )

    color_mapping = {
        str(label): palette[index]
        for index, label in enumerate(
            standard_labels
        )
    }

    if noise_label in unique_labels:
        color_mapping[str(noise_label)] = (
            0.45,
            0.45,
            0.45
        )

    sns.scatterplot(
        data=plotting_data,
        x=x_column,
        y=y_column,
        hue="Cluster",
        palette=color_mapping,
        alpha=0.72,
        s=38,
        edgecolor=None,
        ax=axis
    )

    axis.set_title(
        title,
        fontsize=15,
        pad=15
    )

    axis.legend(
        title="Cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return figure


def plot_elbow_method(
    features,
    cluster_range=range(2, 13),
    title="K-Means Elbow Method",
    random_state=42,
    output_path=None,
    show=True
):
    """
    Plot K-Means inertia over different cluster counts.

    Returns
    -------
    pandas.DataFrame
        Cluster counts and inertia values.
    """

    feature_array = np.asarray(
        features,
        dtype=float
    )

    results = []

    for number_of_clusters in cluster_range:
        model = KMeans(
            n_clusters=number_of_clusters,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=random_state
        )

        model.fit(feature_array)

        results.append({
            "Number of Clusters":
                number_of_clusters,
            "Inertia":
                model.inertia_
        })

    elbow_results = pd.DataFrame(
        results
    )

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    axis.plot(
        elbow_results[
            "Number of Clusters"
        ],
        elbow_results["Inertia"],
        marker="o",
        linewidth=2,
        color="#2878B5"
    )

    axis.set_title(
        title,
        fontsize=15,
        pad=15
    )

    axis.set_xlabel("Number of clusters")
    axis.set_ylabel("Inertia")
    axis.grid(alpha=0.3)

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return elbow_results


def plot_silhouette_distribution(
    features,
    cluster_labels,
    title="Cluster Silhouette Plot",
    ignore_noise=True,
    output_path=None,
    show=True
):
    """
    Plot silhouette coefficients for every cluster.

    DBSCAN noise can be excluded from the visualization.
    """

    feature_array = np.asarray(
        features,
        dtype=float
    )

    label_array = np.asarray(
        cluster_labels
    )

    if ignore_noise and -1 in label_array:
        mask = label_array != -1

        feature_array = feature_array[mask]
        label_array = label_array[mask]

    unique_labels = sorted(
        np.unique(label_array)
    )

    if len(unique_labels) < 2:
        raise ValueError(
            "At least two clusters are required "
            "for a silhouette plot."
        )

    sample_silhouettes = silhouette_samples(
        feature_array,
        label_array
    )

    average_silhouette = silhouette_score(
        feature_array,
        label_array
    )

    figure, axis = plt.subplots(
        figsize=(10, 7)
    )

    lower_position = 10

    colors = sns.color_palette(
        "tab10",
        n_colors=len(unique_labels)
    )

    for color, cluster in zip(
        colors,
        unique_labels
    ):
        cluster_values = (
            sample_silhouettes[
                label_array == cluster
            ]
        )

        cluster_values.sort()

        upper_position = (
            lower_position
            + len(cluster_values)
        )

        axis.fill_betweenx(
            np.arange(
                lower_position,
                upper_position
            ),
            0,
            cluster_values,
            facecolor=color,
            edgecolor=color,
            alpha=0.75
        )

        axis.text(
            -0.05,
            lower_position
            + 0.5 * len(cluster_values),
            str(cluster)
        )

        lower_position = (
            upper_position + 10
        )

    axis.axvline(
        average_silhouette,
        color="red",
        linestyle="--",
        label=(
            "Average silhouette: "
            f"{average_silhouette:.3f}"
        )
    )

    axis.set_title(
        title,
        fontsize=15,
        pad=15
    )

    axis.set_xlabel("Silhouette coefficient")
    axis.set_ylabel("Cluster")
    axis.set_yticks([])
    axis.legend()

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return average_silhouette


def plot_hierarchical_dendrogram(
    features,
    method="ward",
    metric="euclidean",
    max_samples=500,
    random_state=42,
    truncate_level=5,
    title="Hierarchical Clustering Dendrogram",
    output_path=None,
    show=True
):
    """
    Plot a hierarchical dendrogram using a bounded sample.

    Sampling prevents the dendrogram from becoming unreadable
    and computationally expensive.
    """

    feature_array = np.asarray(
        features,
        dtype=float
    )

    if (
        method == "ward"
        and metric != "euclidean"
    ):
        raise ValueError(
            "Ward linkage requires Euclidean distance."
        )

    if len(feature_array) > max_samples:
        random_generator = (
            np.random.default_rng(
                random_state
            )
        )

        selected_indices = (
            random_generator.choice(
                len(feature_array),
                size=max_samples,
                replace=False
            )
        )

        dendrogram_data = feature_array[
            selected_indices
        ]

    else:
        dendrogram_data = feature_array

    linkage_matrix = linkage(
        dendrogram_data,
        method=method,
        metric=metric
    )

    figure, axis = plt.subplots(
        figsize=(14, 7)
    )

    dendrogram(
        linkage_matrix,
        truncate_mode="level",
        p=truncate_level,
        no_labels=True,
        color_threshold=None,
        ax=axis
    )

    axis.set_title(
        title,
        fontsize=15,
        pad=15
    )

    axis.set_xlabel("Merged observations")
    axis.set_ylabel("Linkage distance")

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return linkage_matrix


def plot_metric_comparison(
    comparison_table,
    metric,
    method_column="Method",
    lower_is_better=False,
    title=None,
    output_path=None,
    show=True
):
    """
    Plot one evaluation metric across algorithms.
    """

    required_columns = {
        method_column,
        metric
    }

    if not required_columns.issubset(
        comparison_table.columns
    ):
        raise ValueError(
            f"Comparison table requires columns: "
            f"{required_columns}"
        )

    plotting_data = (
        comparison_table[
            [method_column, metric]
        ]
        .dropna()
        .sort_values(
            metric,
            ascending=lower_is_better
        )
    )

    figure, axis = plt.subplots(
        figsize=(11, 7)
    )

    sns.barplot(
        data=plotting_data,
        x=metric,
        y=method_column,
        color="#4E79A7",
        ax=axis
    )

    axis.set_title(
        title or f"{metric} by Method",
        fontsize=15,
        pad=15
    )

    axis.set_xlabel(metric)
    axis.set_ylabel("Method")

    save_and_finish_figure(
        figure,
        output_path,
        show
    )

    return figure


if __name__ == "__main__":
    project_root = find_project_root()

    shoppers_features = load_processed_features(
        "online_shoppers",
        project_root
    )

    shoppers_kmeans = fit_selected_configuration(
        shoppers_features,
        dataset_name="online_shoppers",
        algorithm_name="kmeans"
    )

    shoppers_pca = fit_pca(
        shoppers_features,
        n_components=2
    )

    test_figure_path = prepare_output_path(
        "visualization_module_test.png",
        project_root
    )

    plot_cluster_scatter(
        reduced_data=
            shoppers_pca.transformed_data,
        cluster_labels=
            shoppers_kmeans.labels,
        x_column="PC_1",
        y_column="PC_2",
        title=(
            "Online Shoppers K-Means "
            "PCA Projection"
        ),
        output_path=test_figure_path,
        show=False
    )

    assert test_figure_path.exists(), (
        "Test visualization was not saved."
    )

    print(
        "Test visualization saved to:"
    )

    print(test_figure_path)

    print(
        "\nAll visualization validations passed."
    )
