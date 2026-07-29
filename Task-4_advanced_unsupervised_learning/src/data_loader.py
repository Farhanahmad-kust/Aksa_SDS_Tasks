"""
Dataset loading utilities for the Advanced Unsupervised Learning project.

This module provides reusable functions for:

- Finding the project root
- Loading processed feature matrices
- Loading DBSCAN pseudo-labels
- Loading true Digits labels
- Loading the original Online Shoppers dataset
- Validating numerical feature matrices
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd


def find_project_root(start_path=None):
    """
    Find the project root directory.

    The project root is identified by the presence of both
    the 'data' and 'notebooks' directories.

    Parameters
    ----------
    start_path : str or pathlib.Path, optional
        Directory from which the search should begin.

    Returns
    -------
    pathlib.Path
        Absolute path to the project root.

    Raises
    ------
    FileNotFoundError
        If the project root cannot be identified.
    """

    current_path = Path(
        start_path or Path.cwd()
    ).resolve()

    possible_roots = [
        current_path,
        *current_path.parents
    ]

    for possible_root in possible_roots:
        if (
            (possible_root / "data").exists()
            and
            (possible_root / "notebooks").exists()
        ):
            return possible_root

    raise FileNotFoundError(
        "Project root could not be identified. "
        "The root must contain 'data' and "
        "'notebooks' directories."
    )


def remove_csv_index_columns(dataframe):
    """
    Remove index columns accidentally saved by pandas.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Input dataframe.

    Returns
    -------
    pandas.DataFrame
        Dataframe without columns beginning with 'Unnamed'.
    """

    index_columns = [
        column
        for column in dataframe.columns
        if column.lower().startswith("unnamed")
    ]

    return dataframe.drop(
        columns=index_columns,
        errors="ignore"
    )


def load_csv_data(file_path):
    """
    Load a CSV file and remove accidental index columns.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataframe.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"CSV file was not found: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    return remove_csv_index_columns(dataframe)


def load_processed_features(
    dataset_name,
    project_root=None
):
    """
    Load a processed feature matrix.

    Parameters
    ----------
    dataset_name : str
        Either 'online_shoppers' or 'digits'.

    project_root : str or pathlib.Path, optional
        Project root directory.

    Returns
    -------
    pandas.DataFrame
        Processed numerical feature matrix.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    processed_files = {
        "online_shoppers":
            "online_shoppers_processed.csv",
        "digits":
            "digits_processed.csv"
    }

    normalized_name = (
        dataset_name
        .strip()
        .lower()
        .replace(" ", "_")
    )

    if normalized_name not in processed_files:
        raise ValueError(
            "dataset_name must be either "
            "'online_shoppers' or 'digits'."
        )

    processed_path = (
        root
        / "data"
        / "processed"
        / processed_files[normalized_name]
    )

    features = load_csv_data(processed_path)

    validate_numeric_matrix(
        features,
        matrix_name=f"{normalized_name} features"
    )

    return features


def identify_label_column(label_dataframe):
    """
    Identify a likely label column in a dataframe.

    The function first checks common label names. If no
    standard name is found, it searches for a numeric
    low-cardinality column.

    Parameters
    ----------
    label_dataframe : pandas.DataFrame
        Dataframe containing labels.

    Returns
    -------
    str
        Identified label-column name.
    """

    normalized_columns = {
        re.sub(
            r"[^a-z0-9]",
            "",
            column.lower()
        ): column
        for column in label_dataframe.columns
    }

    preferred_names = [
        "dbscancluster",
        "clusterlabel",
        "clusterlabels",
        "cluster",
        "truelabel",
        "target",
        "labels",
        "label",
        "digit"
    ]

    for preferred_name in preferred_names:
        if preferred_name in normalized_columns:
            return normalized_columns[preferred_name]

    for column in label_dataframe.columns:
        numeric_values = pd.to_numeric(
            label_dataframe[column],
            errors="coerce"
        )

        unique_count = numeric_values.nunique(
            dropna=True
        )

        if (
            numeric_values.notna().all()
            and 2 <= unique_count <= 50
        ):
            return column

    raise ValueError(
        "A suitable label column could not be identified."
    )


def load_label_series(label_path):
    """
    Load a label CSV as a one-dimensional integer series.

    Parameters
    ----------
    label_path : str or pathlib.Path
        Path to the label CSV.

    Returns
    -------
    pandas.Series
        Integer label series.
    """

    label_dataframe = load_csv_data(
        label_path
    )

    label_column = identify_label_column(
        label_dataframe
    )

    labels = pd.to_numeric(
        label_dataframe[label_column],
        errors="raise"
    ).astype(int)

    return labels.reset_index(drop=True)


def find_matching_file(
    project_root,
    filename_patterns,
    search_directories
):
    """
    Search project directories for a matching filename.

    Parameters
    ----------
    project_root : pathlib.Path
        Project root directory.

    filename_patterns : list of str
        Glob patterns used for searching.

    search_directories : list of str
        Directories relative to the project root.

    Returns
    -------
    pathlib.Path
        First matching file.
    """

    root = Path(project_root)

    for relative_directory in search_directories:
        search_directory = (
            root / relative_directory
        )

        if not search_directory.exists():
            continue

        for filename_pattern in filename_patterns:
            matches = sorted(
                search_directory.glob(
                    filename_pattern
                )
            )

            if matches:
                return matches[0]

    raise FileNotFoundError(
        "No file matched the requested patterns: "
        f"{filename_patterns}"
    )


def load_shoppers_dbscan_labels(
    project_root=None
):
    """
    Load Online Shoppers DBSCAN cluster assignments.

    Returns
    -------
    pandas.Series
        DBSCAN labels containing -1 for noise and
        non-negative integers for clusters.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    label_path = find_matching_file(
        project_root=root,
        filename_patterns=[
            "shoppers_dbscan_cluster_labels.csv",
            "online_shoppers_dbscan_labels.csv",
            "*shopper*dbscan*label*.csv",
            "*dbscan*label*.csv"
        ],
        search_directories=[
            "outputs/tables",
            "data/processed"
        ]
    )

    labels = load_label_series(
        label_path
    )

    if -1 not in set(labels.unique()):
        raise ValueError(
            "The loaded labels do not contain the "
            "DBSCAN noise label -1."
        )

    return labels


def load_digits_true_labels(
    project_root=None
):
    """
    Load the true Digits target labels.

    Returns
    -------
    pandas.Series
        Digit labels ranging from 0 to 9.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    label_path = find_matching_file(
        project_root=root,
        filename_patterns=[
            "digits_true_labels.csv",
            "digits_labels.csv",
            "*digits*true*label*.csv",
            "*digits*label*.csv"
        ],
        search_directories=[
            "data/processed",
            "outputs/tables"
        ]
    )

    labels = load_label_series(
        label_path
    )

    unexpected_labels = (
        set(labels.unique())
        - set(range(10))
    )

    if unexpected_labels:
        raise ValueError(
            "Unexpected Digits labels found: "
            f"{unexpected_labels}"
        )

    return labels


def load_online_shoppers_raw(
    project_root=None,
    remove_duplicates=True
):
    """
    Load the original Online Shoppers dataset.

    Parameters
    ----------
    project_root : str or pathlib.Path, optional
        Project root directory.

    remove_duplicates : bool, default=True
        Whether duplicate sessions should be removed.

    Returns
    -------
    pandas.DataFrame
        Original Online Shoppers dataset.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    raw_path = find_matching_file(
        project_root=root,
        filename_patterns=[
            "online_shoppers_intention.csv",
            "online_shoppers.csv",
            "*online*shopper*.csv",
            "*shopper*.csv"
        ],
        search_directories=[
            "data/raw"
        ]
    )

    shoppers_data = load_csv_data(
        raw_path
    )

    if remove_duplicates:
        shoppers_data = (
            shoppers_data
            .drop_duplicates()
            .reset_index(drop=True)
        )

    return shoppers_data


def validate_numeric_matrix(
    features,
    matrix_name="feature matrix"
):
    """
    Validate that a feature matrix is usable by ML models.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature matrix to validate.

    matrix_name : str, optional
        Reader-friendly matrix name.

    Raises
    ------
    ValueError
        If the matrix is empty, non-numerical, contains
        missing values or contains infinite values.
    """

    if features.empty:
        raise ValueError(
            f"{matrix_name} is empty."
        )

    non_numeric_columns = (
        features
        .select_dtypes(exclude=np.number)
        .columns
        .tolist()
    )

    if non_numeric_columns:
        raise ValueError(
            f"{matrix_name} contains non-numeric columns: "
            f"{non_numeric_columns}"
        )

    if features.isna().any().any():
        raise ValueError(
            f"{matrix_name} contains missing values."
        )

    if not np.isfinite(
        features.to_numpy()
    ).all():
        raise ValueError(
            f"{matrix_name} contains infinite values."
        )


def validate_feature_label_alignment(
    features,
    labels
):
    """
    Verify that features and labels contain equal rows.

    Parameters
    ----------
    features : pandas.DataFrame
        Feature matrix.

    labels : pandas.Series
        Label series.
    """

    if len(features) != len(labels):
        raise ValueError(
            "Feature-label row mismatch: "
            f"{len(features)} feature rows and "
            f"{len(labels)} labels."
        )


if __name__ == "__main__":
    root = find_project_root()

    shoppers_features = load_processed_features(
        "online_shoppers",
        root
    )

    digits_features = load_processed_features(
        "digits",
        root
    )

    shoppers_labels = (
        load_shoppers_dbscan_labels(root)
    )

    digits_labels = (
        load_digits_true_labels(root)
    )

    validate_feature_label_alignment(
        shoppers_features,
        shoppers_labels
    )

    validate_feature_label_alignment(
        digits_features,
        digits_labels
    )

    print(
        "Online Shoppers features:",
        shoppers_features.shape
    )

    print(
        "Online Shoppers DBSCAN labels:",
        shoppers_labels.shape
    )

    print(
        "Digits features:",
        digits_features.shape
    )

    print(
        "Digits labels:",
        digits_labels.shape
    )

    print(
        "All dataset-loading validations passed."
    )
