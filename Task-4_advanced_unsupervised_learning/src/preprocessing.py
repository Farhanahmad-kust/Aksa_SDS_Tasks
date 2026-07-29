"""
Preprocessing utilities for the Advanced Unsupervised Learning project.

Final preprocessing approaches:

Online Shoppers
---------------
1. Remove duplicate sessions.
2. Remove Revenue from clustering features.
3. Log-transform positively skewed numerical features.
4. Apply RobustScaler to numerical features.
5. One-hot encode categorical features.

Digits
------
1. Remove features with variance <= 1.0.
2. Apply MinMaxScaler.
3. Preserve true labels only for external evaluation.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_digits
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler
)

try:
    from .data_loader import (
        find_project_root,
        load_online_shoppers_raw,
        validate_numeric_matrix
    )
except ImportError:
    from data_loader import (
        find_project_root,
        load_online_shoppers_raw,
        validate_numeric_matrix
    )


SHOPPERS_NUMERICAL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]

SHOPPERS_CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]


def create_one_hot_encoder():
    """
    Create a dense OneHotEncoder compatible with different
    scikit-learn versions.

    Returns
    -------
    sklearn.preprocessing.OneHotEncoder
        Configured encoder.
    """

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
            dtype=float
        )


def convert_boolean_label(label_series):
    """
    Convert boolean-like labels into integers.

    Parameters
    ----------
    label_series : pandas.Series
        Label values such as True/False, Yes/No or 1/0.

    Returns
    -------
    pandas.Series
        Integer labels.
    """

    if pd.api.types.is_bool_dtype(label_series):
        return label_series.astype(int)

    normalized_labels = (
        label_series
        .astype(str)
        .str.strip()
        .str.lower()
    )

    label_mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0
    }

    converted_labels = normalized_labels.map(
        label_mapping
    )

    if converted_labels.isna().any():
        invalid_values = (
            label_series[
                converted_labels.isna()
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Some label values could not be converted: "
            f"{invalid_values}"
        )

    return converted_labels.astype(int)


def find_log_transform_features(
    numerical_data,
    skewness_threshold=1.0
):
    """
    Identify non-negative numerical features with high skewness.

    Parameters
    ----------
    numerical_data : pandas.DataFrame
        Numerical feature matrix.

    skewness_threshold : float, default=1.0
        Minimum absolute skewness required for transformation.

    Returns
    -------
    list of str
        Features selected for log1p transformation.
    """

    selected_features = []

    for feature in numerical_data.columns:
        feature_values = numerical_data[feature]

        if (
            feature_values.min() >= 0
            and
            abs(feature_values.skew()) > skewness_threshold
        ):
            selected_features.append(feature)

    return selected_features


def apply_log_transformation(
    numerical_data,
    log_features
):
    """
    Apply log1p transformation to selected features.

    log1p computes log(1 + x), allowing zero values to
    be transformed safely.

    Parameters
    ----------
    numerical_data : pandas.DataFrame
        Numerical input features.

    log_features : list of str
        Features to transform.

    Returns
    -------
    pandas.DataFrame
        Transformed numerical data.
    """

    transformed_data = numerical_data.copy()

    for feature in log_features:
        if feature not in transformed_data.columns:
            raise ValueError(
                f"Log feature was not found: {feature}"
            )

        if transformed_data[feature].min() < 0:
            raise ValueError(
                f"{feature} contains negative values and "
                "cannot be processed with log1p."
            )

        transformed_data[feature] = np.log1p(
            transformed_data[feature]
        )

    return transformed_data


def validate_shoppers_columns(shoppers_data):
    """
    Validate required Online Shoppers columns.

    Parameters
    ----------
    shoppers_data : pandas.DataFrame
        Original Online Shoppers data.
    """

    required_columns = (
        SHOPPERS_NUMERICAL_FEATURES
        + SHOPPERS_CATEGORICAL_FEATURES
        + ["Revenue"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in shoppers_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required Online Shoppers columns are missing: "
            f"{missing_columns}"
        )


def fit_online_shoppers_preprocessor(
    shoppers_data,
    skewness_threshold=1.0
):
    """
    Fit and apply the final Online Shoppers preprocessing.

    Parameters
    ----------
    shoppers_data : pandas.DataFrame
        Original Online Shoppers dataset.

    skewness_threshold : float, default=1.0
        Threshold for selecting log-transformed features.

    Returns
    -------
    processed_features : pandas.DataFrame
        Final numerical feature matrix.

    revenue_labels : pandas.Series
        Revenue labels excluded from clustering.

    preprocessing_objects : dict
        Fitted scaler, encoder and preprocessing metadata.
    """

    validate_shoppers_columns(shoppers_data)

    cleaned_data = (
        shoppers_data
        .drop_duplicates()
        .reset_index(drop=True)
        .copy()
    )

    revenue_labels = convert_boolean_label(
        cleaned_data["Revenue"]
    ).reset_index(drop=True)

    numerical_data = (
        cleaned_data[
            SHOPPERS_NUMERICAL_FEATURES
        ]
        .astype(float)
        .copy()
    )

    categorical_data = (
        cleaned_data[
            SHOPPERS_CATEGORICAL_FEATURES
        ]
        .copy()
    )

    if numerical_data.isna().any().any():
        numerical_data = numerical_data.fillna(
            numerical_data.median()
        )

    if categorical_data.isna().any().any():
        categorical_data = categorical_data.fillna(
            "Missing"
        )

    log_features = find_log_transform_features(
        numerical_data,
        skewness_threshold=skewness_threshold
    )

    log_transformed_data = apply_log_transformation(
        numerical_data,
        log_features
    )

    robust_scaler = RobustScaler()

    scaled_numerical_values = (
        robust_scaler.fit_transform(
            log_transformed_data
        )
    )

    scaled_numerical_data = pd.DataFrame(
        scaled_numerical_values,
        columns=SHOPPERS_NUMERICAL_FEATURES,
        index=cleaned_data.index
    )

    one_hot_encoder = create_one_hot_encoder()

    encoded_categorical_values = (
        one_hot_encoder.fit_transform(
            categorical_data
        )
    )

    encoded_feature_names = (
        one_hot_encoder.get_feature_names_out(
            SHOPPERS_CATEGORICAL_FEATURES
        )
    )

    encoded_categorical_data = pd.DataFrame(
        encoded_categorical_values,
        columns=encoded_feature_names,
        index=cleaned_data.index
    )

    processed_features = pd.concat(
        [
            scaled_numerical_data,
            encoded_categorical_data
        ],
        axis=1
    )

    processed_features = (
        processed_features
        .astype(float)
        .reset_index(drop=True)
    )

    validate_numeric_matrix(
        processed_features,
        matrix_name="processed Online Shoppers matrix"
    )

    preprocessing_objects = {
        "numerical_features":
            SHOPPERS_NUMERICAL_FEATURES.copy(),

        "categorical_features":
            SHOPPERS_CATEGORICAL_FEATURES.copy(),

        "log_features":
            log_features,

        "skewness_threshold":
            skewness_threshold,

        "robust_scaler":
            robust_scaler,

        "one_hot_encoder":
            one_hot_encoder,

        "output_feature_names":
            processed_features.columns.tolist(),

        "removed_duplicate_rows":
            len(shoppers_data) - len(cleaned_data)
    }

    return (
        processed_features,
        revenue_labels,
        preprocessing_objects
    )


def transform_online_shoppers(
    shoppers_data,
    preprocessing_objects
):
    """
    Transform new Online Shoppers sessions using fitted objects.

    Revenue is not required because this function is intended
    for unseen clustering or classifier input.

    Parameters
    ----------
    shoppers_data : pandas.DataFrame
        New shopper sessions.

    preprocessing_objects : dict
        Objects returned by fit_online_shoppers_preprocessor.

    Returns
    -------
    pandas.DataFrame
        Processed feature matrix.
    """

    numerical_features = (
        preprocessing_objects[
            "numerical_features"
        ]
    )

    categorical_features = (
        preprocessing_objects[
            "categorical_features"
        ]
    )

    required_columns = (
        numerical_features
        + categorical_features
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in shoppers_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "New data is missing required columns: "
            f"{missing_columns}"
        )

    numerical_data = (
        shoppers_data[numerical_features]
        .astype(float)
        .copy()
    )

    categorical_data = (
        shoppers_data[categorical_features]
        .copy()
    )

    numerical_data = apply_log_transformation(
        numerical_data,
        preprocessing_objects["log_features"]
    )

    scaled_values = preprocessing_objects[
        "robust_scaler"
    ].transform(numerical_data)

    scaled_data = pd.DataFrame(
        scaled_values,
        columns=numerical_features,
        index=shoppers_data.index
    )

    encoded_values = preprocessing_objects[
        "one_hot_encoder"
    ].transform(categorical_data)

    encoded_names = preprocessing_objects[
        "one_hot_encoder"
    ].get_feature_names_out(
        categorical_features
    )

    encoded_data = pd.DataFrame(
        encoded_values,
        columns=encoded_names,
        index=shoppers_data.index
    )

    processed_features = pd.concat(
        [
            scaled_data,
            encoded_data
        ],
        axis=1
    )

    expected_columns = preprocessing_objects[
        "output_feature_names"
    ]

    processed_features = (
        processed_features
        .reindex(
            columns=expected_columns,
            fill_value=0
        )
        .astype(float)
        .reset_index(drop=True)
    )

    validate_numeric_matrix(
        processed_features,
        matrix_name="transformed Online Shoppers matrix"
    )

    return processed_features


def fit_digits_preprocessor(
    digits_features,
    variance_threshold=1.0
):
    """
    Fit and apply the final Digits preprocessing.

    Parameters
    ----------
    digits_features : pandas.DataFrame or numpy.ndarray
        Original 64-pixel feature matrix.

    variance_threshold : float, default=1.0
        Features with variance less than or equal to this
        threshold are removed.

    Returns
    -------
    processed_features : pandas.DataFrame
        Final Min-Max-scaled Digits features.

    preprocessing_objects : dict
        Fitted feature selector, scaler and metadata.
    """

    if isinstance(
        digits_features,
        pd.DataFrame
    ):
        feature_dataframe = (
            digits_features
            .copy()
            .reset_index(drop=True)
        )

    else:
        digit_array = np.asarray(
            digits_features
        )

        feature_names = [
            f"pixel_{row}_{column}"
            for row in range(8)
            for column in range(8)
        ]

        feature_dataframe = pd.DataFrame(
            digit_array,
            columns=feature_names
        )

    validate_numeric_matrix(
        feature_dataframe,
        matrix_name="original Digits matrix"
    )

    variance_selector = VarianceThreshold(
        threshold=variance_threshold
    )

    selected_values = (
        variance_selector.fit_transform(
            feature_dataframe
        )
    )

    selected_feature_names = (
        feature_dataframe.columns[
            variance_selector.get_support()
        ]
        .tolist()
    )

    removed_feature_names = (
        feature_dataframe.columns[
            ~variance_selector.get_support()
        ]
        .tolist()
    )

    selected_data = pd.DataFrame(
        selected_values,
        columns=selected_feature_names
    )

    minmax_scaler = MinMaxScaler()

    scaled_values = minmax_scaler.fit_transform(
        selected_data
    )

    processed_features = pd.DataFrame(
        scaled_values,
        columns=selected_feature_names
    )

    validate_numeric_matrix(
        processed_features,
        matrix_name="processed Digits matrix"
    )

    preprocessing_objects = {
        "variance_threshold":
            variance_threshold,

        "variance_selector":
            variance_selector,

        "minmax_scaler":
            minmax_scaler,

        "original_feature_names":
            feature_dataframe.columns.tolist(),

        "selected_feature_names":
            selected_feature_names,

        "removed_feature_names":
            removed_feature_names
    }

    return (
        processed_features,
        preprocessing_objects
    )


def transform_digits(
    digits_features,
    preprocessing_objects
):
    """
    Transform new Digits observations using fitted objects.

    Parameters
    ----------
    digits_features : pandas.DataFrame or numpy.ndarray
        New 64-feature digit observations.

    preprocessing_objects : dict
        Objects returned by fit_digits_preprocessor.

    Returns
    -------
    pandas.DataFrame
        Selected and Min-Max-scaled feature matrix.
    """

    original_feature_names = (
        preprocessing_objects[
            "original_feature_names"
        ]
    )

    if isinstance(
        digits_features,
        pd.DataFrame
    ):
        feature_dataframe = (
            digits_features
            .reindex(
                columns=original_feature_names
            )
            .copy()
        )

    else:
        feature_dataframe = pd.DataFrame(
            np.asarray(digits_features),
            columns=original_feature_names
        )

    selected_values = preprocessing_objects[
        "variance_selector"
    ].transform(feature_dataframe)

    scaled_values = preprocessing_objects[
        "minmax_scaler"
    ].transform(selected_values)

    processed_features = pd.DataFrame(
        scaled_values,
        columns=preprocessing_objects[
            "selected_feature_names"
        ]
    )

    validate_numeric_matrix(
        processed_features,
        matrix_name="transformed Digits matrix"
    )

    return processed_features


def save_preprocessing_results(
    processed_features,
    labels,
    preprocessing_objects,
    dataset_name,
    project_root=None
):
    """
    Save processed data, labels and fitted preprocessing objects.

    Parameters
    ----------
    processed_features : pandas.DataFrame
        Final feature matrix.

    labels : pandas.Series
        External evaluation labels.

    preprocessing_objects : dict
        Fitted preprocessing objects.

    dataset_name : str
        Output dataset name.

    project_root : str or pathlib.Path, optional
        Project root directory.
    """

    root = (
        Path(project_root)
        if project_root is not None
        else find_project_root()
    )

    processed_directory = (
        root / "data" / "processed"
    )

    model_directory = (
        root / "outputs" / "models"
    )

    processed_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    processed_features.to_csv(
        processed_directory
        / f"{dataset_name}_processed.csv",
        index=False
    )

    pd.DataFrame({
        "Label": labels
    }).to_csv(
        processed_directory
        / f"{dataset_name}_labels.csv",
        index=False
    )

    joblib.dump(
        preprocessing_objects,
        model_directory
        / f"{dataset_name}_preprocessor.joblib"
    )


if __name__ == "__main__":
    project_root = find_project_root()

    shoppers_raw = load_online_shoppers_raw(
        project_root=project_root,
        remove_duplicates=False
    )

    (
        shoppers_processed,
        shopper_revenue,
        shopper_preprocessor
    ) = fit_online_shoppers_preprocessor(
        shoppers_raw
    )

    digits_dataset = load_digits(
        as_frame=True
    )

    (
        digits_processed,
        digits_preprocessor
    ) = fit_digits_preprocessor(
        digits_dataset.data,
        variance_threshold=1.0
    )

    digits_labels = (
        digits_dataset.target
        .astype(int)
        .reset_index(drop=True)
    )

    assert shoppers_processed.shape == (
        12205,
        75
    ), (
        "Unexpected Online Shoppers shape: "
        f"{shoppers_processed.shape}"
    )

    assert digits_processed.shape == (
        1797,
        48
    ), (
        "Unexpected Digits shape: "
        f"{digits_processed.shape}"
    )

    print(
        "Online Shoppers processed shape:",
        shoppers_processed.shape
    )

    print(
        "Online Shoppers Revenue shape:",
        shopper_revenue.shape
    )

    print(
        "Shopper duplicate rows removed:",
        shopper_preprocessor[
            "removed_duplicate_rows"
        ]
    )

    print(
        "Shopper log-transformed features:",
        shopper_preprocessor[
            "log_features"
        ]
    )

    print(
        "\nDigits processed shape:",
        digits_processed.shape
    )

    print(
        "Digits labels shape:",
        digits_labels.shape
    )

    print(
        "Digits removed features:",
        len(
            digits_preprocessor[
                "removed_feature_names"
            ]
        )
    )

    print(
        "\nAll preprocessing validations passed."
    )
