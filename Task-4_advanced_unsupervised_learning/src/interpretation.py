"""
Model-interpretation utilities for DBSCAN pseudo-labels.

Implemented interpretation techniques:

- Random Forest surrogate classifier
- Random Forest feature importance
- Permutation importance
- SHAP importance
- Partial Dependence Plots
- Raw cluster business profiles

Revenue is never used as a clustering or classifier input.
It is used only for post-clustering business validation.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier
)
from sklearn.inspection import (
    PartialDependenceDisplay,
    permutation_importance
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import (
    train_test_split
)

try:
    from .data_loader import (
        find_project_root,
        load_online_shoppers_raw,
        load_processed_features,
        load_shoppers_dbscan_labels,
        validate_feature_label_alignment
    )
except ImportError:
    from data_loader import (
        find_project_root,
        load_online_shoppers_raw,
        load_processed_features,
        load_shoppers_dbscan_labels,
        validate_feature_label_alignment
    )


ORIGINAL_TO_ENCODED = {
    -1: 0,
    0: 1,
    1: 2
}

ENCODED_TO_ORIGINAL = {
    encoded: original
    for original, encoded
    in ORIGINAL_TO_ENCODED.items()
}

CLUSTER_NAMES = {
    -1: "Noise / unusual sessions",
    0: "Low-engagement cluster",
    1: "Mainstream cluster"
}

ENCODED_CLASS_NAMES = {
    encoded: CLUSTER_NAMES[original]
    for original, encoded
    in ORIGINAL_TO_ENCODED.items()
}


@dataclass
class SurrogateClassifierResult:
    """
    Output from pseudo-label classifier training.
    """

    model: Any
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_predicted: np.ndarray
    original_labels: pd.Series
    encoded_labels: pd.Series


def encode_dbscan_labels(
    dbscan_labels
):
    """
    Encode DBSCAN labels as non-negative classifier classes.

    Original -1, 0 and 1 labels become 0, 1 and 2.

    Parameters
    ----------
    dbscan_labels : array-like
        Original DBSCAN labels.

    Returns
    -------
    pandas.Series
        Encoded classifier labels.
    """

    original_series = pd.Series(
        np.asarray(dbscan_labels).ravel()
    ).astype(int)

    unexpected_labels = (
        set(original_series.unique())
        - set(ORIGINAL_TO_ENCODED)
    )

    if unexpected_labels:
        raise ValueError(
            "Unexpected DBSCAN labels found: "
            f"{unexpected_labels}"
        )

    return (
        original_series
        .map(ORIGINAL_TO_ENCODED)
        .astype(int)
    )


def train_pseudo_label_classifier(
    features,
    dbscan_labels,
    test_size=0.20,
    n_estimators=400,
    random_state=42
):
    """
    Train a Random Forest using DBSCAN labels as pseudo-labels.

    Parameters
    ----------
    features : pandas.DataFrame
        Processed Online Shoppers feature matrix.

    dbscan_labels : array-like
        Original DBSCAN labels.

    test_size : float, default=0.20
        Proportion reserved for testing.

    n_estimators : int, default=400
        Number of Random Forest trees.

    random_state : int, default=42
        Reproducibility seed.

    Returns
    -------
    SurrogateClassifierResult
        Trained model, split data and predictions.
    """

    feature_dataframe = pd.DataFrame(
        features
    ).copy()

    original_labels = pd.Series(
        np.asarray(dbscan_labels).ravel()
    ).astype(int)

    encoded_labels = encode_dbscan_labels(
        original_labels
    )

    validate_feature_label_alignment(
        feature_dataframe,
        encoded_labels
    )

    if "Revenue" in feature_dataframe.columns:
        raise ValueError(
            "Revenue must not be included in the "
            "surrogate classifier."
        )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = train_test_split(
        feature_dataframe,
        encoded_labels,
        test_size=test_size,
        stratify=encoded_labels,
        random_state=random_state
    )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced_subsample",
        bootstrap=True,
        n_jobs=-1,
        random_state=random_state
    )

    classifier.fit(
        X_train,
        y_train
    )

    y_predicted = classifier.predict(
        X_test
    )

    return SurrogateClassifierResult(
        model=classifier,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_predicted=y_predicted,
        original_labels=original_labels,
        encoded_labels=encoded_labels
    )


def evaluate_surrogate_classifier(
    classifier_result
):
    """
    Evaluate pseudo-label prediction performance.

    Returns
    -------
    tuple
        Overall metrics, class report and confusion matrix.
    """

    y_test = classifier_result.y_test
    y_predicted = (
        classifier_result.y_predicted
    )

    overall_metrics = {
        "Accuracy":
            accuracy_score(
                y_test,
                y_predicted
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_test,
                y_predicted
            ),

        "Macro F1 Score":
            f1_score(
                y_test,
                y_predicted,
                average="macro"
            ),

        "Weighted F1 Score":
            f1_score(
                y_test,
                y_predicted,
                average="weighted"
            )
    }

    class_order = sorted(
        classifier_result.model.classes_
    )

    target_names = [
        ENCODED_CLASS_NAMES[
            int(class_label)
        ]
        for class_label in class_order
    ]

    report = pd.DataFrame(
        classification_report(
            y_test,
            y_predicted,
            labels=class_order,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )
    ).T

    confusion = confusion_matrix(
        y_test,
        y_predicted,
        labels=class_order
    )

    return (
        overall_metrics,
        report,
        confusion
    )


def calculate_random_forest_importance(
    classifier,
    feature_names
):
    """
    Calculate impurity-based Random Forest importance.
    """

    importance_table = (
        pd.DataFrame({
            "Feature": list(feature_names),
            "Random_Forest_Importance":
                classifier.feature_importances_
        })
        .sort_values(
            "Random_Forest_Importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    importance_table["Rank"] = (
        np.arange(
            1,
            len(importance_table) + 1
        )
    )

    return importance_table


def calculate_permutation_importance(
    classifier,
    X_test,
    y_test,
    repeats=10,
    scoring="balanced_accuracy",
    random_state=42
):
    """
    Calculate test-set permutation importance.

    Balanced accuracy prevents the mainstream cluster from
    dominating the importance calculation.
    """

    permutation_result = permutation_importance(
        estimator=classifier,
        X=X_test,
        y=y_test,
        n_repeats=repeats,
        scoring=scoring,
        n_jobs=-1,
        random_state=random_state
    )

    importance_table = (
        pd.DataFrame({
            "Feature": X_test.columns,
            "Permutation_Importance_Mean":
                permutation_result.importances_mean,
            "Permutation_Importance_Std":
                permutation_result.importances_std
        })
        .sort_values(
            "Permutation_Importance_Mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    importance_table["Rank"] = (
        np.arange(
            1,
            len(importance_table) + 1
        )
    )

    return importance_table


def create_balanced_explanation_sample(
    features,
    labels,
    samples_per_class=150,
    random_state=42
):
    """
    Create a class-balanced sample for SHAP analysis.
    """

    labels = pd.Series(
        labels,
        index=features.index
    )

    selected_indices = []

    for class_label in sorted(
        labels.unique()
    ):
        available_indices = labels[
            labels == class_label
        ].index

        sample_count = min(
            samples_per_class,
            len(available_indices)
        )

        class_indices = (
            labels.loc[available_indices]
            .sample(
                n=sample_count,
                random_state=(
                    random_state
                    + int(class_label)
                )
            )
            .index
        )

        selected_indices.extend(
            class_indices.tolist()
        )

    return (
        features.loc[selected_indices].copy(),
        labels.loc[selected_indices].copy()
    )


def normalize_shap_output(
    raw_shap_values,
    number_of_samples,
    number_of_features,
    number_of_classes
):
    """
    Normalize different SHAP versions into the shape:

    samples × features × classes
    """

    if isinstance(raw_shap_values, list):
        shap_tensor = np.stack(
            raw_shap_values,
            axis=2
        )

    else:
        shap_array = np.asarray(
            raw_shap_values
        )

        if shap_array.ndim == 2:
            shap_tensor = (
                shap_array[:, :, np.newaxis]
            )

        elif (
            shap_array.ndim == 3
            and
            shap_array.shape[1]
            == number_of_features
        ):
            shap_tensor = shap_array

        elif (
            shap_array.ndim == 3
            and
            shap_array.shape[2]
            == number_of_features
        ):
            shap_tensor = np.transpose(
                shap_array,
                (0, 2, 1)
            )

        else:
            raise ValueError(
                "Unexpected SHAP output shape: "
                f"{shap_array.shape}"
            )

    expected_shape = (
        number_of_samples,
        number_of_features,
        number_of_classes
    )

    if shap_tensor.shape != expected_shape:
        raise ValueError(
            "Normalized SHAP shape mismatch. "
            f"Expected {expected_shape}, "
            f"received {shap_tensor.shape}."
        )

    return shap_tensor


def calculate_shap_importance(
    classifier,
    X_explanation
):
    """
    Calculate global and class-specific SHAP importance.

    Returns
    -------
    tuple
        SHAP tensor, global table and class-specific tables.
    """

    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP is not installed. Run: pip install shap"
        ) from error

    explainer = shap.TreeExplainer(
        classifier
    )

    raw_shap_values = explainer.shap_values(
        X_explanation,
        check_additivity=False
    )

    shap_tensor = normalize_shap_output(
        raw_shap_values=raw_shap_values,
        number_of_samples=len(X_explanation),
        number_of_features=
            X_explanation.shape[1],
        number_of_classes=
            len(classifier.classes_)
    )

    global_importance = (
        np.abs(shap_tensor)
        .mean(axis=(0, 2))
    )

    global_table = (
        pd.DataFrame({
            "Feature": X_explanation.columns,
            "Mean_Absolute_SHAP":
                global_importance
        })
        .sort_values(
            "Mean_Absolute_SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    global_table["Rank"] = np.arange(
        1,
        len(global_table) + 1
    )

    class_tables: Dict[int, pd.DataFrame] = {}

    for class_position, class_label in enumerate(
        classifier.classes_
    ):
        class_importance = (
            np.abs(
                shap_tensor[
                    :,
                    :,
                    class_position
                ]
            )
            .mean(axis=0)
        )

        class_table = (
            pd.DataFrame({
                "Feature":
                    X_explanation.columns,
                "Mean_Absolute_SHAP":
                    class_importance
            })
            .sort_values(
                "Mean_Absolute_SHAP",
                ascending=False
            )
            .reset_index(drop=True)
        )

        class_table["Rank"] = np.arange(
            1,
            len(class_table) + 1
        )

        class_tables[
            int(class_label)
        ] = class_table

    return (
        shap_tensor,
        global_table,
        class_tables
    )


def create_partial_dependence_plots(
    classifier,
    features,
    selected_features,
    output_directory,
    show=False
):
    """
    Create one PDP figure for each pseudo-label class.

    Parameters
    ----------
    classifier : fitted classifier
        Surrogate Random Forest.

    features : pandas.DataFrame
        Data used for calculating partial dependence.

    selected_features : list of str
        Features displayed in each PDP.

    output_directory : str or pathlib.Path
        Figure output directory.

    show : bool, default=False
        Whether figures should be displayed.

    Returns
    -------
    list of pathlib.Path
        Saved PDP figure paths.
    """

    valid_features = [
        feature
        for feature in selected_features
        if feature in features.columns
    ]

    if not valid_features:
        raise ValueError(
            "No selected PDP feature exists "
            "in the feature matrix."
        )

    output_directory = Path(
        output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_paths = []

    number_of_columns = 2
    number_of_rows = int(
        np.ceil(
            len(valid_features)
            / number_of_columns
        )
    )

    for class_label in classifier.classes_:
        figure, axes = plt.subplots(
            number_of_rows,
            number_of_columns,
            figsize=(
                14,
                4.5 * number_of_rows
            ),
            squeeze=False
        )

        flattened_axes = axes.ravel()

        PartialDependenceDisplay.from_estimator(
            estimator=classifier,
            X=features,
            features=valid_features,
            target=int(class_label),
            kind="average",
            grid_resolution=30,
            percentiles=(0.05, 0.95),
            ax=flattened_axes[
                :len(valid_features)
            ]
        )

        for unused_axis in flattened_axes[
            len(valid_features):
        ]:
            unused_axis.set_visible(False)

        segment_name = ENCODED_CLASS_NAMES[
            int(class_label)
        ]

        figure.suptitle(
            f"Partial Dependence: {segment_name}",
            fontsize=15,
            y=1.02
        )

        figure.tight_layout()

        safe_name = (
            segment_name
            .lower()
            .replace(" ", "_")
            .replace("/", "")
        )

        output_path = (
            output_directory
            / f"pdp_{safe_name}.png"
        )

        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        if show:
            plt.show()

        else:
            plt.close(figure)

        saved_paths.append(
            output_path
        )

    return saved_paths


def convert_revenue_to_numeric(
    revenue_values
):
    """
    Convert Revenue into binary numeric values.
    """

    if pd.api.types.is_bool_dtype(
        revenue_values
    ):
        return revenue_values.astype(int)

    normalized_values = (
        revenue_values
        .astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0
    }

    converted_values = normalized_values.map(
        mapping
    )

    if converted_values.isna().any():
        raise ValueError(
            "Some Revenue values could not be converted."
        )

    return converted_values.astype(int)


def create_raw_cluster_profiles(
    raw_shoppers,
    dbscan_labels
):
    """
    Create cluster business and behavioural profiles.

    Returns
    -------
    tuple
        Business summary and raw feature means.
    """

    cleaned_data = (
        raw_shoppers
        .drop_duplicates()
        .reset_index(drop=True)
        .copy()
    )

    labels = pd.Series(
        np.asarray(dbscan_labels).ravel()
    ).astype(int)

    validate_feature_label_alignment(
        cleaned_data,
        labels
    )

    cleaned_data["DBSCAN_Label"] = labels

    cleaned_data["Segment"] = (
        cleaned_data["DBSCAN_Label"]
        .map(CLUSTER_NAMES)
    )

    cleaned_data["Revenue_Numeric"] = (
        convert_revenue_to_numeric(
            cleaned_data["Revenue"]
        )
    )

    business_summary = (
        cleaned_data
        .groupby(
            [
                "DBSCAN_Label",
                "Segment"
            ],
            observed=True
        )
        .agg(
            Sessions=(
                "Revenue_Numeric",
                "size"
            ),
            Purchases=(
                "Revenue_Numeric",
                "sum"
            ),
            Purchase_Rate=(
                "Revenue_Numeric",
                "mean"
            )
        )
        .reset_index()
    )

    business_summary[
        "Dataset_Percentage"
    ] = (
        business_summary["Sessions"]
        / len(cleaned_data)
        * 100
    )

    business_summary[
        "Purchase_Rate_Percentage"
    ] = (
        business_summary["Purchase_Rate"]
        * 100
    )

    profile_features = [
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

    raw_feature_means = (
        cleaned_data
        .groupby(
            "Segment",
            observed=True
        )[profile_features]
        .mean()
        .T
    )

    raw_feature_means[
        "Overall Dataset"
    ] = cleaned_data[
        profile_features
    ].mean()

    return (
        business_summary,
        raw_feature_means
    )


def save_surrogate_classifier(
    classifier_result,
    output_directory,
    filename=(
        "dbscan_pseudo_label_random_forest.joblib"
    )
):
    """
    Save the classifier and required prediction metadata.
    """

    output_directory = Path(
        output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        output_directory / filename
    )

    metadata_path = (
        output_directory
        / "dbscan_pseudo_label_metadata.joblib"
    )

    joblib.dump(
        classifier_result.model,
        model_path
    )

    metadata = {
        "feature_names":
            classifier_result.X_train.columns.tolist(),
        "original_to_encoded":
            ORIGINAL_TO_ENCODED,
        "encoded_to_original":
            ENCODED_TO_ORIGINAL,
        "cluster_names":
            CLUSTER_NAMES,
        "encoded_class_names":
            ENCODED_CLASS_NAMES
    }

    joblib.dump(
        metadata,
        metadata_path
    )

    return model_path, metadata_path


if __name__ == "__main__":
    project_root = find_project_root()

    shoppers_features = load_processed_features(
        "online_shoppers",
        project_root
    )

    dbscan_labels = load_shoppers_dbscan_labels(
        project_root
    )

    classifier_result = (
        train_pseudo_label_classifier(
            features=shoppers_features,
            dbscan_labels=dbscan_labels,
            test_size=0.20,
            n_estimators=400,
            random_state=42
        )
    )

    (
        overall_metrics,
        class_report,
        confusion
    ) = evaluate_surrogate_classifier(
        classifier_result
    )

    feature_importance = (
        calculate_random_forest_importance(
            classifier_result.model,
            shoppers_features.columns
        )
    )

    print(
        "Pseudo-label classifier metrics:"
    )

    print(
        pd.Series(
            overall_metrics
        ).to_string()
    )

    print(
        "\nTop 10 Random Forest features:"
    )

    print(
        feature_importance
        .head(10)
        .to_string(index=False)
    )

    print(
        "\nConfusion matrix:"
    )

    print(confusion)

    assert (
        overall_metrics["Accuracy"]
        >= 0.93
    )

    assert (
        overall_metrics[
            "Balanced Accuracy"
        ]
        >= 0.78
    )

    assert (
        feature_importance.iloc[0][
            "Feature"
        ]
        == "BounceRates"
    )

    print(
        "\nAll interpretation validations passed."
    )
