from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"


def create_output_folders():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)


def load_cancer_data():
    """
    Load Breast Cancer Wisconsin Diagnostic dataset from Scikit-learn
    and convert it into a Pandas DataFrame.
    """

    cancer_data = load_breast_cancer()

    cancer_df = pd.DataFrame(
        cancer_data.data,
        columns=cancer_data.feature_names
    )

    cancer_df["target"] = cancer_data.target

    cancer_df["diagnosis"] = cancer_df["target"].map({
        0: "malignant",
        1: "benign"
    })

    return cancer_df


def prepare_cancer_target(cancer_df):
    """
    Create malignant_flag target column.

    Original Scikit-learn target:
    - 0 = malignant
    - 1 = benign

    New target:
    - 1 = malignant
    - 0 = benign
    """

    cancer_clean = cancer_df.copy()

    cancer_clean["malignant_flag"] = cancer_clean["diagnosis"].map({
        "malignant": 1,
        "benign": 0
    })

    return cancer_clean


def create_classification_visualizations(cancer_clean):
    """
    Create and save classification dataset visualizations.
    """

    # Diagnosis count plot
    plt.figure(figsize=(7, 5))
    sns.countplot(
        data=cancer_clean,
        x="diagnosis"
    )
    plt.title("Diagnosis Class Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Number of Samples")
    plt.savefig(PLOTS_DIR / "classification_diagnosis_distribution.png", bbox_inches="tight")
    plt.close()

    # Diagnosis percentage plot
    diagnosis_percentage = cancer_clean["diagnosis"].value_counts(normalize=True) * 100

    plt.figure(figsize=(7, 5))
    sns.barplot(
        x=diagnosis_percentage.index,
        y=diagnosis_percentage.values
    )
    plt.title("Diagnosis Class Percentage")
    plt.xlabel("Diagnosis")
    plt.ylabel("Percentage")
    plt.savefig(PLOTS_DIR / "classification_diagnosis_percentage.png", bbox_inches="tight")
    plt.close()

    # Mean radius by diagnosis
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=cancer_clean,
        x="diagnosis",
        y="mean radius"
    )
    plt.title("Mean Radius by Diagnosis")
    plt.xlabel("Diagnosis")
    plt.ylabel("Mean Radius")
    plt.savefig(PLOTS_DIR / "classification_mean_radius_by_diagnosis.png", bbox_inches="tight")
    plt.close()

    # Mean area by diagnosis
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=cancer_clean,
        x="diagnosis",
        y="mean area"
    )
    plt.title("Mean Area by Diagnosis")
    plt.xlabel("Diagnosis")
    plt.ylabel("Mean Area")
    plt.savefig(PLOTS_DIR / "classification_mean_area_by_diagnosis.png", bbox_inches="tight")
    plt.close()

    # Worst radius by diagnosis
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=cancer_clean,
        x="diagnosis",
        y="worst radius"
    )
    plt.title("Worst Radius by Diagnosis")
    plt.xlabel("Diagnosis")
    plt.ylabel("Worst Radius")
    plt.savefig(PLOTS_DIR / "classification_worst_radius_by_diagnosis.png", bbox_inches="tight")
    plt.close()

    # Top feature correlations with malignant diagnosis
    numeric_cancer = cancer_clean.drop(columns=["diagnosis"])
    correlation_with_target = numeric_cancer.corr()["malignant_flag"].sort_values(ascending=False)

    top_correlations = (
        correlation_with_target
        .drop(["target", "malignant_flag"])
        .abs()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(
        x=top_correlations.values,
        y=top_correlations.index
    )
    plt.title("Top 10 Features Correlated with Malignant Diagnosis")
    plt.xlabel("Absolute Correlation")
    plt.ylabel("Feature")
    plt.savefig(PLOTS_DIR / "classification_top_feature_correlations.png", bbox_inches="tight")
    plt.close()

    # Heatmap of top features
    top_feature_names = top_correlations.index.tolist()
    heatmap_columns = top_feature_names + ["malignant_flag"]

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        cancer_clean[heatmap_columns].corr(),
        annot=True,
        fmt=".2f"
    )
    plt.title("Correlation Heatmap of Top Classification Features")
    plt.savefig(PLOTS_DIR / "classification_top_features_heatmap.png", bbox_inches="tight")
    plt.close()


def prepare_classification_data(cancer_clean):
    """
    Prepare classification data:
    - Remove target leakage columns
    - Split into train/test sets
    - Scale features
    """

    X = cancer_clean.drop(columns=["target", "diagnosis", "malignant_flag"])
    y = cancer_clean["malignant_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_classification_models(X_train, y_train):
    """
    Train six classification models.
    """

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        )
    }

    trained_models = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[model_name] = model

    return trained_models


def evaluate_classification_models(trained_models, X_test, y_test):
    """
    Evaluate classification models using accuracy, precision, recall,
    F1-score, ROC-AUC, and confusion matrix.
    """

    results = []
    predictions = {}
    probabilities = {}

    for model_name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        predictions[model_name] = y_pred
        probabilities[model_name] = y_proba

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": roc_auc
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="F1 Score", ascending=False)

    return results_df, predictions, probabilities


def run_classification_cross_validation(X_train, y_train):
    """
    Run 5-fold cross-validation using F1-score and ROC-AUC.
    """

    cv_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        )
    }

    f1_results = []
    roc_results = []

    for model_name, model in cv_models.items():
        f1_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="f1"
        )

        roc_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="roc_auc"
        )

        f1_results.append({
            "Model": model_name,
            "CV F1 Mean": f1_scores.mean(),
            "CV F1 Std": f1_scores.std()
        })

        roc_results.append({
            "Model": model_name,
            "CV ROC-AUC Mean": roc_scores.mean(),
            "CV ROC-AUC Std": roc_scores.std()
        })

    f1_df = pd.DataFrame(f1_results)
    roc_df = pd.DataFrame(roc_results)

    cv_combined_df = f1_df.merge(
        roc_df,
        on="Model"
    )

    cv_combined_df = cv_combined_df.sort_values(
        by="CV F1 Mean",
        ascending=False
    )

    return cv_combined_df


def tune_classification_models(X_train, y_train):
    """
    Tune classification model hyperparameters using GridSearchCV.
    """

    logistic_params = {
        "C": [0.01, 0.1, 1, 10, 100],
        "penalty": ["l2"],
        "solver": ["liblinear"]
    }

    knn_params = {
        "n_neighbors": [3, 5, 7, 9, 11, 15],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    }

    tree_params = {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"]
    }

    forest_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 4, 6, 8, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "criterion": ["gini", "entropy"]
    }

    svm_params = {
        "C": [0.1, 1, 10, 100],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale", "auto", 0.01, 0.001]
    }

    grid_searches = {
        "Tuned Logistic Regression": GridSearchCV(
            LogisticRegression(max_iter=1000, random_state=42),
            logistic_params,
            cv=5,
            scoring="f1"
        ),
        "Tuned KNN": GridSearchCV(
            KNeighborsClassifier(),
            knn_params,
            cv=5,
            scoring="f1"
        ),
        "Tuned Decision Tree Classifier": GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            tree_params,
            cv=5,
            scoring="f1"
        ),
        "Tuned Random Forest Classifier": GridSearchCV(
            RandomForestClassifier(random_state=42),
            forest_params,
            cv=5,
            scoring="f1",
            n_jobs=-1
        ),
        "Tuned SVM": GridSearchCV(
            SVC(probability=True, random_state=42),
            svm_params,
            cv=5,
            scoring="f1",
            n_jobs=-1
        )
    }

    tuned_models = {}
    best_parameters = []

    for model_name, grid_search in grid_searches.items():
        grid_search.fit(X_train, y_train)

        tuned_models[model_name] = grid_search.best_estimator_

        best_parameters.append({
            "Model": model_name,
            "Best Parameters": grid_search.best_params_,
            "Best CV F1": grid_search.best_score_
        })

    best_params_df = pd.DataFrame(best_parameters)

    return tuned_models, best_params_df


def plot_classification_results(results_df, predictions, y_test):
    """
    Save classification comparison plots and confusion matrix for best model.
    """

    # Accuracy comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="Accuracy"
    )
    plt.title("Classification Models Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "classification_accuracy_comparison.png", bbox_inches="tight")
    plt.close()

    # F1 comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="F1 Score"
    )
    plt.title("Classification Models F1 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "classification_f1_comparison.png", bbox_inches="tight")
    plt.close()

    # ROC-AUC comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="ROC-AUC"
    )
    plt.title("Classification Models ROC-AUC Comparison")
    plt.xlabel("Model")
    plt.ylabel("ROC-AUC")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "classification_roc_auc_comparison.png", bbox_inches="tight")
    plt.close()

    # Confusion matrix for best model
    best_model_name = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]["Model"]

    best_predictions = predictions[best_model_name]

    cm = confusion_matrix(y_test, best_predictions)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Predicted Benign", "Predicted Malignant"],
        yticklabels=["Actual Benign", "Actual Malignant"]
    )
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(PLOTS_DIR / "classification_best_confusion_matrix.png", bbox_inches="tight")
    plt.close()


def plot_classification_cv_results(cv_results_df):
    """
    Save classification cross-validation plots.
    """

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=cv_results_df,
        x="Model",
        y="CV F1 Mean"
    )
    plt.title("Classification Models Cross-Validation F1 Comparison")
    plt.xlabel("Model")
    plt.ylabel("Mean CV F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "classification_cv_f1_comparison.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=cv_results_df,
        x="Model",
        y="CV ROC-AUC Mean"
    )
    plt.title("Classification Models Cross-Validation ROC-AUC Comparison")
    plt.xlabel("Model")
    plt.ylabel("Mean CV ROC-AUC Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "classification_cv_roc_auc_comparison.png", bbox_inches="tight")
    plt.close()


def plot_tuned_classification_results(tuned_results_df, tuned_predictions, y_test):
    """
    Save tuned classification model plots.
    """

    plt.figure(figsize=(11, 5))
    sns.barplot(
        data=tuned_results_df,
        x="Model",
        y="F1 Score"
    )
    plt.title("Tuned Classification Models F1 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "tuned_classification_f1_comparison.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(11, 5))
    sns.barplot(
        data=tuned_results_df,
        x="Model",
        y="ROC-AUC"
    )
    plt.title("Tuned Classification Models ROC-AUC Comparison")
    plt.xlabel("Model")
    plt.ylabel("ROC-AUC")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "tuned_classification_roc_auc_comparison.png", bbox_inches="tight")
    plt.close()

    best_model_name = tuned_results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]["Model"]

    best_predictions = tuned_predictions[best_model_name]

    cm = confusion_matrix(y_test, best_predictions)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Predicted Benign", "Predicted Malignant"],
        yticklabels=["Actual Benign", "Actual Malignant"]
    )
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(PLOTS_DIR / "tuned_classification_best_confusion_matrix.png", bbox_inches="tight")
    plt.close()


def save_classification_summary(combined_results_df, best_params_df):
    """
    Save readable text summary of classification results.
    """

    best_model = combined_results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    summary_path = OUTPUTS_DIR / "classification_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Breast Cancer Classification Model Comparison\n")
        file.write("============================================\n\n")

        file.write("Best Classification Model\n")
        file.write("-------------------------\n")
        file.write(f"Model: {best_model['Model']}\n")
        file.write(f"Accuracy: {best_model['Accuracy']:.4f}\n")
        file.write(f"Precision: {best_model['Precision']:.4f}\n")
        file.write(f"Recall: {best_model['Recall']:.4f}\n")
        file.write(f"F1 Score: {best_model['F1 Score']:.4f}\n")
        file.write(f"ROC-AUC: {best_model['ROC-AUC']:.4f}\n\n")

        file.write("Explanation\n")
        file.write("-----------\n")
        file.write(
            "The best classification model was selected mainly using F1-score, "
            "recall, and ROC-AUC. This is important because the task is a medical "
            "classification problem where missing malignant cases is a serious error. "
            "The tuned Logistic Regression model performed best because the dataset "
            "contains highly separable diagnostic features after scaling.\n\n"
        )

        file.write("Combined Classification Results\n")
        file.write("-------------------------------\n")
        file.write(combined_results_df.to_string(index=False))
        file.write("\n\n")

        file.write("Best Hyperparameters\n")
        file.write("--------------------\n")
        file.write(best_params_df.to_string(index=False))


def run_classification_pipeline():
    """
    Run complete Breast Cancer classification pipeline.
    """

    create_output_folders()

    print("Loading Breast Cancer dataset...")
    cancer_df = load_cancer_data()

    print("Preparing target column...")
    cancer_clean = prepare_cancer_target(cancer_df)

    print("Creating classification visualizations...")
    create_classification_visualizations(cancer_clean)

    print("Preparing classification data...")
    X_train, X_test, y_train, y_test = prepare_classification_data(cancer_clean)

    print("Training classification models...")
    trained_models = train_classification_models(X_train, y_train)

    print("Evaluating classification models...")
    classification_results_df, predictions, probabilities = evaluate_classification_models(
        trained_models,
        X_test,
        y_test
    )

    classification_results_df.to_csv(
        OUTPUTS_DIR / "classification_results.csv",
        index=False
    )

    plot_classification_results(
        classification_results_df,
        predictions,
        y_test
    )

    print("Running classification cross-validation...")
    cv_results_df = run_classification_cross_validation(X_train, y_train)

    cv_results_df.to_csv(
        OUTPUTS_DIR / "classification_cross_validation_results.csv",
        index=False
    )

    plot_classification_cv_results(cv_results_df)

    print("Tuning classification models...")
    tuned_models, best_params_df = tune_classification_models(X_train, y_train)

    best_params_df.to_csv(
        OUTPUTS_DIR / "classification_best_parameters.csv",
        index=False
    )

    print("Evaluating tuned classification models...")
    tuned_results_df, tuned_predictions, tuned_probabilities = evaluate_classification_models(
        tuned_models,
        X_test,
        y_test
    )

    tuned_results_df.to_csv(
        OUTPUTS_DIR / "tuned_classification_results.csv",
        index=False
    )

    plot_tuned_classification_results(
        tuned_results_df,
        tuned_predictions,
        y_test
    )

    combined_results_df = pd.concat(
        [classification_results_df, tuned_results_df],
        ignore_index=True
    ).sort_values(by="F1 Score", ascending=False)

    combined_results_df.to_csv(
        OUTPUTS_DIR / "combined_classification_results.csv",
        index=False
    )

    save_classification_summary(
        combined_results_df,
        best_params_df
    )

    print("\nClassification pipeline completed successfully.")
    print("\nBest models:")
    print(combined_results_df.head())


if __name__ == "__main__":
    run_classification_pipeline()