from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "auto-mpg.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"


def create_output_folders():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)


def load_auto_mpg_data(file_path=DATA_PATH):
    """
    Load Auto MPG dataset.

    The original Auto MPG file is whitespace-separated, not comma-separated.
    Missing values are represented by '?'.
    """

    column_names = [
        "mpg",
        "cylinders",
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year",
        "origin",
        "car_name"
    ]

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        names=column_names,
        na_values="?"
    )

    return df


def clean_auto_mpg_data(df):
    """
    Clean Auto MPG dataset.

    Cleaning steps:
    - Drop rows where target column mpg is missing
    - Fill missing horsepower values with median horsepower
    - Drop car_name column
    - Convert categorical whole-number columns to integer
    """

    auto_clean = df.copy()

    auto_clean = auto_clean.dropna(subset=["mpg"])

    horsepower_median = auto_clean["horsepower"].median()
    auto_clean["horsepower"] = auto_clean["horsepower"].fillna(horsepower_median)

    auto_clean = auto_clean.drop(columns=["car_name"])

    auto_clean["cylinders"] = auto_clean["cylinders"].astype(int)
    auto_clean["model_year"] = auto_clean["model_year"].astype(int)
    auto_clean["origin"] = auto_clean["origin"].astype(int)

    return auto_clean


def create_regression_visualizations(auto_clean):
    """
    Create and save regression dataset visualizations.
    """

    # MPG distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=auto_clean, x="mpg", bins=30, kde=True)
    plt.title("Distribution of MPG")
    plt.xlabel("Miles Per Gallon")
    plt.ylabel("Number of Cars")
    plt.savefig(PLOTS_DIR / "auto_mpg_distribution.png", bbox_inches="tight")
    plt.close()

    # MPG vs weight
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=auto_clean, x="weight", y="mpg")
    plt.title("MPG vs Weight")
    plt.xlabel("Weight")
    plt.ylabel("MPG")
    plt.savefig(PLOTS_DIR / "auto_mpg_vs_weight.png", bbox_inches="tight")
    plt.close()

    # MPG vs horsepower
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=auto_clean, x="horsepower", y="mpg")
    plt.title("MPG vs Horsepower")
    plt.xlabel("Horsepower")
    plt.ylabel("MPG")
    plt.savefig(PLOTS_DIR / "auto_mpg_vs_horsepower.png", bbox_inches="tight")
    plt.close()

    # MPG vs displacement
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=auto_clean, x="displacement", y="mpg")
    plt.title("MPG vs Displacement")
    plt.xlabel("Displacement")
    plt.ylabel("MPG")
    plt.savefig(PLOTS_DIR / "auto_mpg_vs_displacement.png", bbox_inches="tight")
    plt.close()

    # MPG by cylinders
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=auto_clean, x="cylinders", y="mpg")
    plt.title("MPG by Number of Cylinders")
    plt.xlabel("Cylinders")
    plt.ylabel("MPG")
    plt.savefig(PLOTS_DIR / "auto_mpg_by_cylinders.png", bbox_inches="tight")
    plt.close()

    # MPG by origin
    origin_plot_df = auto_clean.copy()
    origin_plot_df["origin_label"] = origin_plot_df["origin"].map({
        1: "USA",
        2: "Europe",
        3: "Japan"
    })

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=origin_plot_df, x="origin_label", y="mpg")
    plt.title("MPG by Car Origin")
    plt.xlabel("Origin")
    plt.ylabel("MPG")
    plt.savefig(PLOTS_DIR / "auto_mpg_by_origin.png", bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(10, 7))
    correlation_matrix = auto_clean.corr()

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f"
    )

    plt.title("Auto MPG Correlation Heatmap")
    plt.savefig(PLOTS_DIR / "auto_mpg_correlation_heatmap.png", bbox_inches="tight")
    plt.close()


def prepare_regression_data(auto_clean):
    """
    Prepare Auto MPG data for machine learning.

    Steps:
    - One-hot encode origin because it represents categories
    - Split into features and target
    - Train/test split
    - Scale features using StandardScaler
    """

    auto_ml = auto_clean.copy()

    auto_ml = pd.get_dummies(
        auto_ml,
        columns=["origin"],
        drop_first=True
    )

    bool_columns = auto_ml.select_dtypes(include=["bool"]).columns
    auto_ml[bool_columns] = auto_ml[bool_columns].astype(int)

    X = auto_ml.drop(columns=["mpg"])
    y = auto_ml["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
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


def train_regression_models(X_train, y_train):
    """
    Train five regression models.
    """

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    trained_models = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[model_name] = model

    return trained_models


def evaluate_regression_models(trained_models, X_test, y_test):
    """
    Evaluate regression models using MAE, MSE, RMSE, and R2 Score.
    """

    results = []
    predictions = {}

    for model_name, model in trained_models.items():
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": model_name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="R2 Score", ascending=False)

    return results_df, predictions


def run_regression_cross_validation(X_train, y_train):
    """
    Run 5-fold cross-validation using R2 score.
    """

    cv_models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    cv_results = []

    for model_name, model in cv_models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="r2"
        )

        cv_results.append({
            "Model": model_name,
            "CV R2 Mean": scores.mean(),
            "CV R2 Std": scores.std()
        })

    cv_results_df = pd.DataFrame(cv_results)
    cv_results_df = cv_results_df.sort_values(by="CV R2 Mean", ascending=False)

    return cv_results_df


def tune_regression_models(X_train, y_train):
    """
    Tune regression model hyperparameters using GridSearchCV.
    """

    ridge_params = {
        "alpha": [0.01, 0.1, 1, 10, 100]
    }

    lasso_params = {
        "alpha": [0.001, 0.01, 0.1, 1, 10]
    }

    tree_params = {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }

    forest_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 6, 8, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid_searches = {
        "Tuned Ridge Regression": GridSearchCV(
            Ridge(),
            ridge_params,
            cv=5,
            scoring="r2"
        ),
        "Tuned Lasso Regression": GridSearchCV(
            Lasso(max_iter=10000),
            lasso_params,
            cv=5,
            scoring="r2"
        ),
        "Tuned Decision Tree Regressor": GridSearchCV(
            DecisionTreeRegressor(random_state=42),
            tree_params,
            cv=5,
            scoring="r2"
        ),
        "Tuned Random Forest Regressor": GridSearchCV(
            RandomForestRegressor(random_state=42),
            forest_params,
            cv=5,
            scoring="r2",
            n_jobs=-1
        )
    }

    tuned_models = []
    best_parameters = []

    for model_name, grid_search in grid_searches.items():
        grid_search.fit(X_train, y_train)

        tuned_models.append({
            "Model": model_name,
            "Best Estimator": grid_search.best_estimator_
        })

        best_parameters.append({
            "Model": model_name,
            "Best Parameters": grid_search.best_params_,
            "Best CV R2": grid_search.best_score_
        })

    tuned_models_dict = {
        item["Model"]: item["Best Estimator"]
        for item in tuned_models
    }

    best_params_df = pd.DataFrame(best_parameters)

    return tuned_models_dict, best_params_df


def plot_regression_results(results_df, predictions, y_test):
    """
    Save regression comparison plots.
    """

    # RMSE comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="RMSE"
    )
    plt.title("Regression Models RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "regression_rmse_comparison.png", bbox_inches="tight")
    plt.close()

    # R2 comparison
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=results_df,
        x="Model",
        y="R2 Score"
    )
    plt.title("Regression Models R2 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "regression_r2_comparison.png", bbox_inches="tight")
    plt.close()

    # Actual vs predicted for best model
    best_model_name = results_df.sort_values(
        by="R2 Score",
        ascending=False
    ).iloc[0]["Model"]

    best_predictions = predictions[best_model_name]

    plt.figure(figsize=(7, 6))
    sns.scatterplot(
        x=y_test,
        y=best_predictions
    )
    plt.title(f"Actual vs Predicted MPG - {best_model_name}")
    plt.xlabel("Actual MPG")
    plt.ylabel("Predicted MPG")
    plt.savefig(PLOTS_DIR / "regression_actual_vs_predicted.png", bbox_inches="tight")
    plt.close()


def plot_cross_validation_results(cv_results_df):
    """
    Save cross-validation comparison plot.
    """

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=cv_results_df,
        x="Model",
        y="CV R2 Mean"
    )
    plt.title("Regression Models Cross-Validation R2 Comparison")
    plt.xlabel("Model")
    plt.ylabel("Mean CV R2 Score")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "regression_cv_r2_comparison.png", bbox_inches="tight")
    plt.close()


def plot_tuned_regression_results(tuned_results_df):
    """
    Save tuned model comparison plots.
    """

    plt.figure(figsize=(11, 5))
    sns.barplot(
        data=tuned_results_df,
        x="Model",
        y="R2 Score"
    )
    plt.title("Tuned Regression Models R2 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "tuned_regression_r2_comparison.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(11, 5))
    sns.barplot(
        data=tuned_results_df,
        x="Model",
        y="RMSE"
    )
    plt.title("Tuned Regression Models RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=30, ha="right")
    plt.savefig(PLOTS_DIR / "tuned_regression_rmse_comparison.png", bbox_inches="tight")
    plt.close()


def save_regression_summary(combined_results_df, best_params_df):
    """
    Save a readable text summary of regression results.
    """

    best_model = combined_results_df.sort_values(
        by="R2 Score",
        ascending=False
    ).iloc[0]

    summary_path = OUTPUTS_DIR / "regression_summary.txt"

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Auto MPG Regression Model Comparison\n")
        file.write("====================================\n\n")

        file.write("Best Regression Model\n")
        file.write("---------------------\n")
        file.write(f"Model: {best_model['Model']}\n")
        file.write(f"MAE: {best_model['MAE']:.4f}\n")
        file.write(f"MSE: {best_model['MSE']:.4f}\n")
        file.write(f"RMSE: {best_model['RMSE']:.4f}\n")
        file.write(f"R2 Score: {best_model['R2 Score']:.4f}\n\n")

        file.write("Explanation\n")
        file.write("-----------\n")
        file.write(
            "The best model was selected based on the highest R2 Score "
            "and the lowest MAE/RMSE values. Random Forest models usually "
            "perform well on this dataset because Auto MPG contains non-linear "
            "relationships between weight, horsepower, displacement, model year, "
            "and fuel efficiency.\n\n"
        )

        file.write("Combined Regression Results\n")
        file.write("---------------------------\n")
        file.write(combined_results_df.to_string(index=False))
        file.write("\n\n")

        file.write("Best Hyperparameters\n")
        file.write("--------------------\n")
        file.write(best_params_df.to_string(index=False))


def run_regression_pipeline():
    """
    Run the complete Auto MPG regression pipeline.
    """

    create_output_folders()

    print("Loading Auto MPG dataset...")
    auto_df = load_auto_mpg_data()

    print("Cleaning Auto MPG dataset...")
    auto_clean = clean_auto_mpg_data(auto_df)

    print("Creating regression visualizations...")
    create_regression_visualizations(auto_clean)

    print("Preparing regression data...")
    X_train, X_test, y_train, y_test = prepare_regression_data(auto_clean)

    print("Training regression models...")
    trained_models = train_regression_models(X_train, y_train)

    print("Evaluating regression models...")
    regression_results_df, predictions = evaluate_regression_models(
        trained_models,
        X_test,
        y_test
    )

    regression_results_df.to_csv(
        OUTPUTS_DIR / "regression_results.csv",
        index=False
    )

    plot_regression_results(
        regression_results_df,
        predictions,
        y_test
    )

    print("Running cross-validation...")
    cv_results_df = run_regression_cross_validation(X_train, y_train)

    cv_results_df.to_csv(
        OUTPUTS_DIR / "regression_cross_validation_results.csv",
        index=False
    )

    plot_cross_validation_results(cv_results_df)

    print("Tuning regression models...")
    tuned_models, best_params_df = tune_regression_models(X_train, y_train)

    best_params_df.to_csv(
        OUTPUTS_DIR / "regression_best_parameters.csv",
        index=False
    )

    print("Evaluating tuned regression models...")
    tuned_results_df, tuned_predictions = evaluate_regression_models(
        tuned_models,
        X_test,
        y_test
    )

    tuned_results_df.to_csv(
        OUTPUTS_DIR / "tuned_regression_results.csv",
        index=False
    )

    plot_tuned_regression_results(tuned_results_df)

    combined_results_df = pd.concat(
        [regression_results_df, tuned_results_df],
        ignore_index=True
    ).sort_values(by="R2 Score", ascending=False)

    combined_results_df.to_csv(
        OUTPUTS_DIR / "combined_regression_results.csv",
        index=False
    )

    save_regression_summary(
        combined_results_df,
        best_params_df
    )

    print("\nRegression pipeline completed successfully.")
    print("\nBest models:")
    print(combined_results_df.head())


if __name__ == "__main__":
    run_regression_pipeline()