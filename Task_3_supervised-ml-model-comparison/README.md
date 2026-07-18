# Supervised Machine Learning Model Comparison

This project demonstrates a complete supervised machine learning workflow using both regression and classification datasets.

The project covers data loading, cleaning, preprocessing, visualization, feature preparation, model training, model evaluation, cross-validation, hyperparameter tuning, and result comparison using tables and graphs.

## Topics Covered

- Supervised Machine Learning
- Regression vs Classification
- Bias-Variance Tradeoff
- Overfitting vs Underfitting
- Cross Validation
- Hyperparameter Tuning
- Model Evaluation Metrics

## Regression Task

### Dataset

The regression task uses the Auto MPG dataset.

### Objective

Predict vehicle fuel efficiency, measured as miles per gallon (`mpg`), using vehicle features such as:

- cylinders
- displacement
- horsepower
- weight
- acceleration
- model year
- origin

### Regression Models Used

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor

### Regression Evaluation Metrics

- MAE
- MSE
- RMSE
- R² Score
- Cross-validation R²

### Best Regression Model

The best regression model was the Tuned Random Forest Regressor.

It achieved the strongest performance because the Auto MPG dataset contains non-linear relationships between features such as weight, horsepower, displacement, model year, and MPG. Random Forest can capture these complex feature interactions better than simple linear models.

## Classification Task

### Dataset

The classification task uses the Breast Cancer Wisconsin Diagnostic dataset from Scikit-learn.

### Objective

Predict whether a tumor is benign or malignant using numerical diagnostic cell measurement features.

For easier interpretation, the target was prepared as:

- `1` = malignant
- `0` = benign

### Classification Models Used

- Logistic Regression
- KNN
- Naive Bayes
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine

### Classification Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Cross-validation F1
- Cross-validation ROC-AUC

### Best Classification Model

The best classification model was the Tuned Logistic Regression model.

It achieved the highest F1-score and strong ROC-AUC performance. This suggests that the Breast Cancer dataset contains highly separable diagnostic features after scaling. Logistic Regression performed well because the benign and malignant classes can be separated effectively using the available numerical features.

## Project Workflow

1. Loaded real-world datasets
2. Inspected dataset structure
3. Checked missing values and duplicates
4. Cleaned and prepared data
5. Created exploratory visualizations
6. Prepared features and target variables
7. Applied train/test split
8. Applied feature scaling
9. Trained multiple regression and classification models
10. Evaluated models using suitable metrics
11. Applied cross-validation
12. Tuned hyperparameters using GridSearchCV
13. Compared original and tuned model results
14. Saved result tables and graphs

## Project Structure

```text
supervised-ml-model-comparison/
├── data/
│   └── auto_mpg.csv
├── notebooks/
│   └── supervised_ml_model_comparison.ipynb
├── outputs/
│   ├── regression_results.csv
│   ├── regression_cross_validation_results.csv
│   ├── regression_best_parameters.csv
│   ├── tuned_regression_results.csv
│   ├── combined_regression_results.csv
│   ├── regression_summary.txt
│   ├── classification_results.csv
│   ├── classification_cross_validation_results.csv
│   ├── classification_best_parameters.csv
│   ├── tuned_classification_results.csv
│   ├── combined_classification_results.csv
│   ├── classification_summary.txt
│   └── plots/
├── src/
│   ├── regression.py
│   └── classification.py
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
