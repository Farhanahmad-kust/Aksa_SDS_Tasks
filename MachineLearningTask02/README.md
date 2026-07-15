# Titanic Machine Learning Data Analysis

This project performs data loading, cleaning, manipulation, visualization, feature engineering, model training, and model evaluation on the Titanic dataset.

## Project Objective

The goal of this project is to predict whether a Titanic passenger survived or not using basic machine learning techniques.

## Tools and Libraries Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Jupyter Notebook
- Git and GitHub

## Machine Learning Type

This is a supervised machine learning classification problem.

The target variable is:

- `survived`

## Project Workflow

1. Loaded the Titanic dataset
2. Explored dataset structure and missing values
3. Cleaned missing values
4. Removed duplicate and leakage columns
5. Performed exploratory data analysis
6. Created visualizations
7. Applied feature engineering
8. Encoded categorical variables
9. Split data into training and testing sets
10. Scaled numerical features
11. Trained Logistic Regression and Decision Tree models
12. Evaluated models using accuracy, precision, recall, F1-score, and confusion matrix

## Folder Structure

```text
titanic-ml-data-analysis/
├── data/
├── notebooks/
├── outputs/
├── src/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore

Models Used
Logistic Regression
Decision Tree Classifier
Evaluation Metrics
Accuracy
Precision
Recall
F1-score
Confusion Matrix
How to Run

Install required libraries:

pip install -r requirements.txt

Run the main pipeline:

python main.py

Or open the notebook:

notebooks/titanic_analysis.ipynb
Output Files

The project generates:

Model comparison CSV
Model results TXT file
Visualization images inside outputs/plots/
Conclusion

The project demonstrates a complete beginner-friendly machine learning workflow from raw data to model evaluation.


Important: when you paste this README, the inner ```text block may break formatting if copied from chat. Check GitHub preview once after uploading.

---

# Before GitHub push, test this

From the root folder:

```bash
python main.py

You should see:

Machine learning pipeline completed successfully.

and a model comparison table.