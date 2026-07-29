# Advanced Unsupervised Learning, Clustering and Model Interpretation

An experimental machine-learning project comparing clustering, dimensionality-reduction and explainable-AI techniques on a structured e-commerce dataset and a high-dimensional handwritten-digits dataset.

## Project Objective

The project investigates how preprocessing, feature scaling, hyperparameter selection and dimensionality reduction affect unsupervised-learning performance.

It includes:

- Six clustering algorithms
- Five dimensionality-reduction algorithms
- Hyperparameter tuning
- Internal and external cluster evaluation
- Cluster visualizations
- Pseudo-label classification
- Feature importance
- Permutation importance
- SHAP interpretation
- Partial Dependence Plots
- Business interpretation

## Datasets

### 1. Online Shoppers Purchasing Intention

A structured e-commerce dataset containing session-level browsing behaviour.

| Property | Value |
|---|---:|
| Original samples | 12,330 |
| Samples after duplicate removal | 12,205 |
| Original input features | 17 |
| Final processed features | 75 |
| Duplicate rows removed | 125 |
| Missing values | 0 |
| Ground-truth variable | Revenue |
| Ground-truth use | Post-clustering business validation only |

The dataset includes page counts, page durations, bounce rates, exit rates, page value, visitor type, traffic source and technical session information.

Source:

Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5F88Q

Dataset page:

https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

### 2. Optical Recognition of Handwritten Digits

A high-dimensional dataset containing flattened 8 × 8 handwritten-digit images.

| Property | Value |
|---|---:|
| Samples | 1,797 |
| Original features | 64 |
| Final processed features | 48 |
| True classes | 10 |
| Pixel-value range | 0–16 |
| Constant features | 3 |
| Features removed by variance threshold | 16 |
| Missing values | 0 |

The project uses the 1,797-sample copy provided through `sklearn.datasets.load_digits`.

Original source:

Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C50P49

UCI dataset page:

https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

Scikit-learn documentation:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

## Important Unsupervised-Learning Rule

Ground-truth labels were removed before clustering:

- `Revenue` was excluded from Online Shoppers preprocessing and clustering.
- Digit classes were excluded from Digits preprocessing and clustering.

These labels were used only after clustering for external evaluation and business interpretation.

## Algorithms

### Clustering

- K-Means
- Hierarchical Agglomerative Clustering
- DBSCAN
- Gaussian Mixture Model
- Mean Shift
- Spectral Clustering

### Dimensionality Reduction

- PCA
- Kernel PCA
- Independent Component Analysis
- t-SNE
- UMAP

### Evaluation Metrics

Internal metrics:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Inertia
- Cluster coverage
- Noise percentage
- Smallest-cluster percentage

External Digits metrics:

- Adjusted Rand Index
- Normalized Mutual Information
- Cluster Purity

## Project Structure

```text
advanced_unsupervised_learning/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── notebooks/
│   ├── 01_dataset_setup_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_online_shoppers_experiments.ipynb
│   ├── 04_digits_experiments.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_model_interpretation.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── dimensionality_reduction.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── interpretation.py
│
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
│
├── report/
│   └── final_report.pdf
│
├── presentation/
│   └── final_presentation.pptx
│
├── requirements.txt
└── README.md
```

## Preprocessing

### Online Shoppers

The selected preprocessing configuration was:

```text
log_transformed__robust
```

Steps:

1. Removed 125 duplicate sessions.
2. Removed `Revenue` from the feature matrix.
3. Treated operating system, browser, region and traffic type as categorical variables.
4. Applied `log1p` to positively skewed non-negative numerical features.
5. Applied Robust Scaling to numerical features.
6. Applied one-hot encoding to categorical features.
7. Produced a final matrix of 12,205 rows and 75 features.

Screening result:

| Metric | Result |
|---|---:|
| Selected clusters | 2 |
| Sampled Silhouette Score | 0.5873 |
| Davies-Bouldin Index | 0.6048 |
| Smallest cluster | 6.60% |
| Feature-dominance ratio | 2.22 |

### Digits

The selected preprocessing configuration was:

```text
low_variance_removed__minmax
```

Steps:

1. Removed pixel features with variance less than or equal to 1.0.
2. Reduced the feature count from 64 to 48.
3. Applied Min-Max Scaling.
4. Preserved true digit labels separately for external evaluation.

Screening result:

| Metric | Result |
|---|---:|
| Selected clusters | 9 |
| Silhouette Score | 0.1896 |
| Davies-Bouldin Index | 1.7522 |
| Calinski-Harabasz Index | 178.7251 |
| Adjusted Rand Index | 0.5931 |
| Normalized Mutual Information | 0.7152 |

## Main Results

### Online Shoppers

DBSCAN produced the best original-space cluster separation.

| Property | Result |
|---|---:|
| Selected method | DBSCAN |
| Number of clusters | 2 |
| `eps` | 2.2772 |
| `min_samples` | 15 |
| Common-sample Silhouette Score | 0.6308 |
| Davies-Bouldin Index | 0.4453 |
| Coverage | 89.80% |
| Noise | 10.20% |

DBSCAN was selected because it achieved strong separation while identifying unusual observations as noise.

Spectral Clustering was the strongest full-coverage alternative.

UMAP produced the most commercially actionable reduced-space segmentation, including groups with strongly different purchase rates, but those clusters were less compact when evaluated in the original feature space.

### Digits

t-SNE followed by K-Means produced the strongest agreement with the true digit classes.

| Property | Result |
|---|---:|
| Selected method | t-SNE + K-Means |
| Perplexity | 30 |
| Learning rate | 100 |
| Number of clusters | 11 |
| Trustworthiness | 0.9930 |
| Adjusted Rand Index | 0.8861 |
| Normalized Mutual Information | 0.9115 |
| Cluster Purity | 0.9499 |

UMAP plus K-Means was the strongest reusable reduced-space approach:

| Metric | Result |
|---|---:|
| Neighbours | 15 |
| Minimum distance | 0.0 |
| Trustworthiness | 0.9889 |
| Adjusted Rand Index | 0.8063 |
| Normalized Mutual Information | 0.8916 |

Hierarchical Clustering was the strongest direct clustering method without nonlinear dimensionality reduction.

## DBSCAN Business Segments

| Segment | Sessions | Dataset Share | Purchase Rate |
|---|---:|---:|---:|
| Noise / unusual sessions | 1,206 | 9.88% | 29.19% |
| Low-engagement cluster | 565 | 4.63% | 0.53% |
| Mainstream cluster | 10,434 | 85.49% | 14.88% |

### Low-Engagement Cluster

This segment had extremely high average bounce and exit rates, with almost no informational or product activity.

Possible interpretation:

- Immediate exits
- Poorly targeted traffic
- Irrelevant landing pages
- Accidental visitors

Recommended action:

- Improve landing-page relevance
- Improve site-loading speed
- Review advertising targeting
- Make the first customer interaction clearer

### Mainstream Cluster

This segment represented typical shoppers with moderate product activity, low bounce rates and an average purchase rate.

Recommended action:

- Product recommendations
- Checkout optimization
- Cart reminders
- Standard conversion campaigns

### Noise or Unusual Sessions

These sessions had the highest purchase rate and higher-than-average informational activity, product duration and page value.

Possible interpretation:

- High-intent shoppers
- Research-heavy customers
- Unusual browsing sessions
- Behavioural anomalies

Because DBSCAN noise is heterogeneous, it should be investigated separately instead of being treated as one conventional customer segment.

## Model Interpretation

A Random Forest classifier was trained using DBSCAN assignments as pseudo-labels.

| Metric | Score |
|---|---:|
| Accuracy | 0.9336 |
| Balanced Accuracy | 0.7890 |
| Macro F1 Score | 0.8263 |
| Weighted F1 Score | 0.9216 |

Class-specific results:

| Segment | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Noise / unusual sessions | 0.8846 | 0.3817 | 0.5333 |
| Low-engagement cluster | 0.9739 | 0.9912 | 0.9825 |
| Mainstream cluster | 0.9338 | 0.9943 | 0.9631 |

The low recall for noise confirms that DBSCAN noise does not form one homogeneous class.

### Most Influential Features

The main interpretation methods identified:

1. BounceRates
2. Informational_Duration
3. Informational
4. ExitRates
5. ProductRelated_Duration
6. ProductRelated
7. PageValues
8. Administrative_Duration

Browser, region, traffic source, month and weekend had secondary influence.

### Explainability Methods

The project includes:

- Random Forest impurity importance
- Test-set permutation importance using balanced accuracy
- Global SHAP importance
- Class-specific SHAP importance
- SHAP summary plots
- Partial Dependence Plots
- Raw cluster profiles

## Metric Consistency Note

The Online Shoppers K-Means silhouette score differs according to evaluation scope:

- Full 12,205-session silhouette: `0.5746`
- Sampled notebook estimate: `0.5873`

The final comparison notebook uses a common 3,000-session evaluation sample so computationally expensive and full-data algorithms can be compared fairly on identical observations.

## Installation

### 1. Create a virtual environment

```powershell
python -m venv .venv
```

### 2. Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Register the VS Code notebook kernel

```powershell
python -m ipykernel install --user --name advanced-unsupervised-learning --display-name "Advanced Unsupervised Learning"
```

Select this kernel inside each VS Code notebook.

## Notebook Execution Order

Run notebooks in this order:

1. `01_dataset_setup_eda.ipynb`
2. `02_preprocessing.ipynb`
3. `03_online_shoppers_experiments.ipynb`
4. `04_digits_experiments.ipynb`
5. `05_evaluation.ipynb`
6. `06_model_interpretation.ipynb`

Running notebooks out of order may cause processed data, cluster labels or saved experiment outputs to be unavailable.

## Source Module Validation

Run these commands from the project root:

```powershell
python src/data_loader.py
python src/preprocessing.py
python src/clustering.py
python src/dimensionality_reduction.py
python src/evaluation.py
python src/visualization.py
python src/interpretation.py
```

Each module contains a validation section and should finish with:

```text
All ... validations passed.
```

## Generated Outputs

### Figures

The project generates:

- Correlation heatmaps
- Pair plots
- Elbow plots
- Silhouette plots
- Hierarchical dendrograms
- PCA projections
- Kernel PCA projections
- ICA projections
- t-SNE projections
- UMAP projections
- Cluster scatter plots
- SHAP plots
- Partial Dependence Plots
- Cluster profile heatmaps

### Tables

Generated tables include:

- Preprocessing comparisons
- Hyperparameter results
- Algorithm evaluation tables
- Cluster composition tables
- Purchase-rate summaries
- Feature-importance tables
- SHAP importance tables
- Final comparative rankings

### Models

Saved models include:

- Fitted preprocessing objects
- Clustering models where supported
- DBSCAN pseudo-label Random Forest
- Class-label and feature metadata

## Reproducibility

The project uses:

```text
random_state = 42
```

where supported.

Some nonlinear techniques, particularly t-SNE and UMAP, may produce small platform-dependent differences because of optimization and numerical implementation details.

## Limitations

- Clustering quality depends strongly on preprocessing and distance representation.
- Internal metrics do not guarantee business usefulness.
- External Digits labels were unavailable to the clustering algorithms and were used only for evaluation.
- t-SNE is primarily a visualization method and does not provide a stable transformation for unseen data.
- DBSCAN noise is heterogeneous and should not be treated as a traditional compact cluster.
- SHAP and PDP explain the surrogate classifier rather than DBSCAN directly.
- Feature importance and PDP relationships are associative, not causal.
- Online Shoppers results are based on session-level data rather than identified individual customers.

## Author

Farhan Ahmad

Internship Project: Advanced Unsupervised Learning, Clustering and Model Interpretation
