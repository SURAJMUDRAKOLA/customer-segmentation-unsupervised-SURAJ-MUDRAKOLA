# AI-Driven Customer Intelligence System for Strategic Business Decision Making

## Overview
This project develops a complete end-to-end customer segmentation system using unsupervised learning on a large-scale real-world banking transactions dataset.

The objective is to identify hidden customer segments without predefined labels and transform those segments into actionable business intelligence for marketing optimization, customer retention, and revenue growth.

---

## Problem Statement
Organizations often collect large volumes of customer transaction data but lack explicit labels indicating customer value, churn risk, or engagement level.

This creates a critical gap in decision-making:
- No clear identification of premium customers
- No visibility into dormant or at-risk users
- No segment-specific marketing or retention strategies

This project addresses this gap by using unsupervised learning to discover natural customer groupings directly from behavioral and financial data.

---

## Dataset Description
- **Source:** Real-world banking transactions dataset in `data/raw/bank_transactions.csv`
- **Raw Records:** `1,048,567` transaction rows
- **Processed Output:** `838,462` customer-level records
- **Core Fields:** Customer ID, DOB, Gender, Location, Account Balance, Transaction Date, Transaction Time, Transaction Amount

### Feature Engineering
The raw transaction data is transformed into a customer-level analytical feature space designed for segmentation.

#### RFM Features
- `Recency`: Days since last transaction
- `Frequency`: Number of transactions
- `Monetary`: Total customer spend

#### Behavioral Features
- `TenureDays`: Active lifecycle duration
- `FrequencyPerActiveDay`: Activity intensity
- `PreferredTransactionHour`: Time-based behavior
- `WeekendTransactionRatio`: Usage pattern across weekdays and weekends

#### Financial Features
- `AvgTransactionValue`: Average transaction amount
- `TransactionAmountStd`: Variability in spending
- `AvgAccountBalance`: Financial strength indicator
- `Spend_to_Balance_Ratio`: Spending intensity relative to balance

#### Customer Profile Features
- `Age`: Derived from date of birth
- Encoded gender variables

> **Key Insight:**  
> Approximately `83.76%` of customers have only one observed transaction, making recency, monetary value, account balance, and derived activity features more important than repeat-frequency variation for segmentation.

---

## Algorithms Used
The project compares multiple clustering approaches to ensure robustness and business interpretability.

- **K-Means Clustering**: Scalable and production-ready
- **DBSCAN**: Density-based clustering with noise detection
- **Hierarchical Clustering**: Strong structural discovery on sampled data
- **Gaussian Mixture Model (GMM)**: Probabilistic clustering with soft boundaries

---

## Model Evaluation & Selection
Cluster quality is evaluated using:

- **Elbow Method**: Determines the practical cluster count
- **Silhouette Score**: Measures cluster cohesion and separation
- **Davies-Bouldin Index**: Evaluates cluster similarity

### Key Findings
- Optimal number of clusters: **K = 4**
- Best validation score on sampled data: **Hierarchical Clustering**
- Final deployment model: **K-Means**

### Why K-Means?
- Scales efficiently to **838K+ customers**
- Produces clean and interpretable business segments
- Achieves near-best performance compared to alternatives

Other models were not selected for final deployment:
- **DBSCAN**: Produced too many clusters and noise points, reducing business usability
- **GMM**: Produced more overlapping clusters, reducing interpretability

---

## Project Structure
```text
customer-segmentation-unsupervised/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   |-- 01_data_preprocessing.ipynb
|   |-- 02_eda.ipynb
|   |-- 03_feature_engineering.ipynb
|   |-- 04_clustering_models.ipynb
|   |-- 05_model_comparison.ipynb
|   `-- 06_visualization.ipynb
|-- src/
|   |-- data_check.py
|   |-- data_preprocessing.py
|   |-- eda.py
|   |-- evaluation.py
|   |-- feature_engineering.py
|   |-- prepare_data.py
|   |-- reporting.py
|   |-- utils.py
|   `-- clustering/
|       |-- kmeans.py
|       |-- hierarchical.py
|       |-- dbscan.py
|       `-- gmm.py
|-- results/
|   |-- cluster_plots/
|   |-- metrics/
|   `-- pca_outputs/
|-- reports/
|   |-- final_report.pdf
|   `-- presentation.pptx
|-- requirements.txt
|-- README.md
`-- main.py
```

---

## How to Run
Use **Python 3.13.x** for this project. The pinned dependencies in `requirements.txt` are validated against Python 3.13, and your current error is caused by using a Python 3.14 virtual environment.

```bash
pip install -r requirements.txt
python main.py
```

---

## Pipeline Execution (`main.py`)
Running `python main.py` performs the complete workflow:

- Loads and validates the raw dataset
- Cleans missing and invalid values
- Builds customer-level engineered features
- Saves `data/processed/customer_features.csv`
- Performs EDA and generates plots in `results/cluster_plots/`
- Evaluates optimal cluster count using Elbow, Silhouette, and Davies-Bouldin metrics
- Trains K-Means, Hierarchical, DBSCAN, and GMM models
- Compares clustering performance in `results/metrics/model_comparison.csv`
- Generates PCA visualizations in `results/pca_outputs/`
- Writes final segmentation outputs, cluster profiles, and business recommendations

---

## Key Results
### Summary
- **Number of clusters found:** `4`
- **Best algorithm for final deployment:** **K-Means**
- **Best validation score on sampled comparison data:** **Hierarchical Clustering**

### Final Segmentation (`K = 4`)
- **Dormant / At-Risk Customers**: High recency, low activity, weak commercial contribution
- **Premium Customers**: High spend, high balance, strongest revenue contribution
- **Mid-Value Occasional Customers**: Moderate value and moderate engagement
- **Recently Active Everyday Customers**: High recent engagement but low spend per customer

### Business Insights
- Highest revenue segment: **Premium Customers** (`~2833` average monetary value)
- Likely churn-risk segment: **Dormant / At-Risk Customers**
- Premium marketing target: **Premium Customers**
- Upsell opportunity: **Mid-Value Occasional Customers**
- Growth opportunity: **Recently Active Everyday Customers**

### Key Output Files
- `results/metrics/final_clustered_customers.csv`
- `results/metrics/cluster_profiles.csv`
- `results/metrics/business_recommendations.txt`
- `results/metrics/run_summary.json`

---

## Business Impact
This segmentation framework enables:

- Targeted marketing instead of broad mass campaigns
- Earlier identification of customer disengagement risk
- Better allocation of retention and relationship-management effort
- More data-driven customer strategy and prioritization

---

## Submission Deliverables
- Final report: `reports/final_report.pdf`
- Presentation: `reports/presentation.pptx`
- Executed notebooks with outputs
- Reproducible code pipeline through `main.py`

---

## Sample Visualizations
![Elbow Plot](results/metrics/elbow_plot.png)
![KMeans PCA](results/pca_outputs/kmeans_pca.png)
![Correlation Heatmap](results/cluster_plots/multivar_correlation_heatmap.png)

---

## GitHub Submission Note
- The repository is prepared for GitHub upload under the normal `100 MB` per-file size limit.
- The processed dataset and final clustered output are stored as plain editable CSV files with controlled float precision.
- Running `python main.py` regenerates the processed data, metrics, PCA outputs, and business artifacts if needed.
