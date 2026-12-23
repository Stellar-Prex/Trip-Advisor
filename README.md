<h1 align="center">Team Analytics Avengers</h1>

# Anomaly Detection in TripAdvisor Review Data Using Isolation Forest

Unsupervised anomaly detection on TripAdvisor user review profiles (`tripadvisor_reviews.csv`) using **Isolation Forest** (`scikit-learn`) to surface unusual, extreme, or inconsistent rating behavior across attraction categories.

## Problem & Motivation

User-generated review platforms are vulnerable to spam accounts, fake reviews, extreme rating bias, and data-entry errors. Because labeled anomalies are rarely available, **Isolation Forest** learns normal user behavior directly from unlabeled data and isolates outliers in fewer random tree splits (*"few and different"*).

### Practical Use Cases
- **Fake Review & Spam Detection**: Flagging coordinated or automated accounts with abnormal rating distributions.
- **Bias & Outlier Profiling**: Identifying hyper-critical or overly generous reviewers skewing venue scores.
- **Niche Preference Discovery**: Surfacing users with specialized travel interests for targeted curation.
- **Data Quality Assurance**: Catching corrupted or inconsistent rating aggregations.

## Dataset

`tripadvisor_reviews.csv` contains **980 users** across **5 columns** with **0 missing values** and **0 duplicates**:

| Column | Description | Range | Mean |
| :--- | :--- | :---: | :---: |
| `user_id` | Unique user identifier | `User 1` – `User 980` | — |
| `avg_museum_rating` | Average rating for museums | 1.34 – 4.22 | 1.89 |
| `avg_park_rating` | Average rating for parks | 1.00 – 4.64 | 2.35 |
| `avg_restaurant_rating` | Average rating for restaurants | 1.13 – 4.62 | 2.01 |
| `avg_nightlife_rating` | Average rating for nightlife venues | 1.15 – 4.44 | 1.53 |

## Methodology

1. **Exploratory Data Analysis (EDA)**: Inspected summary statistics, rating distributions, boxplots, and pairwise correlations.
2. **Preprocessing**: Selected the 4 numerical rating features and standardized them with `StandardScaler`.
3. **Isolation Forest & Contamination Tuning**: Evaluated `IsolationForest(n_estimators=200, random_state=42)` across `contamination` ∈ `{0.01, 0.03, 0.05}`:
   - `0.01` → `10` anomalies (`1.02%`)
   - `0.03` → `30` anomalies (`3.06%`)
   - `0.05` → `49` anomalies (`5.00%`)
4. **Anomaly Profiling & PCA Visualization**: Ranked outliers by `-decision_function` anomaly score and projected the 4D feature space into **2D** (`57.74%` variance) and **3D** (`81.69%` variance) via `PCA`.

## Results (`contamination=0.05`)

### Normal vs. Anomaly Mean Ratings

| Group | Count | Museum | Park | Restaurant | Nightlife | Mean Anomaly Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 931 (95.0%) | 1.867 | 2.340 | 2.008 | 1.497 | -0.130 |
| **Anomaly** | 49 (5.0%) | 2.384 | 2.602 | 2.120 | 2.203 | 0.052 |

### Top Flagged Anomalous Users

| User | Museum | Park | Restaurant | Nightlife | Anomaly Score | Pattern |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **User 667** | 2.95 | 2.52 | 2.94 | **4.44** | 0.1708 | Dataset-max nightlife + elevated overall |
| **User 248** | 2.50 | 2.96 | 3.08 | 3.73 | 0.1490 | Consistently high across all 4 categories |
| **User 729** | 1.86 | 3.96 | 1.21 | 2.98 | 0.1170 | High park/nightlife, low restaurant |
| **User 602** | 2.15 | 1.80 | 1.26 | **4.10** | 0.1143 | Extreme nightlife, low restaurant |
| **User 916** | 1.70 | 2.80 | **4.62** | 2.37 | 0.0989 | Dataset-max restaurant + elevated nightlife |
| **User 323** | **4.22** | 2.84 | 1.22 | 1.53 | 0.0753 | Dataset-max museum, low restaurant |

## Tech Stack & Quickstart

- **Tech Stack**: Python, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (`IsolationForest`, `StandardScaler`, `PCA`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook tripadvisor_anomaly_detection.ipynb
```
