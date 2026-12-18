# Hands-On Machine Learning — Chapter 2: End-to-End ML Project

Practice implementation of the **California Housing** regression project from *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow.

## Project Structure

```text
chapter_02_end_to_end_ml/
├── fetch_data.py               # Downloads/extracts California housing data & saves plots
├── split_dataset.py            # Stratified train/test split based on median_income
├── explore_training_dataset.py # Geographical visualizations, correlations & feature ratios
├── prepare_data.py             # Imputation, encoding, scaling, transforms & target scaling demos
├── datasets/                   # Auto-generated locally (ignored by Git)
└── images/                     # Saved EDA histograms and scatter plots
```

## What's Implemented So Far

1. **Automated Data Fetching (`fetch_data.py`)**
   * Downloads and extracts `housing.tgz` into `datasets/` only if not already present locally.
   * Uses `Path(__file__).resolve().parent` (`BASE_DIR`) for reliable relative paths.
   * Wraps exploratory prints and histogram generation in an `if __name__ == "__main__":` main guard so `load_housing_data()` and `save_fig()` can be imported cleanly.

2. **Stratified Train/Test Split (`split_dataset.py`)**
   * Bins `median_income` into 5 discrete strata (`income_cat`) using `pd.cut()`.
   * Performs an 80/20 stratified split via `train_test_split(..., stratify=housing["income_cat"], random_state=42)`.
   * Drops the temporary `income_cat` column via clean reassignment (avoiding deprecated `inplace=True`) and exposes `get_stratified_split()`.

3. **Data Exploration & Visualization (`explore_training_dataset.py`)**
   * Works on a safe `.copy()` of `strat_train_set` to prevent data leakage or accidental mutation.
   * Plots geographical scatter maps (`longitude` vs. `latitude`) with transparency (`alpha`), population sizing, and house-value color mapping (`training_set_plot.png`).
   * Computes the Pearson correlation matrix against `median_house_value` and tests engineered feature combinations (`rooms_per_house`, `bedrooms_ratio`, `people_per_house`).

4. **Data Preparation & Transformation (`prepare_data.py`)**
   - Separates predictor features (`housing`) from target labels (`housing_labels`) and filters numerical attributes.
   - Fills missing numerical values using `SimpleImputer(strategy="median")`.
   - Encodes the categorical `ocean_proximity` column with `OneHotEncoder` (keeping an `OrdinalEncoder` example commented out for reference).
   - Demonstrates feature scaling and non-linear transforms: `MinMaxScaler(feature_range=(-1, 1))`, `StandardScaler`, log transformation (`np.log`) on `population`, and Gaussian RBF similarity (`rbf_kernel`) measuring proximity of `housing_median_age` to age `35` (`gamma=0.1`).
   - Demonstrates target scaling with `TransformedTargetRegressor` wrapping `LinearRegression` and `StandardScaler`, comparing dollar-scale predictions against actual values with index-aligned `.loc` lookups.
   - Wraps script execution and output previews in an `if __name__ == "__main__":` main guard.






## Setup & Usage

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows (PowerShell):.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the scripts:**
   ```bash
   python chapter_02_end_to_end_ml/fetch_data.py
   python chapter_02_end_to_end_ml/split_dataset.py
   python chapter_02_end_to_end_ml/explore_training_dataset.py
   python chapter_02_end_to_end_ml/prepare_data.py
   ```