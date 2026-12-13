# Chapter 1: The Machine Learning Landscape

Compares **model-based learning** (`LinearRegression`) and **instance-based learning** (`KNeighborsRegressor`) across two tabular regression tasks, highlighting unseen query predictions directly on the training scatter plots.

## Experiments & Results

| Dataset | Feature (`X`) $\rightarrow$ Target (`y`) | Query (`X_new`) | Model-Based (`LinearRegression`) | Instance-Based (`KNeighborsRegressor`) | Scripts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OECD / IMF Life Satisfaction** (`lifesat.csv`) | GDP per capita (USD) $\rightarrow$ Life satisfaction | Cyprus (`37,655.2`) | `6.30` | `6.33` (`n_neighbors=3`) | `life_sat_model_based.py`<br>`life_sat_instance_based.py` |
| **Scikit-Learn Diabetes** (`load_diabetes`, unscaled) | Body Mass Index (`bmi`) $\rightarrow$ 1-year progression | Patient (`28.5`) | `173.87` | `198.60` (`n_neighbors=40`) | `diabetes_model_based.py`<br>`diabetes_instance_based.py` |

## Prediction Visuals

| Life Satisfaction (`Cyprus GDP = 37,655.2`) | Diabetes Progression (`BMI = 28.5`) |
| :---: | :---: |
| ![Life Satisfaction Prediction](assets/life_sat_prediction.png) | ![Diabetes BMI Prediction](assets/diabetes_bmi_prediction.png) |

## Key Takeaways

* **Generalization Paradigms:** `LinearRegression` fits global slope and intercept parameters across all samples, whereas `KNeighborsRegressor` memorizes the training set and averages the $k$ nearest observations at prediction time.
* **Hyperparameter Tuning (`k`):** Because the clinical diabetes target exhibits high vertical variance at a single BMI, increasing `n_neighbors` to `40` smooths local noise and brings the *k*-NN estimate (`198.60`) closer to the global linear trend (`173.87`).