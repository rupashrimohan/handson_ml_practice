# Hands-On Machine Learning — Applied Practice

End-to-end ML implementations, dataset extensions, and model diagnostics inspired by Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.

**Tech Stack:** Python • Scikit-Learn • Pandas • NumPy • Matplotlib

## Chapters & Experiments

| Chapter | Focus Area | Key Algorithms & Concepts | Folder |
| :--- | :--- | :--- | :--- |
| **01** | **The Machine Learning Landscape** | `LinearRegression` vs. `KNeighborsRegressor`, model-based vs. instance-based generalization | [`chapter_01_ml_fundamentals/`](./chapter_01_ml_fundamentals) |
| **02** | **End-to-End ML Project** *(In progress)* | Stratified split, EDA, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `np.log`, `rbf_kernel`, `TransformedTargetRegressor` | [`chapter_02_end_to_end_ml/`](./chapter_02_end_to_end_ml) |

<details>
<summary><strong>Preview Featured Visuals (Chapter 1)</strong></summary>
<br>

| Life Satisfaction (`GDP = 37,655.2`) | Diabetes Progression (`BMI = 28.5`) |
| :---: | :---: |
| ![Life Satisfaction Prediction](chapter_01_ml_fundamentals/assets/life_sat_prediction.png) | ![Diabetes BMI Prediction](chapter_01_ml_fundamentals/assets/diabetes_bmi_prediction.png) |

</details>

<details>
<summary><strong>Preview Featured Visuals (Chapter 2)</strong></summary>
<br>

| California Housing Prices & Population Density |
| :---: |
| ![California Housing Geographical Scatter Plot](chapter_02_end_to_end_ml/images/training_set_plot.png) |

</details>

## Setup

```bash
git clone https://github.com/rupashrimohan/handson_ml_practice.git
cd handson_ml_practice
python -m venv .venv 
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```