import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from pathlib import Path

# Load the data
# load_diabetes is a built-in dataset of Scikit Learn Package
diabetes_data = load_diabetes(as_frame=True, scaled=False).frame
# print(diabetes_data)
X = diabetes_data[["bmi"]].to_numpy()
y = diabetes_data[["target"]].to_numpy()

# select a model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Make predictions on new data
X_new_bmi = [[28.5]]
y_pred = model.predict(X_new_bmi)
print(y_pred)
# output [[173.87077773]]

# Visualize the data
BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_PATH = BASE_DIR / "assets"
plt.scatter(X, y, color="steelblue", alpha=0.6, label="Training BMI Data")
plt.scatter(
    X_new_bmi,
    y_pred,
    color="crimson",
    s=120,
    edgecolor="black",
    zorder=5,
    label=f"Prediction (BMI=28.5)",
)
plt.xlabel("Body Mass Index (BMI)")
plt.ylabel("Disease Progression (1 Year)")
plt.grid(True)
plt.legend(loc="upper left")
plt.savefig(IMAGE_PATH / "diabetes_bmi_prediction.png", dpi=150, bbox_inches="tight")
plt.show()
