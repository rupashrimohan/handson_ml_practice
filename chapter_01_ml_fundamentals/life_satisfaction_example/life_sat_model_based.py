import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from pathlib import Path

# download and prepare the data
root = "https://raw.githubusercontent.com/ageron/data/main/"
lifesat_data = pd.read_csv(root + "lifesat/lifesat.csv")
X = lifesat_data[["GDP per capita (USD)"]].to_numpy()
y = lifesat_data[["Life satisfaction"]].to_numpy()
# print(x) # To print the values

# Select a linear model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Make a prediction for Cyprus
X_new = [[37_655.2]]  # Cyprus GDP
y_pred = model.predict(X_new)
print(y_pred)
# output [[6.30165767]]


# visualize using matplotlib
BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_PATH = BASE_DIR / "assets"
plt.scatter(X, y, color="green", alpha=0.6, label="Training GDP Data")
plt.scatter(
    X_new,
    y_pred,
    color="pink",
    s=120,
    edgecolor="black",
    zorder=5,
    label=f"Prediction (Cyprus GDP=37,655.2)",
)
plt.xlabel("GDP per capita (USD)")
plt.ylabel("Life satisfaction")
plt.grid(True)
plt.legend(loc="upper left")
plt.savefig(IMAGE_PATH / "life_sat_prediction.png", dpi=150, bbox_inches="tight")
plt.show()
