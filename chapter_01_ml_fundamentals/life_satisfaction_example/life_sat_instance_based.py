import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

# download and prepare the data
root = "https://raw.githubusercontent.com/ageron/data/main/"
lifesat_data = pd.read_csv(root + "lifesat/lifesat.csv")
X = lifesat_data[["GDP per capita (USD)"]].to_numpy()
y = lifesat_data[["Life satisfaction"]].to_numpy()
# print(x) # To print the values

# Select a linear model
model = KNeighborsRegressor(n_neighbors=3)

# Train the model
model.fit(X, y)

# Make a prediction for Cyprus
X_new = [[37_655.2]]  # Cyprus GDP
print(model.predict(X_new))
# output [[6.33333333]]
