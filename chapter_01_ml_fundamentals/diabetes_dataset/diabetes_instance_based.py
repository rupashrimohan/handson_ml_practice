import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.neighbors import KNeighborsRegressor
import pandas as pd

# Extract the dataset
diabetes_data = load_diabetes(as_frame=True, scaled=False).frame
X = diabetes_data[["bmi"]].to_numpy()
y = diabetes_data[["target"]].to_numpy()

# selected the instance model k-regressor
model = KNeighborsRegressor(n_neighbors=40)

# n-neighbors is the hyperparameter set before training the algorithm

# Train the model
model.fit(X, y)

# Make predictions on new data
X_new_bmi = [[28.5]]
y_pred = model.predict(X_new_bmi)
print(y_pred)
# output [[198.6]]
