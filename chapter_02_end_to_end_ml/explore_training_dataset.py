import matplotlib.pyplot as plt
from split_dataset import get_stratified_split
from fetch_data import save_fig

strat_train_set, strat_test_set = get_stratified_split()
housing = strat_train_set.copy()
# print(housing["population"].head())
# print(housing.info())

housing.plot(
    kind="scatter",
    x="longitude",
    y="latitude",
    grid=True,
    s=housing["population"] / 100,
    label="population",
    c="median_house_value",
    cmap="jet",
    colorbar=True,
    legend=True,
    sharex=False,
    figsize=(10, 7),
)
save_fig("training_set_plot")
plt.show()
# Find Correlation Coefficient between attributes
corr_matrix = housing.corr(numeric_only=True)
# Comparing correlation coefficient of median_house_value and other attributes
print("\nCorrelations ratios")
print(corr_matrix["median_house_value"].sort_values(ascending=False))

# Experiment with attribute combinations
housing["rooms_per_house"] = housing["total_rooms"] / housing["households"]
housing["bedrooms_ratio"] = housing["total_bedrooms"] / housing["total_rooms"]
housing["people_per_house"] = housing["population"] / housing["households"]

corr_matrix = housing.corr(numeric_only=True)
print("\nCorrelations with engineered ratios")
print(corr_matrix["median_house_value"].sort_values(ascending=False))
