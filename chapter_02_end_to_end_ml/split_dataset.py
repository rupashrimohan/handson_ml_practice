import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fetch_data import load_housing_data
from sklearn.model_selection import train_test_split


def shuffle_and_split_data(data, test_ratio):
    """Shuffle the data set to split into training set and test set"""
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data) * test_ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices], data.iloc[test_indices]


# Testing the shuffle and split data function
# train_set, test_set = shuffle_and_split_data(housing, 0.2)
# print(f"train_set : {len(train_set)}")
# print(f"test set : {len(test_set)}")
# output
# train_set : 16512
# test set : 4128


# Stratified split
def get_stratified_split():
    housing = load_housing_data()
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    # housing["income_cat"].value_counts().sort_index().plot.bar(rot=0, grid=True)
    # plt.xlabel("Income Category")
    # plt.ylabel("Number of districts")
    # plt.show()

    strat_train_set, strat_test_set = train_test_split(
        housing, test_size=0.2, stratify=housing["income_cat"], random_state=42
    )
    # print(strat_train_set["income_cat"].value_counts())
    strat_train_set = strat_train_set.drop("income_cat", axis=1)
    strat_test_set = strat_test_set.drop("income_cat", axis=1)
    return strat_train_set, strat_test_set
    #  print(strat_train_set.info())


if __name__ == "__main__":
    strat_train_set, strat_test_set = get_stratified_split()
    print(f"Train: {len(strat_train_set)}, Test: {len(strat_test_set)}")
    # output -> Train: 16512, Test: 4128
