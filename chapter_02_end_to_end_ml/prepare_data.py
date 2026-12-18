from split_dataset import get_stratified_split
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OrdinalEncoder,
    OneHotEncoder,
    MinMaxScaler,
    StandardScaler,
)
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import LinearRegression
from sklearn.compose import TransformedTargetRegressor

if __name__ == "__main__":
    strat_train_set, strat_test_set = get_stratified_split()
    # TASK 1 - Fill the missing values for the Features
    # Separating Predictors (features X) from targets (labels y)
    housing = strat_train_set.drop("median_house_value", axis=1)
    housing_labels = strat_train_set["median_house_value"].copy()

    # Filter the numerical attributes on housing dataset
    housing_num = housing.select_dtypes(include=[np.number])

    # Filling the missing values in the Features
    imputer = SimpleImputer(strategy="median")

    # Compute the median of every numerical column attribute
    imputer.fit(housing_num)
    # print(imputer.statistics_)
    # imputer computes the median values and stores them in statistics_ variable
    # [-118.51     34.26     29.     2125.      434.     1167.      408. 3.5385]

    # Transform the training set by fill the missing data with the calculated median values
    X = imputer.transform(housing_num)
    # To inspect the transformed Feature data - convert into DataFrame
    housing_tr = pd.DataFrame(X, columns=housing_num.columns, index=housing_num.index)
    print(housing_tr)

    # TASK 2 - Convert the text categorical attribute to numerical attribute
    housing_cat = housing[["ocean_proximity"]]
    # print(housing_cat.head(8))

    # For demo purpose only
    # ordinal_encoder = OrdinalEncoder()
    # housing_cat_encoded = ordinal_encoder.fit_transform(housing_cat)
    # print(housing_cat_encoded[:8])
    # # Print the list of Categories using the instance variable categories_
    # print(ordinal_encoder.categories_)

    # Use OneHotEncoder to categorize and convert the attribute to numbers
    # Returns Sparse Matrix and converting to avoid category comparison mistmatch
    cat_encoder = OneHotEncoder()
    housing_cat_1hot = cat_encoder.fit_transform(housing_cat)
    # To visualize
    print(cat_encoder.categories_)
    #  we can print it in array
    print(housing_cat_1hot[:8].toarray())

    # TASK 3 - Feature Scaling and Transformation
    # 3.1 Min-Max scaling - For demo puprose because it is sensitive to outliers
    min_max_scaler = MinMaxScaler(feature_range=(-1, 1))
    housing_num_min_max_scaled = min_max_scaler.fit_transform(housing_tr)
    housing_num_min_max_scaled_df = pd.DataFrame(
        housing_num_min_max_scaled, columns=housing_num.columns, index=housing_num.index
    )
    print(housing_num_min_max_scaled_df.head(5))

    # 3.2 StandardScaling - Mean 0 and Standard Deviation 1
    standard_scaler = StandardScaler()
    housing_num_standard_scaled = standard_scaler.fit_transform(housing_tr)
    housing_num_standard_scaled_df = pd.DataFrame(
        housing_num_standard_scaled,
        columns=housing_num.columns,
        index=housing_num.index,
    )
    print(housing_num_standard_scaled_df.head(5))

    # Log transformation for right-skewed features
    population_log = np.log(housing_tr["population"])
    print(f"Population log values:\n{population_log.head(5).to_numpy()}")

    # RBF(Radial Basis Function) similarity for multimodal features
    age_rgb_35 = rbf_kernel(housing_tr[["housing_median_age"]], [[35]], gamma=0.1)
    print(f"Age similarity to 35 (first 5): {age_rgb_35[:5, 0]}")

    # Scaling and Transformation on Target values
    tt_model = TransformedTargetRegressor(
        LinearRegression(), transformer=StandardScaler()
    )
    tt_model.fit(housing[["median_income"]], housing_labels)
    some_new_data = housing[["median_income"]].iloc[:5]
    predictions = tt_model.predict(some_new_data)
    check_tt = pd.DataFrame(
        {
            "median_income": some_new_data["median_income"],
            "predictions": predictions.ravel(),
            "actual": housing_labels.loc[some_new_data.index],
        }
    )
    print(f"predictions\n{check_tt}")
