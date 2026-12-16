from pathlib import Path
import pandas as pd
import tarfile
import urllib.request
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent


# Function to fetch and load the data
def load_housing_data():
    """Load housing data from the source and save it as .csv"""
    dataset_dir = BASE_DIR / "datasets"
    tarball_path = dataset_dir / "housing.tgz"
    if not tarball_path.is_file():
        dataset_dir.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tarball_path)
        with tarfile.open(tarball_path) as housing_tarball:
            housing_tarball.extractall(path=dataset_dir)
    return pd.read_csv(dataset_dir / "housing" / "housing.csv")


# Visualize the data and Save the figure
IMAGES_PATH = BASE_DIR / "images"
IMAGES_PATH.mkdir(parents=True, exist_ok=True)


def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    """Save the figure"""
    path = IMAGES_PATH / f"{fig_id}.{fig_extension}"
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)


if __name__ == "__main__":
    housing = load_housing_data()
    print(housing.head())  # Display the first five rows of data from Pandas DataFrame
    print(housing.info())  # Display all the attributes of the housing data
    print(housing["ocean_proximity"].value_counts())  # Find categories
    print(housing.describe())  # show summary of numerical attributes
    housing.hist(bins=50, figsize=(12, 8))
    save_fig("attribute_histogram_plots")
    plt.show()
