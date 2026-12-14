from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def load_data():
    data = np.loadtxt(
        ROOT / "data/Part1_x_y_Values.txt",
        skiprows=1
    )
    return data[:, 0], data[:, 1]

def scale_x(x):
    return (x - 5.0) / 5.0

def create_features(x, n_features=3):
    z = scale_x(x)
    return np.vander(z, N=n_features)

if __name__ == "__main__":
    x, y = load_data()
    features = create_features(x)

    print("Data points:", len(x))
    print("Feature matrix shape:", features.shape)
    print("First five feature rows:")
    print(features[:5])
    print("DATA LOADER PASSED")
