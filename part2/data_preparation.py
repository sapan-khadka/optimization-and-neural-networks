import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data():

    dataset = load_breast_cancer()

    X = dataset.data

    # Malignant = 1, Benign = 0
    y = 1 - dataset.target

    # Separate training data from remaining data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Divide remaining data into validation and test sets
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # Fit the scaler using training data only
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler
    )


if __name__ == "__main__":

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler
    ) = prepare_data()

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    print("Training classes:", np.bincount(y_train))
    print("Validation classes:", np.bincount(y_val))
    print("Testing classes:", np.bincount(y_test))

    assert len(X_train) + len(X_val) + len(X_test) == 569
    assert np.allclose(X_train.mean(axis=0), 0)

    print("DATA PREPARATION PASSED")
