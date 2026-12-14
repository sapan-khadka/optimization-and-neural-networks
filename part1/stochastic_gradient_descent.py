import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from data_loader import load_data, create_features

ROOT = Path(__file__).resolve().parents[1]


def stochastic_gradient_descent(
    X, y, learning_rate=0.01, epochs=1000, seed=42
):
    weights = np.zeros(X.shape[1])
    history = []
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):

        # Shuffle data points for each epoch
        indices = rng.permutation(len(y))

        for i in indices:
            prediction = X[i] @ weights
            error = prediction - y[i]

            # Gradient for one data point
            gradient = 2 * error * X[i]

            # Update weights immediately
            weights = weights - learning_rate * gradient

        # Calculate full dataset loss
        loss = np.mean((X @ weights - y) ** 2)

        if not np.isfinite(loss):
            raise ValueError("Training diverged")

        history.append([epoch, loss, *weights.copy()])

        if epoch == 1 or epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | MSE: {loss:.6f}")

    return weights, np.array(history)


if __name__ == "__main__":

    x, y = load_data()

    n_features = 3
    learning_rate = 0.01
    epochs = 1000

    X = create_features(x, n_features)

    output = ROOT / "results" / "sgd_3features_lr001"
    output.mkdir(parents=True, exist_ok=True)

    initial_loss = np.mean(y ** 2)

    weights, history = stochastic_gradient_descent(
        X, y, learning_rate, epochs
    )

    # Save weight history
    columns = ["epoch", "mse", "a", "b", "c"]
    df = pd.DataFrame(history, columns=columns)
    df.to_csv(output / "weight_history.csv", index=False)

    # Save fitting curves for every epoch
    x_curve = np.linspace(x.min(), x.max(), 200)
    X_curve = create_features(x_curve, n_features)

    curves = history[:, 2:] @ X_curve.T

    np.savez_compressed(
        output / "epoch_curves.npz",
        epochs=history[:, 0].astype(int),
        x=x_curve,
        predictions=curves
    )

    # Final fitting curve
    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, label="Original data", s=20)
    plt.plot(
        x_curve, X_curve @ weights,
        color="red", label="SGD fitting curve"
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Stochastic Gradient Descent - 3 Features")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "fitting_curve.png", dpi=200)
    plt.close()

    # Loss history
    plt.figure(figsize=(9, 6))
    plt.plot(history[:, 0], history[:, 1])
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("Stochastic Gradient Descent Loss History")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "loss_history.png", dpi=200)
    plt.close()

    # Weight history
    plt.figure(figsize=(9, 6))

    for i, name in enumerate(["a", "b", "c"]):
        plt.plot(
            history[:, 0], history[:, i + 2],
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Weight")
    plt.title("Stochastic Gradient Descent Weight History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "weight_history.png", dpi=200)
    plt.close()

    # Convert coefficients to original X scale
    original_weights = np.poly1d(weights)(
        np.poly1d([0.2, -1.0])
    ).c

    print("\n=== FINAL RESULTS ===")
    print("Features:", n_features)
    print("Learning rate:", learning_rate)
    print("Epochs:", epochs)
    print("Initial MSE:", initial_loss)
    print("Final MSE:", history[-1, 1])
    print("Best MSE:", history[:, 1].min())
    print("Scaled weights:", weights)
    print("Original X coefficients:", original_weights)
    print("Total updates:", epochs * len(y))
    print("Results saved to:", output)

    assert history.shape == (epochs, 5)
    assert curves.shape == (epochs, 200)
    assert history[-1, 1] < initial_loss

    print("STOCHASTIC GRADIENT DESCENT PASSED")
