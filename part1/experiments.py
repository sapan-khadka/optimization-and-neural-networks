import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from time import perf_counter

from data_loader import load_data, create_features
from gradient_descent import gradient_descent
from stochastic_gradient_descent import stochastic_gradient_descent

ROOT = Path(__file__).resolve().parents[1]

FEATURE_COUNTS = [3, 4, 5]
LEARNING_RATES = [0.001, 0.005, 0.01]
EPOCHS = 1000

optimizers = {
    "GD": gradient_descent,
    "SGD": stochastic_gradient_descent
}
x, y = load_data()
results = []

for name, optimizer in optimizers.items():
    for features, lr in product(
        FEATURE_COUNTS, LEARNING_RATES
    ):
        X = create_features(x, features)

        print(f"\n{name} | Features: {features} | LR: {lr}")

        start = perf_counter()

        weights, history = optimizer(
            X, y, learning_rate=lr, epochs=EPOCHS
        )

        elapsed = perf_counter() - start

        results.append({
            "optimizer": name,
            "features": features,
            "learning_rate": lr,
            "epochs": EPOCHS,
            "initial_mse": np.mean(y ** 2),
            "final_mse": history[-1, 1],
            "best_mse": history[:, 1].min(),
            "seconds": elapsed,
            "updates": EPOCHS if name == "GD"
                       else EPOCHS * len(y)
        })

summary = pd.DataFrame(results)

summary.to_csv(
    ROOT / "results" / "experiment_summary.csv",
    index=False
)

print("\n=== EXPERIMENT SUMMARY ===")
print(summary.to_string(index=False))

assert len(summary) == 18

print("\nALL 18 EXPERIMENTS PASSED")
