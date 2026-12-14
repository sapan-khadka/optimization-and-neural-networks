import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from pathlib import Path
from data_preparation import prepare_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "neural_network"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Set random seed for reproducibility
tf.keras.utils.set_random_seed(42)

# Load prepared datasets
(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    scaler
) = prepare_data()

# Build the neural network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Configure the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train the neural network
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    verbose=1
)

# Evaluate using unseen test data
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

# Save training history
history_df = pd.DataFrame(history.history)
history_df.insert(
    0, "epoch", np.arange(1, len(history_df) + 1)
)

history_df.to_csv(
    OUTPUT / "training_history.csv",
    index=False
)

# Save trained model and scaler
model.save(OUTPUT / "breast_cancer_model.keras")
joblib.dump(scaler, OUTPUT / "scaler.joblib")

# Save test results
pd.DataFrame([{
    "test_loss": test_loss,
    "test_accuracy": test_accuracy
}]).to_csv(
    OUTPUT / "test_results.csv",
    index=False
)

print("\n=== NEURAL NETWORK RESULTS ===")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Total parameters:", model.count_params())
print("Test loss:", test_loss)
print(f"Test accuracy: {test_accuracy * 100:.2f}%")
print("Results saved to:", OUTPUT)

assert len(history_df) == 100
assert np.isfinite(test_loss)

print("NEURAL NETWORK TRAINING PASSED")
