import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.widgets import Slider
from data_loader import load_data

ROOT = Path(__file__).resolve().parents[1]

x, y = load_data()

for optimizer in ["gd", "sgd"]:

    folder = ROOT / "results" / f"{optimizer}_3features_lr001"

    with np.load(folder / "epoch_curves.npz") as data:
        epochs = data["epochs"]
        x_curve = data["x"]
        predictions = data["predictions"]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(bottom=0.22)

    ax.scatter(x, y, s=20, label="Original data")

    line, = ax.plot(
        x_curve,
        predictions[0],
        color="red",
        label="Fitting curve"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"{optimizer.upper()} - Epoch 1")
    ax.set_ylim(
        min(y.min(), predictions.min()) - 1,
        max(y.max(), predictions.max()) + 1
    )
    ax.legend()
    ax.grid(alpha=0.3)

    slider_ax = fig.add_axes([0.15, 0.08, 0.7, 0.04])

    slider = Slider(
        slider_ax,
        "Epoch",
        1,
        len(epochs),
        valinit=1,
        valstep=1
    )

    def update(value):
        index = int(value) - 1
        line.set_ydata(predictions[index])
        ax.set_title(
            f"{optimizer.upper()} - Epoch {int(value)}"
        )
        fig.canvas.draw_idle()

    slider.on_changed(update)

    plt.show()
    plt.close(fig)

print("EPOCH VISUALIZATION COMPLETE")
