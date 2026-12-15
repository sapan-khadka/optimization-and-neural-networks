# Optimization and Neural Networks

A practical machine learning project exploring
gradient-based optimization, polynomial regression,
and neural network classification.

## Overview

This project consists of two experimental studies:

- Comparative analysis of Gradient Descent and
  Stochastic Gradient Descent for polynomial regression.
- Binary classification using a TensorFlow neural network
  and the Wisconsin Diagnostic Breast Cancer dataset.

## Key Results

| Experiment | Result |
|---|---:|
| Polynomial experiments | 18 |
| Baseline GD final MSE | 19.7218 |
| Baseline SGD final MSE | 19.7554 |
| Best polynomial training MSE | 0.753197 |
| Final MSE of best configuration | 0.753598 |
| Neural network accuracy | 98.84% |
| Precision | 100% |
| Recall | 96.88% |
| F1-score | 98.41% |
| ROC-AUC | 0.9977 |

## Part 1: Gradient-Based Optimization

Implemented Gradient Descent and Stochastic Gradient
Descent using NumPy.

Experimental configurations:

- Polynomial coefficients: 3, 4, and 5
- Learning rates: 0.001, 0.005, and 0.01
- Training epochs: 1,000
- Total experiments: 18

The baseline experiments record model weights, loss,
and predicted fitting curves at every epoch.

### Gradient Descent

![GD fitting curve](results/gd_3features_lr001/fitting_curve.png)

### Stochastic Gradient Descent

![SGD fitting curve](results/sgd_3features_lr001/fitting_curve.png)

The best configuration used SGD with five polynomial
coefficients and a learning rate of 0.005.

The optimizers were compared using equal epoch counts,
not equal numbers of parameter updates.

## Part 2: Neural Network Classification

A feedforward neural network was developed using
TensorFlow and Keras.

### Dataset

- Wisconsin Diagnostic Breast Cancer dataset
- 569 samples
- 30 numerical input features
- Binary classification: benign or malignant
- Class distribution: 357 benign and 212 malignant samples
- Training set: 398 samples
- Validation set: 85 samples
- Test set: 86 samples
- Feature scaling fitted exclusively on training data

### Architecture

    Input: 30 features
            |
    Dense: 32 neurons (ReLU)
            |
    Dense: 16 neurons (ReLU)
            |
    Output: 1 neuron (Sigmoid)

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Binary cross-entropy
- Batch size: 16
- Epochs: 100
- Trainable parameters: 1,537

### Confusion Matrix

![Confusion matrix](results/neural_network/confusion_matrix.png)

### Training and Validation Loss

![Loss history](results/neural_network/loss_history.png)

### ROC Curve

![ROC curve](results/neural_network/roc_curve.png)

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow
- Keras

## Testing and Continuous Integration

The project includes 17 automated tests:

- 8 tests for gradient-based optimization.
- 9 tests for dataset preparation and preprocessing.

Run the automated tests locally:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

GitHub Actions verifies dependency compatibility, automated tests, all 18 optimization experiments, and dataset preparation on Ubuntu with Python 3.14.

## Installation

Clone the repository and create a virtual environment:

    git clone https://github.com/sapan-khadka/optimization-and-neural-networks.git
    cd optimization-and-neural-networks
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## Running the Experiments

### Polynomial Regression

    python part1/data_loader.py
    python part1/gradient_descent.py
    python part1/stochastic_gradient_descent.py
    python part1/experiments.py

### Interactive Epoch Visualization (macOS)

    MPLBACKEND=MacOSX python part1/visualize_epochs.py

### Neural Network

    python part2/data_preparation.py
    python part2/neural_network.py
    python part2/evaluate_model.py

Train the neural network before running its evaluation.
Generated model and scaler files are excluded from Git.

## Limitations

- The optimizers were compared using unequal update counts.
- Polynomial fitting was evaluated on the training dataset.
- The neural network exhibited signs of overfitting. Validation loss reached its minimum near epoch 11 and subsequently increased while training loss decreased.
- Evaluation used a relatively small held-out test set.
- No external clinical validation was performed.

## Reproducibility

The original experiments were reproduced in an isolated workspace using the pinned Python dependencies. The recorded optimization results and neural network evaluation metrics matched the historical results to the checked numerical precision.

The automated test suite covers optimization and data preparation. Neural network training and evaluation were verified separately through full experimental execution.

## Future Improvements

- Early stopping and regularization
- Equal-budget optimizer comparisons
- Cross-validation
- Additional datasets
- Hyperparameter optimization

## Academic and AI Assistance Disclosure

Originally developed as an undergraduate academic project
for Advanced Artificial Intelligence.

AI assistance was used for implementation guidance,
code generation, debugging, documentation, and presentation
preparation.

The breast cancer classifier is intended exclusively for
educational and experimental purposes. It is not a
clinically validated diagnostic system.

## Dataset Attribution

The neural network experiments use the Wisconsin Diagnostic
Breast Cancer dataset, accessed through scikit-learn.

Original dataset creators: William H. Wolberg,
W. Nick Street, and Olvi L. Mangasarian.

References:

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [Scikit-learn dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

## License

Original project code and documentation are licensed under
the [MIT License](LICENSE).

Third-party datasets retain their respective ownership
and applicable licensing terms. Permission to redistribute
the Part 1 experimental dataset was confirmed with the
course instructor.

## Author

Sapan Khadka
