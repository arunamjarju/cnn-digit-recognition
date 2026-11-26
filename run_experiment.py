"""Train and compare a NumPy CNN and logistic regression on handwritten digits."""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

def forward(images, weights):
    filters, filter_bias, classifier, class_bias = weights
    patches = sliding_window_view(images, (3, 3), axis=(1, 2))
    activations = np.einsum("nhwij,fij->nhwf", patches, filters) + filter_bias
    n, _, _, f = activations.shape
    pooled = np.maximum(activations, 0).reshape(n, 3, 2, 3, 2, f)
    features = pooled.mean(axis=(2, 4)).reshape(n, -1)
    scores = features @ classifier + class_bias
    return scores, patches, activations, features


def update(images, labels, weights, learning_rate):
    scores, patches, activations, features = forward(images, weights)
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    loss = -np.log(probabilities[rows, labels]).mean()
    probabilities[rows, labels] -= 1
    score_grad = probabilities / len(labels)

    classifier_grad = features.T @ score_grad
    feature_grad = (score_grad @ weights[2].T).reshape(len(labels), 3, 3, -1)
    activation_grad = feature_grad.repeat(2, axis=1).repeat(2, axis=2) / 4
    activation_grad *= activations > 0
    filter_grad = np.einsum("nhwij,nhwf->fij", patches, activation_grad)
    gradients = (
        filter_grad, activation_grad.sum(axis=(0, 1, 2)),
        classifier_grad, score_grad.sum(axis=0)
    )
    for parameter, gradient in zip(weights, gradients):
        parameter -= learning_rate * gradient
    return loss


def train(train_x, train_y, val_x, val_y, num_filters, epochs, seed):
    rng = np.random.default_rng(seed)
    weights = [
        rng.normal(0, np.sqrt(2 / 9), (num_filters, 3, 3)),
        np.zeros(num_filters),
        rng.normal(0, 0.1, (num_filters * 9, 10)),
        np.zeros(10),
    ]
    history = []
    best_accuracy = -1
    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(train_y))
        for start in range(0, len(indices), 32):
            batch = indices[start:start + 32]
            update(train_x[batch], train_y[batch], weights, learning_rate=0.08)
        accuracy = accuracy_score(val_y, forward(val_x, weights)[0].argmax(axis=1))
        history.append(accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_weights = [parameter.copy() for parameter in weights]
    return best_weights, best_epoch, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filters", type=int, nargs="+", default=[6, 12, 24])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("my-results"))
    args = parser.parse_args()
    if args.epochs < 1 or min(args.filters) < 1:
        parser.error("Epochs and filter counts must be positive.")
    plt.switch_backend("Agg")

    seed = 42
    digits = load_digits()
    images = digits.images / 16.0
    labels = digits.target
    trainval_x, test_x, trainval_y, test_y = train_test_split(
        images, labels, test_size=0.20, stratify=labels, random_state=seed
    )
    train_x, val_x, train_y, val_y = train_test_split(
        trainval_x, trainval_y, test_size=0.25, stratify=trainval_y, random_state=seed
    )
    args.output.mkdir(parents=True, exist_ok=True)
    trials = []
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    best_score = -1
    for count in dict.fromkeys(args.filters):
        weights, epoch, history = train(train_x, train_y, val_x, val_y, count, args.epochs, seed)
        score = history[epoch - 1]
        trials.append(dict(filters=count, best_epoch=epoch, validation_accuracy=score))
        ax.plot(range(1, len(history) + 1), history, label=f"{count} filters")
        if score > best_score:
            best_score = score
            best_weights = weights
            selected_filters = count
    ax.set(title="CNN validation accuracy by filter count", xlabel="Epoch", ylabel="Accuracy")
    ax.legend()
    fig.savefig(args.output / "validation.png", dpi=150)
    plt.close(fig)

    baseline = LogisticRegression(max_iter=1000).fit(train_x.reshape(len(train_x), -1), train_y)
    baseline_pred = baseline.predict(test_x.reshape(len(test_x), -1))
    cnn_pred = forward(test_x, best_weights)[0].argmax(axis=1)
    fig, ax = plt.subplots(figsize=(6.5, 6), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(test_y, cnn_pred, cmap="Blues", ax=ax)
    ax.set_title(f"Held-out test set | CNN with {selected_filters} filters")
    fig.savefig(args.output / "confusion-matrix.png", dpi=150)
    plt.close(fig)

    mistakes = np.flatnonzero(cnn_pred != test_y)
    if mistakes.size:
        fig, axes = plt.subplots(1, min(6, mistakes.size), figsize=(10, 2), squeeze=False,
                                 layout="constrained")
        for ax, i in zip(axes.ravel(), mistakes):
            ax.imshow(test_x[i], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"True {test_y[i]} | Pred {cnn_pred[i]}")
            ax.axis("off")
        fig.savefig(args.output / "misclassified.png", dpi=150)
        plt.close(fig)

    results = {
        "seed": seed,
        "epochs_per_trial": args.epochs,
        "split_sizes": dict(train=len(train_y), validation=len(val_y), test=len(test_y)),
        "trials": trials,
        "selected_filters": selected_filters,
        "test_accuracy": {
            "logistic_regression": accuracy_score(test_y, baseline_pred),
            "cnn": accuracy_score(test_y, cnn_pred),
        },
        "cnn_test_errors": int(mistakes.size),
    }
    report = json.dumps(results, indent=2)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
