# Handwritten Digit Recognition with a CNN

**Dr. Aruna M. Jarju · Machine Learning Portfolio**

Can a small convolutional neural network (CNN) outperform logistic regression on low-resolution handwritten digits? I compare the two models using the same data split and use the CNN’s errors to identify where it struggles.

## Results

| Model | Correct on held-out test set | Accuracy |
| --- | ---: | ---: |
| Logistic regression | 344 / 360 | **95.56%** |
| NumPy CNN, 12 filters | 338 / 360 | 93.89% |

Logistic regression correctly classified six more test images in this run. This experiment uses one stratified split of a small benchmark, so it does not establish which model would perform better on other handwriting datasets.

I trained CNNs with 6, 12 and 24 filters and selected a checkpoint using validation accuracy. The 12- and 24-filter models tied at 95.83% validation accuracy. The script selected the first of the tied configurations in the default sweep. It evaluated only the selected CNN and the baseline on the test split.

![Confusion matrix comparing true and predicted digits for the selected CNN](results/confusion-matrix.png)

[Validation curves](results/validation.png) · [Examples of misclassified digits](results/misclassified.png) · [Machine-readable metrics](results/metrics.json)

## Reproduce the experiment

Use Python 3.12. The 1,797 images come from scikit-learn’s bundled Digits dataset, so there is no separate dataset download. After installing the packages, training runs locally on a CPU.

```shell
python -m pip install -r requirements.txt
python run_experiment.py
```

The script writes fresh outputs to `my-results/`. The checked-in outputs in `results/` document the reference run.

| File | What it shows |
| --- | --- |
| [Experiment script](run_experiment.py) | Trainable 3 × 3 filters, ReLU, average pooling, backpropagation in NumPy and held-out evaluation |
| [Walkthrough notebook](Dr_Jarju_CNN_Digit_Recognition.ipynb) | The original single-model experiment with sample images, training and error analysis |
| [Hands-on demo guide](HANDS_ON.md) | A reproducible walkthrough and a short demo for an employer interview |

The demo uses 8 × 8 benchmark images with known labels. Accuracy here does not measure how the model would perform on scanned forms, photographs or unfamiliar handwriting.
