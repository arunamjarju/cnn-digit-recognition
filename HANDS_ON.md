# Hands-on demo for interviews

## 1. Reproduce the reference run

Open a terminal in the project folder. On Windows, run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_experiment.py
```

Open `my-results/metrics.json`, `validation.png`, `confusion-matrix.png` and `misclassified.png`. Start with the plots that are already in [results/](results/) when you have limited demo time.

## 2. Run an experiment while screen sharing

Train two small configurations for ten epochs and save the outputs in a separate folder.

```powershell
.venv\Scripts\python.exe run_experiment.py --filters 6 12 --epochs 10 --output my-results/live-demo
```

Open the validation plot from the demo run. Explain how the curves help you compare filter counts, and describe how you would use a longer run to see whether validation accuracy is still improving. Preserve the same split when comparing results. Use validation results to choose model settings and reserve test results for the final comparison.

## 3. Walk an employer through the project

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:30 | README | “I asked whether a small CNN could beat a simple baseline at recognizing handwritten digits.” |
| 0:30–1:15 | Script or notebook | “Each trainable filter detects local image patterns. Pooling reduces each feature map before the classifier predicts a digit.” |
| 1:15–2:00 | Validation curves and score table | “I selected the CNN on validation accuracy. On the held-out set, logistic regression got six more images right, so I would keep it as my baseline.” |
| 2:00–3:00 | Confusion matrix and mistakes | Pick one error. Point out which strokes look ambiguous and explain how you would check whether that confusion repeats across more examples. |

**Practice exercise:** Change the learning rate in the script, run the same configurations again and record the best validation score for each. Describe what you learned in two sentences before adding it to your portfolio.
