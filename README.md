## Decision Tree Classifier on UCI Bank Marketing Dataset

This project trains a Decision Tree classifier to predict whether a customer will subscribe to a term deposit ("y") using the UCI Bank Marketing dataset.

### Setup

1. Ensure you have Python 3.10+ installed.
2. From the project root, install dependencies:

```bash
pip install -r requirements.txt
```

### Run Training

Baseline training (with 80/20 split):

```bash
python train_decision_tree.py
```

Enable hyperparameter search (GridSearchCV):

```bash
python train_decision_tree.py --grid-search
```

Custom options:

```bash
python train_decision_tree.py --test-size 0.25 --random-state 7
```

Artifacts (model, metrics, plots) are saved under `artifacts/` and dataset cached in `data/`.

### Notes

- The script automatically downloads the dataset from the UCI repository on first run and caches it locally.
- Metrics include accuracy, precision, recall, F1, ROC-AUC, a confusion matrix plot, and a ROC curve plot.

