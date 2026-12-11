# part2_3_classify.py
# BME 2315 Fall 2026, Module 4, Parts 2 and 3: Build, validate, improve, and test classification models (example template)
# Example question: Can genes associated with "Resisting Cell Death" predict overall survival in BRCA?
# Modify this script based on your own project question (cancer type(s), hallmark, and outcome of interest)

#%% Import required packages
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay

#%% 1. Load data
expression = pd.read_csv("train_expression_log2TPM.csv", index_col=0)  # rows = samples, columns = genes
metadata = pd.read_csv("train_metadata.csv", index_col=0)              # rows = samples
hallmarks = pd.read_csv("hallmark_genes_core.csv")                     # one column per hallmark

#%% 2. Your settings
HALLMARK = "Resisting Cell Death"   # column name in hallmark_genes_core.csv
CANCERS = ["BRCA"]                  # cancer types to keep (None keeps all cancers)
TARGET = "OS"                       # metadata column you want to predict
POSITIVE = 1                        # 1 = died
NEGATIVE = 0                        # 0 = alive
GENES = ["BNIP3", "NOL3", "FGFR3"]  # selected from the exploratory analysis

#%% 3. Filter genes and samples, then define the outcome (y)
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
missing_genes = [gene for gene in GENES if gene not in genes.values]
if missing_genes:
    raise ValueError(f"Selected genes are missing from {HALLMARK}: {missing_genes}")
X = expression[GENES]                       # selected genes from the hallmark
if CANCERS is not None:
    X = X[metadata.loc[X.index, "cancer_type"].isin(CANCERS)] # filter samples to only the selected cancer types

labels = metadata.loc[X.index, TARGET]      # match metadata to expression using the sample ID
valid = pd.to_numeric(labels, errors="coerce").isin([NEGATIVE, POSITIVE])
X, labels = X[valid], labels[valid]
y = pd.to_numeric(labels, errors="raise").astype(int)

print(f"{X.shape[1]} genes, {X.shape[0]} samples")
print(f"1 = {POSITIVE}, 0 = {NEGATIVE}")
print(y.value_counts())                     # check how balanced your classes are

#%% 4. Choose ONE model and validate it with stratified K-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

#%% 5. Logistic regression
# Genes are z-scored inside the pipeline so validation folds do not influence scaling.
model_lr = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=0,
    ),
)

#%% 6. Tune C using validation F1
# C controls regularization: smaller values apply stronger regularization.
menu_lr = {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}
search_lr = GridSearchCV(model_lr, menu_lr, cv=cv, scoring="f1", return_train_score=True)
search_lr.fit(X, y)
final_lr = search_lr.best_estimator_

def show_search(search, title):
    """Print and plot the cross-validation F1 of every C value."""
    results = pd.DataFrame(search.cv_results_)
    results["setting"] = results["params"].apply(
        lambda d: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items())
    )
    print(results[["setting", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))
    print(f"Best setting: {search.best_params_} ({cv.get_n_splits()}-fold CV F1 = {search.best_score_:.3f})")
    results.plot.barh(x="setting", y="mean_test_score", xerr="std_test_score", legend=False)
    plt.xlim(0, 1.05)
    plt.xlabel(f"{cv.get_n_splits()}-fold CV F1")
    plt.ylabel("Setting")
    plt.title(title)
    plt.tight_layout()
    plt.show()

show_search(search_lr, "Logistic regression: tuning C")

#%% 7. Report validation metrics from the tuned model
scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
cv_results = cross_validate(
    final_lr,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=True,
)
metric_names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
fold_metrics = pd.DataFrame(
    {metric: cv_results[f"test_{metric}"] for metric in metric_names},
    index=[f"Fold {fold}" for fold in range(1, cv.get_n_splits() + 1)],
)
summary = pd.DataFrame({"Mean": fold_metrics.mean(), "SD": fold_metrics.std()})

print(f"BRCA samples with known OS: {len(y)}")
print(f"Class counts: alive = {(y == 0).sum()}, died = {(y == 1).sum()}")
print("\nValidation metrics by fold:")
print(fold_metrics.round(3).to_string())
print("\nMean validation metrics:")
print(summary.round(3).to_string())

fold_metrics.plot(marker="o", figsize=(8, 5))
plt.ylim(0, 1.05)
plt.xlabel("Cross-validation fold")
plt.ylabel("Validation score")
plt.title("Logistic regression: stratified 5-fold validation")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()

# ======================================================================================================
# PART 3: TEST SET EVALUATION 
# Do NOT run anything below this line until you have finished Section 7 and chosen your final model.
# Run Part 3 only once: the test set gives an honest estimate only if it does not influence any choice you make.
# If you change your model after seeing test results, your test results are no longer a fair estimate.
# ======================================================================================================

#%% 8. Load the test data and prepare it exactly like the training data
test_expression = pd.read_csv("test_expression_log2TPM.csv", index_col=0)
test_metadata = pd.read_csv("test_metadata.csv", index_col=0)

X_test = test_expression[GENES]             # same genes as the training data
if CANCERS is not None:
    X_test = X_test[test_metadata.loc[X_test.index, "cancer_type"].isin(CANCERS)] # filter samples to only the selected cancer types

test_labels = test_metadata.loc[X_test.index, TARGET]
valid = pd.to_numeric(test_labels, errors="coerce").isin([NEGATIVE, POSITIVE])
X_test, test_labels = X_test[valid], test_labels[valid]
y_test = pd.to_numeric(test_labels, errors="raise").astype(int)
class_names = ["Alive", "Died"]

print(f"{X_test.shape[0]} test samples")
print(y_test.value_counts())

#%% 8A. Logistic regression: test set results
pred_lr = final_lr.predict(X_test)
test_scores_lr = pd.Series({
    "Test accuracy": final_lr.score(X_test, y_test),
    "Balanced accuracy": balanced_accuracy_score(y_test, pred_lr),
    "Precision": precision_score(y_test, pred_lr, zero_division=0),
    "Recall": recall_score(y_test, pred_lr, zero_division=0),
    "F1": f1_score(y_test, pred_lr, zero_division=0),
    "ROC AUC": roc_auc_score(y_test, final_lr.predict_proba(X_test)[:, 1]),
})
print(test_scores_lr.round(2).to_string())

ConfusionMatrixDisplay.from_estimator(final_lr, X_test, y_test, display_labels=class_names, cmap="Blues")
plt.title("Logistic regression: confusion matrix (test set)")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_estimator(final_lr, X_test, y_test, name="Logistic regression")
plt.plot([0, 1], [0, 1], "k--", label="Chance (AUC = 0.5)")   # dashed line: a model guessing at random
plt.legend(loc="lower right")
plt.xlabel(f"False positive rate (positive class = {POSITIVE})")
plt.ylabel(f"True positive rate (positive class = {POSITIVE})")
plt.title("Logistic regression: ROC curve (test set)")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_estimator(final_lr, X_test, y_test, name="Logistic regression")
plt.xlabel(f"Recall (positive class = {POSITIVE})")
plt.ylabel(f"Precision (positive class = {POSITIVE})")
plt.title("Logistic regression: precision-recall curve (test set)")
plt.tight_layout()
plt.show()

# Coefficients: genes with the largest negative and positive effects
coefficients = pd.Series(final_lr[-1].coef_[0], index=X.columns).sort_values()
coefficients.plot.barh()
plt.xlabel(f"Coefficient (positive = predicts {POSITIVE})")
plt.ylabel("Gene")
plt.title("Logistic regression: genes with the largest coefficients")
plt.tight_layout()
plt.show()

#%% Future work idea: uneven classes
# The BRCA outcome is highly imbalanced (19 died versus 135 alive in the training data).
# class_weight="balanced" and balanced accuracy/F1 were used to avoid relying on accuracy alone.
