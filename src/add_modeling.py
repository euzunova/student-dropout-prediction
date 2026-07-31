"""
One-off helper: updates dropout_analysis.ipynb —
- simplifies the research-question wording (single setup, no A/B scenarios)
- appends preprocessing, model comparison, imbalance handling and
  best-model analysis sections (7-10)

Usage:  python src/add_modeling.py   (from the project root)
"""

import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

NB_PATH = "dropout_analysis.ipynb"
nb = nbf.read(NB_PATH, as_version=4)

# ----------------------------------------------------------------------
# 1. Replace outdated markdown cells (identified by distinctive substrings)
# ----------------------------------------------------------------------
INTRO = """# Predicting Student Dropout and Academic Success

**BIL 476 — Data Mining Course Project, Summer 2026**
TOBB University of Economics and Technology

**Research question:** *Can student dropout be predicted from the
institutional records a university keeps about its students, how do four
classical classifiers (Decision Tree, Naive Bayes, k-NN, Random Forest)
compare on this task, and how does handling class imbalance change the
results?*

**Dataset:** [UCI #697 — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697)
(V. Realinho, J. Machado, L. Baptista, M. V. Martins, *Data* 7(11), 2022).
4,424 students of a Portuguese higher-education institution, 36 attributes,
3 classes: **Dropout / Enrolled / Graduate**."""

OBSERVATIONS = """**Observations.** First-year academic performance dominates: units
approved in the 2nd semester (r=0.62) and semester grades (r≈0.49–0.57)
are by far the strongest correlates. *Age at enrollment* is negatively
associated (older students drop out more). The macroeconomic indicators
(unemployment, inflation, GDP) carry almost no signal (|r|<0.05) — a
useful observation for feature selection.

Note that the semester-performance features only become known during the
first year, so the model describes risk assessment at the end of year 1;
we return to this point in the discussion."""

SUMMARY = """## 6. EDA summary

- 4,424 records, 37 columns; **no missing values, no duplicates**.
- **Imbalanced 3-class target**: Graduate 49.9%, Dropout 32.1%, Enrolled 17.9%
  → macro-F1 and per-class metrics required; imbalance handling to be tested.
- **First-year performance** (approved units, grades) is the dominant signal;
  **financial features** (tuition status, debtor, scholarship) are strong
  categorical predictors; macroeconomic features are nearly useless.

*Next: preprocessing (encoding, scaling), comparison of four classifiers,
and class-imbalance handling.*"""

replacements = [
    ("How early can student dropout be predicted", INTRO),
    ("This motivates our two prediction scenarios", OBSERVATIONS),
    ("Motivates two scenarios", SUMMARY),
]
for key, new_src in replacements:
    hits = [c for c in nb.cells if c.cell_type == "markdown" and key in c.source]
    assert len(hits) == 1, f"expected 1 cell containing {key!r}, got {len(hits)}"
    hits[0].source = new_src

# Drop cells from a previous run of this script, so it stays idempotent
marker = "## 7. Preprocessing"
for i, c in enumerate(nb.cells):
    if c.cell_type == "markdown" and c.source.startswith(marker):
        nb.cells = nb.cells[:i]
        break

# ----------------------------------------------------------------------
# 2. Append modeling sections
# ----------------------------------------------------------------------
cells = []

cells.append(md(
"""## 7. Preprocessing

Choices and their justification:

- **One-hot encoding** for nominal features whose integer codes have no
  order (course, application mode, parents' occupation, ...). Leaving them
  as integers would impose a fake ordering that distance-based methods
  (k-NN) and Naive Bayes would misinterpret.
- **Binary flags** (gender, debtor, scholarship, ...) are already 0/1 and
  pass through unchanged.
- **z-score standardization** for numeric features. k-NN computes Euclidean
  distances, so unscaled features with large ranges (e.g. grades 0–190)
  would dominate; trees are scale-invariant and are simply not hurt by it.
- Everything lives inside a scikit-learn **Pipeline + ColumnTransformer**,
  so scalers/encoders are fit on the training fold only — **no data
  leakage** into the test set.
- **Stratified 80/20 train/test split** (fixed `random_state=42`) preserves
  the class ratios in both parts; model selection uses 5-fold CV on the
  training part only, and the test set is touched exactly once per model."""))

cells.append(code(
"""from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

nominal = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
binary = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
ordinal = ["Application order"]  # 0-9, has a real order -> keep numeric

X = df[nominal + binary + ordinal + numeric]
y = df["Target"]

preprocess = ColumnTransformer([
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
    ("scale", StandardScaler(), numeric + ordinal),
    ("pass", "passthrough", binary),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print("Class ratios in train:")
print(y_train.value_counts(normalize=True).round(3).to_string())
n_encoded = preprocess.fit(X_train).get_feature_names_out().shape[0]
print(f"Encoded feature count: {n_encoded}")"""))

cells.append(md(
"""## 8. Model comparison

Four classifiers from different algorithm families:

- **Decision Tree** — recursive partitioning by impurity reduction (Gini);
  interpretable rules, handles mixed features, prone to overfitting
  without depth/leaf limits.
- **Gaussian Naive Bayes** — Bayes' rule with conditional-independence
  assumption and Gaussian likelihoods; extremely fast, a strong simple
  baseline, but the independence assumption is clearly violated here
  (semester features are highly correlated).
- **k-Nearest Neighbors** — instance-based: majority vote of the k closest
  training points in the standardized feature space; no training phase,
  sensitive to scaling and to irrelevant features.
- **Random Forest** — bagged ensemble of decorrelated trees (bootstrap +
  random feature subsets); usually the strongest classical baseline on
  tabular data, with built-in feature importances.

Hyperparameters are chosen by **5-fold stratified CV grid search on the
training set**, optimizing **macro-F1** (not accuracy) because of the class
imbalance. The held-out test set is used exactly once per model."""))

cells.append(code(
"""import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

os.makedirs("results", exist_ok=True)

models = {
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"clf__max_depth": [5, 10, 20, None],
         "clf__min_samples_leaf": [1, 5, 20]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        {"clf__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]},
    ),
    "k-NN": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": [5, 11, 21, 31],
         "clf__weights": ["uniform", "distance"]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [None, 20],
         "clf__min_samples_leaf": [1, 5]},
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, fitted = [], {}
for name, (est, grid) in models.items():
    pipe = Pipeline([("prep", preprocess), ("clf", est)])
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    y_pred = gs.predict(X_test)
    fitted[name] = gs
    rows.append({
        "Model": name,
        "Best params": ", ".join(f"{k.replace('clf__', '')}={v}"
                                 for k, v in gs.best_params_.items()),
        "CV macro-F1": gs.best_score_,
        "Test accuracy": accuracy_score(y_test, y_pred),
        "Test macro-F1": f1_score(y_test, y_pred, average="macro"),
    })

res_df = pd.DataFrame(rows).set_index("Model")
res_df.to_csv("results/model_results.csv")
res_df.round(3)"""))

cells.append(code(
"""fig, ax = plt.subplots(figsize=(4.6, 2.6))
x = np.arange(len(res_df))
w = 0.38
ax.bar(x - w / 2, res_df["Test accuracy"], w, label="Accuracy", color="#4477AA")
ax.bar(x + w / 2, res_df["Test macro-F1"], w, label="Macro-F1", color="#66CCEE")
for i, (acc, f1m) in enumerate(zip(res_df["Test accuracy"], res_df["Test macro-F1"])):
    ax.text(i - w / 2, acc + 0.01, f"{acc:.3f}", ha="center", fontsize=7)
    ax.text(i + w / 2, f1m + 0.01, f"{f1m:.3f}", ha="center", fontsize=7)
ax.set_xticks(x, res_df.index, fontsize=8)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score (test set)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig_model_comparison.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(md(
"""## 9. Class-imbalance handling

The *Enrolled* class is only ~18% of the data, so classifiers optimized for
overall accuracy tend to sacrifice it. Two standard remedies:

- **`class_weight='balanced'`** (Decision Tree, Random Forest): errors on
  minority classes are penalized inversely proportional to class frequency.
  No change to the data itself.
- **SMOTE** (all four models): generates synthetic minority-class samples
  by interpolating between real neighbors — applied **inside the pipeline,
  on the training folds only**, never to the test set.

We compare each model's baseline against its balanced variant(s) and watch
what happens to the **recall of the Enrolled class** specifically."""))

cells.append(code(
"""from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import recall_score

def evaluate(fitted_model, tag_model, tag_variant, out):
    y_pred = fitted_model.predict(X_test)
    out.append({
        "Model": tag_model,
        "Variant": tag_variant,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Macro-F1": f1_score(y_test, y_pred, average="macro"),
        "Recall (Dropout)": recall_score(y_test, y_pred, labels=["Dropout"],
                                         average=None)[0],
        "Recall (Enrolled)": recall_score(y_test, y_pred, labels=["Enrolled"],
                                          average=None)[0],
        "Recall (Graduate)": recall_score(y_test, y_pred, labels=["Graduate"],
                                          average=None)[0],
    })

imb_rows = []
balanced_fitted = {}
for name, gs in fitted.items():
    best_clf = gs.best_estimator_.named_steps["clf"]
    evaluate(gs, name, "baseline", imb_rows)

    # SMOTE variant (same tuned hyperparameters)
    smote_pipe = ImbPipeline([
        ("prep", clone(preprocess)),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", clone(best_clf)),
    ])
    smote_pipe.fit(X_train, y_train)
    balanced_fitted[(name, "SMOTE")] = smote_pipe
    evaluate(smote_pipe, name, "SMOTE", imb_rows)

    # class_weight variant where supported
    if name in ("Decision Tree", "Random Forest"):
        cw_clf = clone(best_clf).set_params(class_weight="balanced")
        cw_pipe = Pipeline([("prep", clone(preprocess)), ("clf", cw_clf)])
        cw_pipe.fit(X_train, y_train)
        balanced_fitted[(name, "class_weight")] = cw_pipe
        evaluate(cw_pipe, name, "class_weight", imb_rows)

imb_df = pd.DataFrame(imb_rows).set_index(["Model", "Variant"])
imb_df.to_csv("results/imbalance_results.csv")
imb_df.round(3)"""))

cells.append(md(
"""## 10. Best model analysis

Confusion matrices (baseline vs. balanced variant of the best model),
per-class ROC curves, and Random Forest feature importances aggregated
back to the original attributes."""))

cells.append(code(
"""from sklearn.metrics import ConfusionMatrixDisplay

best_name = res_df["Test macro-F1"].idxmax()
best_baseline = fitted[best_name]
# pick this model's best balanced variant by macro-F1
variants = [k for k in balanced_fitted if k[0] == best_name]
best_var_key = max(variants,
                   key=lambda k: imb_df.loc[k, "Macro-F1"])
best_balanced = balanced_fitted[best_var_key]
print(f"Best model: {best_name}; balanced variant shown: {best_var_key[1]}")

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
for ax, (mdl, title) in zip(axes, [
        (best_baseline, f"{best_name} — baseline"),
        (best_balanced, f"{best_name} — {best_var_key[1]}")]):
    ConfusionMatrixDisplay.from_estimator(
        mdl, X_test, y_test, labels=CLASS_ORDER, cmap="Blues",
        colorbar=False, ax=ax, values_format="d")
    ax.set_title(title, fontsize=8)
    ax.grid(False)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig_confusion.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(code(
"""from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

proba = best_baseline.predict_proba(X_test)
classes = list(best_baseline.best_estimator_.named_steps["clf"].classes_)
y_bin = label_binarize(y_test, classes=classes)

fig, ax = plt.subplots(figsize=(3.6, 3.0))
for cls in CLASS_ORDER:
    i = classes.index(cls)
    fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
    ax.plot(fpr, tpr, color=CLASS_COLORS[cls], linewidth=1.5,
            label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title(f"One-vs-rest ROC — {best_name}", fontsize=9)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig_roc.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(code(
"""# Random Forest importances, aggregated back to original attributes
rf = fitted["Random Forest"].best_estimator_
names = rf.named_steps["prep"].get_feature_names_out()
imps = rf.named_steps["clf"].feature_importances_

def original_name(enc_name):
    prefix, rest = enc_name.split("__", 1)
    if prefix == "onehot":  # e.g. onehot__Course_171 -> Course
        for col in nominal:
            if rest.startswith(col + "_"):
                return col
    return rest

agg = pd.Series(imps, index=[original_name(n) for n in names]) \
        .groupby(level=0).sum().sort_values(ascending=False)
agg.to_csv("results/feature_importance.csv")

top = agg.head(15)[::-1]
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.barh(top.index, top.values, color="#4477AA")
ax.set_xlabel("Total importance (Random Forest)")
ax.tick_params(axis="y", labelsize=7)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig_feature_importance.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(code(
"""# Reproducibility: record library versions
import sklearn, imblearn, sys
print(f"Python       : {sys.version.split()[0]}")
for m in (pd, np, sklearn, imblearn):
    print(f"{m.__name__:13s}: {m.__version__}")"""))

nb.cells.extend(cells)
nbf.write(nb, NB_PATH)
print(f"Updated {NB_PATH}: {len(nb.cells)} cells total")
