
import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "bank.csv"
MODEL_PATH = "model/model.json"
REPORT_PATH = "reports/model_evaluation.txt"

TARGET = "deposit"

# Exclude duration to prevent data leakage
EXCLUDED_FEATURES = ["duration", TARGET]

os.makedirs("model", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading Bank Marketing dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Target distribution:")
print(df[TARGET].value_counts())

X = df.drop(columns=EXCLUDED_FEATURES)
y = df[TARGET].map({"no": 0, "yes": 1})

# Identify feature types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["str", "object"]
).columns.tolist()

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)

# --------------------------------------------------
# 3. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 4. Preprocessing
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)

# --------------------------------------------------
# 5. Model definitions
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = {}
fitted_models = {}

# --------------------------------------------------
# 6. Train and evaluate
# --------------------------------------------------

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        )
    }

    results[name] = metrics
    fitted_models[name] = pipeline

    print("\n", name)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 7. Select Random Forest for deployment
# --------------------------------------------------

selected_pipeline = fitted_models["Random Forest"]

fitted_preprocessor = selected_pipeline.named_steps["preprocessor"]

scaler = fitted_preprocessor.named_transformers_["numeric"]
encoder = fitted_preprocessor.named_transformers_["categorical"]

classifier = selected_pipeline.named_steps["classifier"]

# --------------------------------------------------
# 8. Export Random Forest into lightweight JSON
# --------------------------------------------------

model_artifact = {
    "model_type": "Random Forest",
    "target": TARGET,
    "positive_class": "yes",
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "categorical_categories": [
        categories.tolist()
        for categories in encoder.categories_
    ],
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "feature_count": len(
        selected_pipeline.named_steps["preprocessor"].get_feature_names_out()
    ),
    "trees": []
}

# Export every decision tree
for estimator in classifier.estimators_:

    tree = estimator.tree_

    tree_data = {
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "values": tree.value[:, 0, :].tolist()
    }

    model_artifact["trees"].append(tree_data)

with open(MODEL_PATH, "w") as file:
    json.dump(model_artifact, file)

print(
    f"Random Forest exported with {len(classifier.estimators_)} trees"
)

print("Model exported:", MODEL_PATH)


# --------------------------------------------------
# 8A. Validate exported Random Forest model
# --------------------------------------------------

def predict_from_export(model, input_df):

    # Transform numeric features
    numeric_values = input_df[
        model["numeric_features"]
    ].astype(float).values

    scaler_mean = np.array(model["scaler_mean"])
    scaler_scale = np.array(model["scaler_scale"])

    numeric_scaled = (
        numeric_values - scaler_mean
    ) / scaler_scale

    # Transform categorical features using exported categories
    categorical_encoded = []

    for column, categories in zip(
        model["categorical_features"],
        model["categorical_categories"]
    ):

        values = input_df[column].astype(str).values

        encoded_column = np.zeros(
            (len(input_df), len(categories))
        )

        category_map = {
            str(category): index
            for index, category in enumerate(categories)
        }

        for row_index, value in enumerate(values):

            category_index = category_map.get(value)

            if category_index is not None:
                encoded_column[row_index, category_index] = 1

        categorical_encoded.append(encoded_column)

    # Combine features in the same order as ColumnTransformer
    categorical_values = np.concatenate(
        categorical_encoded,
        axis=1
    )

    X = np.concatenate(
        [numeric_scaled, categorical_values],
        axis=1
    ).astype(np.float32)

    assert X.shape[1] == model["feature_count"], (
        f"Feature mismatch: {X.shape[1]} "
        f"vs {model['feature_count']}"
    )

    # Random Forest inference
    all_tree_probabilities = []

    for tree in model["trees"]:

        tree_probabilities = []

        for row in X:

            node = 0

            while tree["children_left"][node] != -1:

                feature_index = tree["feature"][node]
                threshold = tree["threshold"][node]

                if float(row[feature_index]) <= float(threshold):
                    node = tree["children_left"][node]
                else:
                    node = tree["children_right"][node]

            leaf_values = np.array(
                tree["values"][node],
                dtype=float
            )

            probability = (
                leaf_values[1] / leaf_values.sum()
                if leaf_values.sum() > 0
                else 0.0
            )

            tree_probabilities.append(probability)

        all_tree_probabilities.append(tree_probabilities)

    return np.array(all_tree_probabilities), X


# --------------------------------------------------
# 9. Validate exported Random Forest model
# --------------------------------------------------

# Load exported model
with open(MODEL_PATH, "r") as file:
    exported_model = json.load(file)

# Original sklearn predictions
original_probabilities = selected_pipeline.predict_proba(
    X_test
)[:, 1]

# Predictions using exported JSON model
exported_tree_probabilities, exported_transformed = (
    predict_from_export(exported_model, X_test)
)

exported_probabilities = np.mean(
    exported_tree_probabilities,
    axis=0
)

# Compare predictions
difference = np.abs(
    original_probabilities - exported_probabilities
)

print("\nFINAL MODEL VALIDATION")
print("=" * 45)
print("Model type:", exported_model["model_type"])
print("Number of trees:", len(exported_model["trees"]))
print("Feature count:", exported_model["feature_count"])
print("Test records:", len(X_test))
print("Maximum probability difference:", difference.max())
print("Mean probability difference:", difference.mean())

# Fail training if exported predictions do not match
assert np.allclose(
    original_probabilities,
    exported_probabilities,
    atol=1e-6
), "Exported model validation failed!"

print("Exported Random Forest validation: PASSED")

# --------------------------------------------------
# 10. Generate evaluation report
# --------------------------------------------------

with open(REPORT_PATH, "w") as report:

    report.write("BANK MARKETING MODEL EVALUATION\n")
    report.write("=" * 45 + "\n\n")

    report.write(f"Dataset records: {len(df)}\n")
    report.write(f"Training records: {len(X_train)}\n")
    report.write(f"Testing records: {len(X_test)}\n")
    report.write("Excluded feature: duration\n\n")

    for name, metrics in results.items():

        report.write(f"\n{name}\n")
        report.write("-" * 35 + "\n")

        for metric, value in metrics.items():
            report.write(f"{metric}: {value:.4f}\n")

    report.write("\nLogistic Regression Classification Report\n")
    report.write(
        classification_report(
            y_test,
            fitted_models["Logistic Regression"].predict(X_test),
            zero_division=0
        )
    )

    report.write("\nConfusion Matrix\n")
    report.write(
        str(
            confusion_matrix(
                y_test,
                fitted_models["Logistic Regression"].predict(X_test)
            )
        )
    )

print("Evaluation report saved:", REPORT_PATH)
print("\nTraining pipeline completed successfully!")
