
import json
import os
import boto3
import pandas as pd
import numpy as np

# AWS configuration
S3_BUCKET = os.environ["S3_BUCKET"]
MODEL_KEY = os.environ["MODEL_KEY"]

s3 = boto3.client("s3")

# Load model once per Lambda execution environment
model = None

NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous"
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome"
]


def load_model():
    global model

    if model is None:
        response = s3.get_object(
            Bucket=S3_BUCKET,
            Key=MODEL_KEY
        )

        model = json.loads(
            response["Body"].read().decode("utf-8")
        )

        print("Random Forest model loaded from S3")

    return model


def predict_from_export(model, input_df):

    numeric_values = input_df[
        model["numeric_features"]
    ].astype(float).values

    scaler_mean = np.array(model["scaler_mean"])
    scaler_scale = np.array(model["scaler_scale"])

    numeric_scaled = (
        numeric_values - scaler_mean
    ) / scaler_scale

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

    categorical_values = np.concatenate(
        categorical_encoded,
        axis=1
    )

    X = np.concatenate(
        [numeric_scaled, categorical_values],
        axis=1
    ).astype(np.float32)

    if X.shape[1] != model["feature_count"]:
        raise ValueError("Feature count mismatch")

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

    return np.array(all_tree_probabilities)



def get_s3_json(key):
    result = s3.get_object(
        Bucket=S3_BUCKET,
        Key=key
    )
    return json.loads(result["Body"].read().decode("utf-8"))


def get_s3_csv(key):
    result = s3.get_object(
        Bucket=S3_BUCKET,
        Key=key
    )

    df = pd.read_csv(result["Body"])

    return df.to_dict(orient="records")


def handle_health():
    try:
        # Check whether the model file exists in S3
        s3.head_object(
            Bucket=S3_BUCKET,
            Key=MODEL_KEY
        )

        return response(200, {
            "status": "healthy",
            "service": "Bank Marketing Prediction API",
            "model": "Random Forest",
            "model_status": "available"
        })

    except Exception as error:
        print("Health check failed:", str(error))

        return response(503, {
            "status": "unhealthy",
            "model_status": "unavailable"
        })


def handle_summary():
    data = get_s3_json("reports/eda_summary.json")
    return response(200, data)


def handle_feature_importance():
    data = get_s3_csv("reports/feature_importance.csv")
    return response(200, {
        "feature_importance": data
    })


def handle_job_analysis():
    data = get_s3_csv("reports/job_subscription_rates.csv")
    return response(200, {
        "job_subscription_rates": data
    })


def lambda_handler(event, context):

    try:
        # Identify API Gateway route
        http_info = event.get(
            "requestContext", {}
        ).get("http", {})

        method = http_info.get("method", "")
        path = event.get("rawPath", "")

        # GET endpoints
        if method == "GET":

            if path == "/health":
                return handle_health()

            elif path == "/summary":
                return handle_summary()

            elif path == "/feature-importance":
                return handle_feature_importance()

            elif path == "/job-analysis":
                return handle_job_analysis()

            else:
                return response(404, {
                    "error": "Endpoint not found"
                })

        # POST prediction endpoint
        if method != "POST" or path != "/predict":
            return response(404, {
                "error": "Endpoint not found"
            })

        body = event.get("body")

        if isinstance(body, str):
            body = json.loads(body)
        elif body is None:
            body = event

        if not isinstance(body, dict):
            raise ValueError(
                "Request body must be a JSON object"
            )

        required_features = (
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        )

        missing_features = [
            feature for feature in required_features
            if feature not in body
        ]

        if missing_features:
            return response(400, {
                "error": "Missing required features",
                "missing_features": missing_features
            })

        # Validate numeric inputs
        for feature in NUMERIC_FEATURES:
            try:
                body[feature] = float(body[feature])
            except (TypeError, ValueError):
                return response(400, {
                    "error": f"Invalid numeric value for {feature}"
                })

        input_df = pd.DataFrame([{
            feature: body[feature]
            for feature in required_features
        }])

        exported_model = load_model()

        tree_probabilities = predict_from_export(
            exported_model,
            input_df
        )

        probability = float(
            np.mean(tree_probabilities)
        )

        prediction = (
            "yes" if probability >= 0.5 else "no"
        )

        return response(200, {
            "model": exported_model["model_type"],
            "prediction": prediction,
            "deposit_probability": round(probability, 4),
            "prediction_confidence": round(
                max(probability, 1 - probability), 4
            ),
            "threshold": 0.5
        })

    except Exception as error:
        print("Request error:", str(error))

        return response(500, {
            "error": "Request failed",
            "message": str(error)
        })


def response(status_code, body):

    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*"
        },
        "body": json.dumps(body)
    }
