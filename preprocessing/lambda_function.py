
import json
import io
import logging
import os
from datetime import datetime, timezone

import boto3
import pandas as pd
import numpy as np

# --------------------------------------------------
# Configuration
# --------------------------------------------------

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")

BUCKET = os.environ["S3_BUCKET"]
INPUT_KEY = os.environ["INPUT_KEY"]
OUTPUT_KEY = "processed-data/bank_processed.csv"

EXPECTED_TARGET = "deposit"


# --------------------------------------------------
# Lambda Handler
# --------------------------------------------------

def lambda_handler(event, context):

    start_time = datetime.now(timezone.utc)

    logger.info("Starting Bank Marketing preprocessing pipeline")
    logger.info("Input file: s3://%s/%s", BUCKET, INPUT_KEY)

    try:

        # 1. Read dataset from S3
        response = s3.get_object(
            Bucket=BUCKET,
            Key=INPUT_KEY
        )

        df = pd.read_csv(
            io.BytesIO(response["Body"].read())
        )

        original_rows = len(df)
        original_columns = len(df.columns)

        logger.info("Dataset loaded: %s rows, %s columns",
                    original_rows, original_columns)

        # 2. Validate dataset structure
        if EXPECTED_TARGET not in df.columns:
            raise ValueError("Target column 'deposit' not found")

        if df.empty:
            raise ValueError("Input dataset is empty")

        # 3. Check duplicate records
        duplicate_count = int(df.duplicated().sum())

        df = df.drop_duplicates().copy()

        logger.info("Duplicate records removed: %s",
                    duplicate_count)

        # 4. Identify numeric and categorical columns
        numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        # 5. Handle missing numerical values
        for column in numeric_columns:

            if df[column].isna().any():

                median_value = df[column].median()

                df[column] = df[column].fillna(
                    median_value
                )

                logger.info(
                    "Imputed numeric column: %s", column
                )

        # 6. Handle missing categorical values
        for column in categorical_columns:

            if df[column].isna().any():

                mode_values = df[column].mode()

                fill_value = (
                    mode_values.iloc[0]
                    if not mode_values.empty
                    else "unknown"
                )

                df[column] = df[column].fillna(
                    fill_value
                )

                logger.info(
                    "Imputed categorical column: %s", column
                )

        # 7. Separate target from input features
        y = df[EXPECTED_TARGET].copy()

        X = df.drop(columns=[EXPECTED_TARGET]).copy()

        # 8. Encode categorical features
        categorical_features = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        X = pd.get_dummies(
            X,
            columns=categorical_features,
            dtype=int
        )

        logger.info(
            "Categorical encoding completed. Features: %s",
            len(X.columns)
        )

        
        # 9. Normalize original numerical features only
        # Preserve pdays because -1 means never previously contacted.

        for column in numeric_columns:

            if column == "pdays":
                continue

            mean_value = X[column].mean()
            std_value = X[column].std()

            if pd.notna(std_value) and std_value > 0:
                X[column] = (
                    X[column] - mean_value
                ) / std_value
            else:
                X[column] = 0.0

        logger.info(
            "Numerical normalization completed"
        )

        # 10. Reattach target column
        processed_df = X.copy()

        processed_df[EXPECTED_TARGET] = y.values

        # 11. Final quality validation
        missing_after = int(
            processed_df.isna().sum().sum()
        )

        if missing_after > 0:
            raise ValueError(
                "Missing values remain after preprocessing"
            )

        # 12. Save processed CSV to S3
        csv_buffer = io.StringIO()

        processed_df.to_csv(
            csv_buffer,
            index=False
        )

        s3.put_object(
            Bucket=BUCKET,
            Key=OUTPUT_KEY,
            Body=csv_buffer.getvalue().encode("utf-8"),
            ContentType="text/csv"
        )

        # 13. Execution metrics
        end_time = datetime.now(timezone.utc)

        execution_seconds = (
            end_time - start_time
        ).total_seconds()

        metrics = {
            "status": "SUCCESS",
            "input_file": INPUT_KEY,
            "output_file": OUTPUT_KEY,
            "original_records": original_rows,
            "processed_records": len(processed_df),
            "original_columns": original_columns,
            "processed_columns": len(processed_df.columns),
            "duplicates_removed": duplicate_count,
            "missing_values_after_processing": missing_after,
            "target_distribution": {
                str(k): int(v)
                for k, v in y.value_counts().items()
            },
            "execution_seconds": execution_seconds,
            "completed_at": end_time.isoformat()
        }

        logger.info(
            "Pipeline completed successfully: %s",
            json.dumps(metrics)
        )

        return {
            "statusCode": 200,
            "body": json.dumps(metrics)
        }

    except Exception as error:

        logger.exception(
            "Bank Marketing preprocessing failed"
        )

        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "FAILED",
                "error": str(error)
            })
        }
