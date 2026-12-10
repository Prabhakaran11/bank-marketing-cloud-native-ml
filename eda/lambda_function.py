
import json
import io
import os
import logging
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

TARGET = "deposit"
REPORT_PREFIX = "reports/"


# --------------------------------------------------
# Mutual Information
# --------------------------------------------------

def calculate_mutual_information(feature, target):

    data = pd.DataFrame({
        "feature": feature,
        "target": target
    }).dropna()

    if data.empty:
        return 0.0

    joint = pd.crosstab(
        data["feature"],
        data["target"],
        normalize=True
    )

    px = joint.sum(axis=1)
    py = joint.sum(axis=0)

    mi = 0.0

    for x in joint.index:
        for y in joint.columns:

            pxy = joint.loc[x, y]

            if pxy > 0:
                mi += pxy * np.log2(
                    pxy / (px[x] * py[y])
                )

    return float(mi)


# --------------------------------------------------
# Upload CSV Report
# --------------------------------------------------

def upload_csv(dataframe, filename):

    buffer = io.StringIO()

    dataframe.to_csv(buffer, index=False)

    s3.put_object(
        Bucket=BUCKET,
        Key=REPORT_PREFIX + filename,
        Body=buffer.getvalue().encode("utf-8"),
        ContentType="text/csv"
    )


# --------------------------------------------------
# Upload JSON Report
# --------------------------------------------------

def upload_json(data, filename):

    s3.put_object(
        Bucket=BUCKET,
        Key=REPORT_PREFIX + filename,
        Body=json.dumps(data, indent=4).encode("utf-8"),
        ContentType="application/json"
    )


# --------------------------------------------------
# Lambda Handler
# --------------------------------------------------

def lambda_handler(event, context):

    start_time = datetime.now(timezone.utc)

    logger.info("Starting Bank Marketing EDA pipeline")
    logger.info("Reading dataset: s3://%s/%s",
                BUCKET, INPUT_KEY)

    try:

        # 1. Load raw dataset
        response = s3.get_object(
            Bucket=BUCKET,
            Key=INPUT_KEY
        )

        df = pd.read_csv(
            io.BytesIO(response["Body"].read())
        )

        logger.info(
            "Dataset loaded: %s rows, %s columns",
            len(df), len(df.columns)
        )

        # 2. Validate dataset
        if TARGET not in df.columns:
            raise ValueError("Target column deposit not found")

        if df.empty:
            raise ValueError("Dataset is empty")

        # 3. Summary statistics
        summary = df.describe(
            include="all"
        ).transpose()

        upload_csv(summary, "summary_statistics.csv")

        logger.info("Summary statistics generated")

        # 4. Missing value analysis
        missing = pd.DataFrame({
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_percentage": (
                df.isna().mean().values * 100
            )
        })

        upload_csv(
            missing.set_index("column"),
            "missing_values.csv"
        )

        logger.info("Missing value analysis completed")

        # 5. Correlation analysis
        numeric_df = df.select_dtypes(
            include=["number"]
        )

        correlation = numeric_df.corr(
            method="pearson"
        )

        upload_csv(
            correlation,
            "correlation_matrix.csv"
        )

        logger.info("Correlation matrix generated")

        # 6. Age binning and subscription analysis
        age_bins = [0, 25, 35, 45, 55, 65, 120]

        age_labels = [
            "18-25",
            "26-35",
            "36-45",
            "46-55",
            "56-65",
            "Above 65"
        ]

        df["age_group"] = pd.cut(
            df["age"],
            bins=age_bins,
            labels=age_labels,
            include_lowest=True
        )

        age_analysis = df.groupby(
            "age_group",
            observed=False
        )[TARGET].value_counts(
            normalize=True
        ).unstack(fill_value=0) * 100

        upload_csv(
            age_analysis,
            "age_group_analysis.csv"
        )

        logger.info("Age binning completed")

        # 7. Categorical relationship analysis
        job_analysis = pd.crosstab(
            df["job"],
            df[TARGET],
            normalize="index"
        ) * 100

        job_analysis = job_analysis.reset_index()
        
        upload_csv(
            job_analysis,
            "job_subscription_rates.csv"
        )

        logger.info("Job vs deposit analysis completed")

        # 8. Feature importance using mutual information
        importance_results = []

        features = df.drop(
            columns=[TARGET, "duration", "age_group"],
            errors="ignore"
        )

        for column in features.columns:

            feature = features[column]

            if pd.api.types.is_numeric_dtype(feature):

                feature = pd.qcut(
                    feature,
                    q=10,
                    duplicates="drop"
                )

            else:
                feature = feature.astype(str)

            score = calculate_mutual_information(
                feature,
                df[TARGET]
            )

            importance_results.append({
                "feature": column,
                "mutual_information": score
            })

        importance_df = pd.DataFrame(
            importance_results
        ).sort_values(
            by="mutual_information",
            ascending=False
        )

        upload_csv(
            importance_df,
            "feature_importance.csv"
        )

        logger.info("Feature importance completed")

        # 9. Target distribution
        target_distribution = {
            str(k): int(v)
            for k, v in df[TARGET].value_counts().items()
        }

        # 10. Overall EDA summary
        end_time = datetime.now(timezone.utc)

        eda_summary = {
            "status": "SUCCESS",
            "dataset": INPUT_KEY,
            "records": int(len(df)),
            "columns": int(len(df.columns) - 1),
            "missing_values": int(
                df.isna().sum().sum()
            ),
            "duplicate_records": int(
                df.duplicated().sum()
            ),
            "target_distribution": target_distribution,
            "top_features": importance_df.head(10).to_dict(
                orient="records"
            ),
            "execution_seconds": (
                end_time - start_time
            ).total_seconds(),
            "completed_at": end_time.isoformat()
        }

        upload_json(
            eda_summary,
            "eda_summary.json"
        )

        logger.info(
            "EDA completed successfully: %s",
            json.dumps(eda_summary)
        )

        return {
            "statusCode": 200,
            "body": json.dumps(eda_summary)
        }

    except Exception as error:

        logger.exception("EDA pipeline failed")

        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "FAILED",
                "error": str(error)
            })
        }
