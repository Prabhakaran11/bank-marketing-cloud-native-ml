# AWS Lambda Functions

## Overview

The Bank Marketing application uses three AWS Lambda functions to implement data processing, analytics, and machine learning prediction.

### 1. Preprocessing Lambda

**Function:** `bank-marketing-preprocessing`

Responsibilities:
- Reads the raw dataset from Amazon S3.
- Performs data cleaning and duplicate removal.
- Handles missing values.
- Applies numerical scaling and categorical encoding.
- Stores the processed dataset in Amazon S3.

### 2. EDA Lambda

**Function:** `bank-marketing-eda`

Responsibilities:
- Generates dataset summary statistics.
- Performs missing-value analysis.
- Generates correlation analysis.
- Analyzes customer subscription rates by age and job category.
- Calculates feature rankings using mutual information.
- Stores EDA reports in Amazon S3.

### 3. Prediction Lambda

**Function:** `bank-marketing-prediction`

Responsibilities:
- Loads the exported Random Forest model from Amazon S3.
- Accepts customer information through API Gateway.
- Validates incoming prediction requests.
- Generates subscription predictions and probabilities.
- Returns prediction results as JSON responses.

## Runtime Configuration

All three functions use Python 3.12 and 512 MB memory.

| Function | Timeout |
|---|---:|
| Preprocessing | 60 seconds |
| EDA | 120 seconds |
| Prediction | 30 seconds |

The preprocessing and EDA functions use the configured pandas/numpy Lambda layer.

## Configuration Files

The JSON files in this directory contain selected deployment configuration details exported from the AWS environment.

Environment variables and sensitive configuration values are intentionally excluded.
