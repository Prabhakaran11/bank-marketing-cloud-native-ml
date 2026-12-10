# Bank Marketing Campaign Prediction – Cloud Native ML Application

## 1. Project Overview

This project implements a cloud-native machine learning application to predict whether a bank customer is likely to subscribe to a term deposit as part of a marketing campaign.

The solution uses AWS services to build an automated data preprocessing and Exploratory Data Analysis (EDA) pipeline, train a machine learning model, deploy prediction functionality, and expose application capabilities through REST APIs.

The project demonstrates how cloud services can be integrated to build, deploy, monitor, and access a machine learning application.

## 2. Business Problem

Banks conduct marketing campaigns to encourage customers to subscribe to term deposits. Identifying customers who are more likely to subscribe can help banks improve campaign targeting and resource utilization.

The objective of this project is to:

- Analyze historical bank marketing campaign data.
- Identify patterns and factors associated with customer subscriptions.
- Build a classification model to predict customer subscription.
- Deploy the model using AWS Lambda.
- Expose prediction and analytical information through API Gateway.
- Automate preprocessing and EDA using AWS Step Functions and EventBridge Scheduler.

## 3. Dataset

**Dataset:** Bank Marketing Dataset  
**Source:** [Kaggle – Bank Marketing Campaign Dataset](https://www.kaggle.com/code/janiobachmann/bank-marketing-campaign-opening-a-term-deposit/input?select=bank.csv)

Dataset details:

| Attribute | Value |
|---|---:|
| Total records | 11,162 |
| Total columns | 17 |
| Target variable | `deposit` |
| Missing values | 0 |
| Duplicate records | 0 |

The target variable indicates whether the customer subscribed to a term deposit:

- `yes` – Customer subscribed.
- `no` – Customer did not subscribe.

### Dataset Features

The dataset contains customer demographic information, financial details, campaign interaction attributes, and the target variable.

Key features include:

`age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`, and `deposit`.

The `duration` feature was excluded from model training to avoid target leakage, since call duration is not known before the marketing call is completed.

## 4. AWS Architecture

The application uses the following AWS services:

| AWS Service | Purpose |
|---|---|
| Amazon S3 | Stores raw data, processed data, reports, and model artifacts |
| AWS Lambda | Executes preprocessing, EDA, and prediction functions |
| AWS Step Functions | Orchestrates the DataOps workflow |
| Amazon EventBridge Scheduler | Triggers automated workflow execution |
| Amazon API Gateway | Exposes application functionality through HTTP APIs |
| Amazon CloudWatch | Monitors Lambda executions, errors, duration, and workflow metrics |

### Architecture Flow

1. The original dataset is uploaded to Amazon S3.
2. The preprocessing Lambda function reads the raw dataset and performs data cleaning and transformation.
3. The processed dataset is stored back in S3.
4. The EDA Lambda function generates analytical reports and feature rankings.
5. AWS Step Functions orchestrates the preprocessing and EDA workflow.
6. EventBridge Scheduler is configured to trigger the workflow at two-minute intervals.
7. The trained Random Forest model is stored in S3.
8. The prediction Lambda function loads the model and generates predictions.
9. API Gateway exposes prediction and analytical endpoints.
10. CloudWatch provides monitoring and execution visibility.

## 5. Data Preprocessing

The preprocessing pipeline performs the following operations:

- Reads the raw CSV file from Amazon S3.
- Checks and removes duplicate records.
- Handles missing values.
- Converts features into appropriate data types.
- Applies numerical feature scaling.
- Applies one-hot encoding to categorical variables.
- Preserves the semantic meaning of `pdays = -1`.
- Stores the processed dataset in Amazon S3.

The processed dataset contains 52 transformed features.

## 6. Exploratory Data Analysis (EDA)

The EDA pipeline generates analytical outputs and stores them in Amazon S3.

The generated reports include:

- Summary statistics.
- Missing-value analysis.
- Correlation matrix.
- Age-group subscription analysis.
- Job-category subscription rates.
- Feature importance ranking.
- EDA summary in JSON format.

### Key Observations

- The dataset contains 5,289 customers who subscribed and 5,873 who did not.
- The top features identified through mutual information analysis include `poutcome`, `month`, `contact`, `housing`, and `age`.
- Job-category subscription rates show relatively high subscription rates among students and retired customers.

**Note:** The feature ranking uses mutual information to measure statistical association with the target variable. It does not establish causation.

## 7. Machine Learning Model

Two classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest Classifier

### Model Training

- Training and testing split: 80:20
- Stratified sampling
- Training records: 8,929
- Testing records: 2,233
- Random state: 42
- Numerical features: StandardScaler
- Categorical features: OneHotEncoder

### Model Evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.6932 | 0.7326 |
| Precision | 0.7117 | 0.7628 |
| Recall | 0.5926 | 0.6323 |
| F1 Score | 0.6467 | 0.6915 |
| ROC-AUC | 0.7579 | 0.7888 |

### Selected Model

**Random Forest Classifier**

The Random Forest model was selected based on its better performance across the evaluated metrics.

Configuration:

- Number of trees: 300
- Maximum depth: 15
- Minimum samples split: 5
- Class weight: Balanced
- Random state: 42

The trained model and transformation details were exported to JSON format and stored in Amazon S3.

The custom JSON inference implementation was validated against the Scikit-learn model using the test dataset.

## 8. REST API Endpoints

The application exposes the following endpoints through Amazon API Gateway.

**Base URL:**

`https://g7cad9jic8.execute-api.ap-south-1.amazonaws.com`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks application availability |
| GET | `/summary` | Returns dataset summary and analytical information |
| GET | `/feature-importance` | Returns feature rankings based on mutual information |
| GET | `/job-analysis` | Returns subscription rates by job category |
| POST | `/predict` | Predicts whether a customer is likely to subscribe |

### Example Prediction Request

**POST** `/predict`

```json
{
  "age": 35,
  "job": "management",
  "marital": "married",
  "education": "tertiary",
  "default": "no",
  "balance": 1500,
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "day": 15,
  "month": "may",
  "campaign": 2,
  "pdays": -1,
  "previous": 0,
  "poutcome": "unknown"
}
```

### Example Prediction Response

```json
{
  "prediction": "yes",
  "deposit_probability": 0.5272
}
```

The prediction response includes the predicted class and estimated probability of subscription.

### API Validation

The API endpoints were tested for successful and unsuccessful requests.

| Test Scenario | Expected HTTP Status |
|---|---:|
| Health check | 200 |
| Dataset summary | 200 |
| Feature importance | 200 |
| Job analysis | 200 |
| Valid prediction request | 200 |
| Invalid numerical input | 400 |
| Missing required fields | 400 |

## 9. DataOps Automation

AWS Step Functions orchestrates the preprocessing and EDA pipeline.

The workflow consists of:

1. Data preprocessing.
2. EDA report generation.
3. Workflow execution status and monitoring.

Amazon EventBridge Scheduler was configured with a two-minute recurring schedule to trigger the workflow automatically.

This demonstrates automated and repeatable execution of the data processing pipeline.

**Cost management:** The scheduler was disabled after the demonstration to avoid unnecessary AWS charges. It can be enabled again when required.

## 10. Monitoring and Logging

Amazon CloudWatch is used to monitor application execution and workflow performance.

A CloudWatch dashboard named `BankMarketing-Monitoring` was created with the following widgets:

- Lambda Invocations
- Lambda Errors
- Lambda Execution Duration
- Step Functions Successful Executions
- Step Functions Failed Executions
- Step Functions Total Executions

CloudWatch logs provide visibility into Lambda execution and help identify failures during processing and prediction.

## 11. AWS Deployment Details

| Component | Configuration |
|---|---|
| AWS Region | Asia Pacific (Mumbai) – `ap-south-1` |
| S3 Bucket | `bank-marketing-ml-project-2026` |
| Preprocessing Lambda | `bank-marketing-preprocessing` |
| EDA Lambda | `bank-marketing-eda` |
| Prediction Lambda | `bank-marketing-prediction` |
| Step Functions | `BankMarketingDataOpsWorkflow` |
| API Gateway | `bank-marketing-prediction-api` |
| CloudWatch Dashboard | `BankMarketing-Monitoring` |

## 12. Repository Structure

The repository contains the source code and configuration files required to understand the implementation.

```text
bank-marketing-cloud-native-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── api/
│   ├── sample_requests.json
│   └── sample_responses.json
│
├── preprocessing/
│   └── lambda_function.py
│
├── eda/
│   └── lambda_function.py
│
├── prediction/
│   └── lambda_function.py
│
├── ml/
│   └── train_model.py
│
├── model/
│   └── model.json
│
├── lambda-config/
│   ├── README.md
│   ├── preprocessing-config.json
│   ├── eda-config.json
│   └── prediction-config.json
│
├── step-function/
│   ├── README.md
│   └── workflow-definition.json
│
├── scheduler/
│   ├── README.md
│   └── scheduler-config.json
│
├── docs/
│   └── architecture.png
│
└── screenshots/
    ├── s3-bucket.png
    ├── step-functions-execution.png
    ├── api-testing.png
    ├── prediction-response.png
    └── cloudwatch-dashboard.png
```

*Note: The structure above is illustrative. Update it to reflect the actual files committed to this repository.*

## 13. Limitations and Future Enhancements

Potential improvements include:

- Experimenting with additional classification algorithms.
- Hyperparameter optimization and model tuning.
- Improving model explainability using SHAP.
- Adding authentication and authorization to prediction APIs.
- Implementing CI/CD for automated deployment.
- Adding more detailed monitoring and alerting.
- Evaluating model performance on new campaign data.

## 14. Conclusion

This project demonstrates an end-to-end cloud-native machine learning application using AWS services.

It integrates data ingestion, preprocessing, exploratory data analysis, workflow orchestration, machine learning model deployment, API-based prediction, and cloud monitoring.

The implementation demonstrates how cloud-native services can be combined to build an automated, scalable, and accessible machine learning solution for bank marketing campaign prediction.

---
