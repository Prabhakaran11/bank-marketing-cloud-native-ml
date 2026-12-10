# AWS Step Functions – DataOps Workflow

## Overview

The Bank Marketing DataOps workflow is orchestrated using AWS Step Functions.

The state machine automates the execution of the data preprocessing and Exploratory Data Analysis (EDA) pipeline.

## Workflow

The workflow consists of the following stages:

1. **Data Preprocessing:** Invokes the preprocessing AWS Lambda function to clean and transform the raw dataset stored in Amazon S3.
2. **EDA Processing:** Invokes the EDA AWS Lambda function to generate statistical summaries, correlation analysis, job subscription analysis, and feature rankings.
3. **Workflow Completion:** Tracks the execution status and output of the workflow.

## Configuration

| Property | Value |
|---|---|
| State Machine Name | BankMarketingDataOpsWorkflow |
| State Machine Type | Standard |
| AWS Region | ap-south-1 |
| Orchestration Service | AWS Step Functions |
| Trigger | Amazon EventBridge Scheduler |
| Configured Schedule | Every 2 minutes |

## Workflow Definition

`workflow-definition.json` contains the actual AWS Step Functions state machine definition exported from the deployed AWS environment.

## Monitoring

Workflow executions can be monitored through:

- AWS Step Functions execution history.
- Amazon CloudWatch logs and metrics.
- CloudWatch dashboard: `BankMarketing-Monitoring`

**Note:** The EventBridge schedule was disabled after the project demonstration to avoid unnecessary AWS costs.
