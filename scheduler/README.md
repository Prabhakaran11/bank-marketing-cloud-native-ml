# Amazon EventBridge Scheduler

## Overview

Amazon EventBridge Scheduler is used to automate the execution of the Bank Marketing DataOps workflow.

It triggers the AWS Step Functions state machine at a configured recurring interval.

## Configuration

| Property | Value |
|---|---|
| Scheduler Name | bank-marketing-two-minute-schedule |
| AWS Service | Amazon EventBridge Scheduler |
| Schedule Expression | rate(2 minutes) |
| Timezone | Asia/Calcutta |
| Target | AWS Step Functions |
| Target Workflow | BankMarketingDataOpsWorkflow |

## Execution Flow

1. EventBridge Scheduler triggers the configured target.
2. AWS Step Functions starts the DataOps workflow.
3. The preprocessing Lambda function processes the dataset.
4. The EDA Lambda function generates analytical reports.
5. Execution status is available through Step Functions and CloudWatch.

## Cost Management

The scheduler was configured and demonstrated with a two-minute recurring schedule.

It was disabled after the demonstration to avoid unnecessary AWS charges.

The exported `scheduler-config.json` contains the actual deployed scheduler configuration.
