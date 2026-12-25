import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("DL/datasets", exist_ok=True)

logs = []

stages = ["BUILD", "TEST", "DEPLOY"]

for run_id in range(1, 501):

    failed = np.random.choice([0, 1], p=[0.65, 0.35])

    pipeline_logs = [
        ("BUILD", "INFO", "Build started"),
        ("BUILD", "INFO", "Dependencies installed"),
        ("TEST", "INFO", "Unit tests started")
    ]

    if failed:
        error_type = np.random.choice([
            "Database connection failed",
            "Connection timeout occurred",
            "Assertion error detected",
            "Memory limit exceeded",
            "Deployment failed"
        ])

        pipeline_logs.extend([
            ("TEST", "WARNING", "Test execution delayed"),
            ("TEST", "ERROR", error_type),
            ("BUILD", "ERROR", "Pipeline execution failed")
        ])

    else:
        pipeline_logs.extend([
            ("TEST", "INFO", "All unit tests passed"),
            ("BUILD", "INFO", "Build completed"),
            ("DEPLOY", "INFO", "Deployment successful")
        ])

    for step, (stage, level, message) in enumerate(pipeline_logs):

        logs.append({
            "pipeline_id": run_id,
            "step": step + 1,
            "stage": stage,
            "level": level,
            "message": message,
            "run_failed": failed
        })

df = pd.DataFrame(logs)

df.to_csv(
    "DL/datasets/pipeline_logs.csv",
    index=False
)

print("Dataset generated successfully!")
print("\nFirst 10 records:")
print(df.head(10))

print("\nTotal log records:", len(df))
print("Total pipeline runs:", df["pipeline_id"].nunique())

print("\nPipeline outcomes:")
print(df.groupby("pipeline_id")["run_failed"].first().value_counts())

print("\nDataset saved successfully!")
