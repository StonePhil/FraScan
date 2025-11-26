# src/retrain_pipeline.py
# Run this every day/week automatically via cron/Airflow
import subprocess
subprocess.run(["python", "src/train.py"])
print("Model successfully retrained with latest data!")