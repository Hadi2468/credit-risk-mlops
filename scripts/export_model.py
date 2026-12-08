import os
import shutil
import mlflow
from mlflow import MlflowClient

MODEL_NAME = "credit_risk"
OUT_DIR = "models/champion"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1 which version is champion?
version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version

# 2 load it from the registry
model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")

# 3 save it as a plain folder, with no Windows paths inside
shutil.rmtree(OUT_DIR, ignore_errors=True)
mlflow.xgboost.save_model(model, OUT_DIR)

# 4 remember which version it was
with open(os.path.join(OUT_DIR, "VERSION.txt"), "w") as f:
    f.write(str(version))

print(f"exported {MODEL_NAME} version {version} to {OUT_DIR}")