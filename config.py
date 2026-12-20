import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("OULAD_PATH", os.path.join(BASE, "data", "oulad"))
ROOT = os.environ.get("RESULTS_DIR", os.path.join(BASE, "results"))
PIPELINE = os.environ.get("PIPELINE_FILE", os.path.join(BASE, "src", "1_data_and_models", "02_pipeline_training.py"))
