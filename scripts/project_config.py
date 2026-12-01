from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
RESULTS = ROOT / "results"
MODEL_PATH = MODEL_DIR / "pathovision.keras"
LABEL_PATH = MODEL_DIR / "class_labels.json"
IMAGE_SIZE = (64, 64)
SEED = 42
TISSUE_CLASSES = {
    "colon_aca": "Colon - adenocarcinoma",
    "colon_n": "Colon - benign",
    "lung_aca": "Lung - adenocarcinoma",
    "lung_n": "Lung - benign",
    "lung_scc": "Lung - squamous cell carcinoma",
}
