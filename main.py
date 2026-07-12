"""Convenience entry point: download the data and train the models.

Individual steps:
    python src/data_loader.py   # download raw dataset to data/raw/
    python src/train.py         # train, tune, evaluate, save best pipeline
    notebooks/01_eda.ipynb      # exploratory data analysis
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from src.data_loader import download_dataset
from src.train import main as train_main

if __name__ == "__main__":
    download_dataset()
    train_main()
