from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "gpt2"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

MAX_NEW_TOKENS = 100

TEMPERATURE = 0.8

TOP_K = 50

TOP_P = 0.95

REPETITION_PENALTY = 1.2
