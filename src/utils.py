"""Конфигурация, устройство и фиксация случайности."""
import os
import random

import numpy as np
import torch
import yaml

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_config(path: str | None = None) -> dict:
    """Путь можно задать переменной окружения CONFIG."""
    path = path or os.getenv("CONFIG", "configs/config.yaml")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
