import numpy as np

from src.metrics import f1_exact


def test_example_from_task():
    target = np.array(["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"], dtype=object)
    predicted = np.array(["13 тысяч", "1 лям", "8к", "NONE", "NONE"], dtype=object)
    assert abs(f1_exact(target, predicted) - 1 / 3) < 1e-9
