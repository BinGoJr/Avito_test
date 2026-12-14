"""Ошибки сохранённой модели на val по выбранной вертикали -> reports/errors.csv."""
import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.data import encode, read_csv
from src.metrics import apply_thresholds
from src.models import extract
from src.utils import DEVICE, load_config


def main() -> None:
    vertical = sys.argv[1] if len(sys.argv) > 1 else "Services"
    config = load_config()
    model_cfg, infer_cfg = config["model"], config["inference"]
    model_dir = Path(config["output"]["model_dir"])
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).float().to(DEVICE)

    val = read_csv(config["data"]["val"])
    val = val[val.vertical == vertical].reset_index(drop=True)
    windows, texts = encode(val, tokenizer, model_cfg["max_length"], model_cfg["stride"])
    found = extract(model, windows, texts, tokenizer.pad_token_id,
                    infer_cfg["batch_size"], infer_cfg["min_token_score"])
    val["predicted"] = apply_thresholds(val, found, report["thresholds"])
    val["score"] = [round(score, 3) for _, score in found]
    val["dialog"] = texts

    errors = val[val.target != val.predicted]
    none_target, none_pred = errors.target == "NONE", errors.predicted == "NONE"
    print(f"ошибок {len(errors)}: лишняя цена {none_target.sum()}, "
          f"пропуск {none_pred.sum()}, не тот текст {(~none_target & ~none_pred).sum()}")
    Path("reports").mkdir(exist_ok=True)
    errors[["chat_id", "target", "predicted", "score", "dialog"]].to_csv(
        "reports/errors.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
