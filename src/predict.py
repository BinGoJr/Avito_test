"""Предсказания сохранённой моделью, без обучения."""
import json
from pathlib import Path

import pandas as pd
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.data import encode, read_csv
from src.metrics import apply_thresholds
from src.models import extract
from src.utils import DEVICE, load_config


def main() -> None:
    config = load_config()
    model_cfg, infer_cfg = config["model"], config["inference"]
    model_dir = Path(config["output"]["model_dir"])
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).float().to(DEVICE)

    test = read_csv(config["data"]["test"])
    windows, texts = encode(test, tokenizer, model_cfg["max_length"], model_cfg["stride"])
    found = extract(model, windows, texts, tokenizer.pad_token_id,
                    infer_cfg["batch_size"], infer_cfg["min_token_score"])
    predicted = apply_thresholds(test, found, report["thresholds"])

    out = Path(config["output"]["submission"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"chat_id": test.chat_id, "target_price": predicted}).to_csv(
        out, index=False, encoding="utf-8")
    print(f"записано {len(test)} строк в {out}")


if __name__ == "__main__":
    main()
