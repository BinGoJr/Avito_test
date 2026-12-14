"""Обучение. Сохраняет веса лучшей эпохи, пороги и метрики."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.data import encode, read_csv
from src.metrics import tune_thresholds
from src.models import ByLength, extract, make_collate
from src.utils import DEVICE, load_config, set_seed


def main() -> None:
    config = load_config()
    model_cfg, train_cfg, infer_cfg = config["model"], config["train"], config["inference"]
    set_seed(train_cfg["seed"])
    out = Path(config["output"]["model_dir"])
    out.mkdir(parents=True, exist_ok=True)

    source = {"pretrained_model_name_or_path": model_cfg["name"],
              "revision": model_cfg["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(**source, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        **source, num_labels=3).float().to(DEVICE)

    window = (model_cfg["max_length"], model_cfg["stride"])
    train_windows, _ = encode(read_csv(config["data"]["train"]), tokenizer,
                              *window, is_train=True)
    val = read_csv(config["data"]["val"])
    val_windows, val_texts = encode(val, tokenizer, *window)

    loader = DataLoader(train_windows,
                        batch_sampler=ByLength(train_windows, train_cfg["batch_size"]),
                        collate_fn=make_collate(tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"],
                                  weight_decay=train_cfg["weight_decay"])
    steps = len(loader) * train_cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(steps * train_cfg["warmup_share"]), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    print(f"устройство {DEVICE}, окон для обучения {len(train_windows)}")

    best_macro = -1.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for ids, mask, labels, _ in loader:
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE),
                             labels=labels.to(DEVICE)).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()

        found = extract(model, val_windows, val_texts, tokenizer.pad_token_id,
                        infer_cfg["batch_size"], infer_cfg["min_token_score"])
        macro, scores, thresholds = tune_thresholds(val, found,
                                                    infer_cfg["threshold_grid"])
        print(f"эпоха {epoch}  loss {total / len(loader):.4f}  val macro-F1 {macro:.4f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in scores.items()), flush=True)
        if macro > best_macro:
            best_macro = macro
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            report = {"epoch": epoch, "macro_f1": macro,
                      "f1": scores, "thresholds": thresholds}
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ГОТОВО. Лучший val macro-F1: {best_macro:.4f}. Модель: {out}")


if __name__ == "__main__":
    main()
