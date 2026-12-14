"""Чтение CSV и превращение диалогов в размеченные окна токенов."""
import json
import re

import pandas as pd

VERTICALS = {"Goods": "товары", "Transport": "транспорт",
             "Realty": "недвижимость", "Services": "услуги"}
IGNORE, OUTSIDE, BEGIN, INSIDE = -100, 0, 1, 2


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def render(vertical: str, payload: str) -> tuple[str, list[tuple[int, int]]]:
    """Склеить диалог в строку и вернуть границы реплик покупателя."""
    text, buyer = VERTICALS[vertical] + "\n", []
    for message in json.loads(payload):
        text += "П: " if message["side"] else "К: "
        body = message["text"].encode("utf-8", "replace").decode("utf-8")
        if not message["side"]:
            buyer.append((len(text), len(text) + len(body)))
        text += body + "\n"
    return text, buyer


def gold_spans(text: str, buyer: list, target: str) -> list[tuple[int, int]]:
    """Все вхождения эталонной цены в реплики покупателя."""
    if target == "NONE":
        return []
    pattern = re.escape(target)
    if target[0].isdigit():
        pattern = r"(?<!\d)(?<!\d[.,])" + pattern
    if target[-1].isdigit():
        pattern += r"(?![.,]?\d)"
    return [(start + m.start(), start + m.end())
            for start, end in buyer
            for m in re.finditer(pattern, text[start:end])]


def encode(frame: pd.DataFrame, tokenizer, max_length: int, stride: int,
           is_train: bool = False) -> tuple[list[dict], list[str]]:
    """Нарезать диалоги на окна. Метки: O, B (начало цены), I (продолжение)."""
    windows, texts, skipped = [], [], 0
    for index, row in enumerate(frame.itertuples()):
        text, buyer = render(row.vertical, row.payload)
        texts.append(text)
        gold = gold_spans(text, buyer, row.target) if is_train else []
        if is_train and row.target != "NONE" and not gold:
            skipped += 1  # цены нет у покупателя: на таком примере не учимся
            continue
        encoded = tokenizer(text, truncation=True, max_length=max_length,
                            stride=stride, return_overflowing_tokens=True,
                            return_offsets_mapping=True)
        for ids, offsets in zip(encoded["input_ids"], encoded["offset_mapping"]):
            labels = []
            for start, end in offsets:
                if end <= start or not any(start < b and end > a for a, b in buyer):
                    labels.append(IGNORE)
                    continue
                label = OUTSIDE
                for a, b in gold:
                    if start < b and end > a:
                        label = BEGIN if start <= a else INSIDE
                labels.append(label)
            windows.append({"index": index, "ids": ids,
                            "labels": labels, "offsets": offsets})
    if skipped:
        print("пропущено диалогов без цены у покупателя:", skipped)
    return windows, texts
