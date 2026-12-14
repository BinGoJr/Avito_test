"""Батчи и извлечение цены из выхода нейросети."""
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import BEGIN, IGNORE, INSIDE
from src.utils import DEVICE


def make_collate(pad_id: int):
    def collate(batch: list[dict]):
        width = max(len(w["ids"]) for w in batch)

        def pad(values, filler):
            return values + [filler] * (width - len(values))

        return (torch.tensor([pad(w["ids"], pad_id) for w in batch]),
                torch.tensor([pad([1] * len(w["ids"]), 0) for w in batch]),
                torch.tensor([pad(w["labels"], IGNORE) for w in batch]),
                batch)
    return collate


class ByLength:
    """Батчи из окон похожей длины: меньше паддинга, обучение быстрее."""

    def __init__(self, windows: list[dict], batch_size: int):
        self.lengths = [len(w["ids"]) for w in windows]
        self.batch_size = batch_size

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = sorted(range(len(self.lengths)),
                       key=lambda i: self.lengths[i] * random.uniform(0.9, 1.1))
        batches = [order[k:k + self.batch_size]
                   for k in range(0, len(order), self.batch_size)]
        random.shuffle(batches)
        return iter(batches)


@torch.no_grad()
def extract(model, windows: list[dict], texts: list[str], pad_id: int,
            batch_size: int, min_token_score: float) -> list[tuple[str, float]]:
    """Для каждого диалога вернуть лучший фрагмент и уверенность модели."""
    model.eval()
    best = [("NONE", 0.0)] * len(texts)
    loader = DataLoader(windows, batch_size=batch_size,
                        collate_fn=make_collate(pad_id))
    for ids, mask, _, batch in loader:
        logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits
        probabilities = logits.float().softmax(-1).cpu().numpy()
        for probs, window in zip(probabilities, batch):
            spans, current = [], None
            tokens = zip(window["offsets"], window["labels"])
            for k, ((start, end), label) in enumerate(tokens):
                score = 1 - probs[k, 0]
                if label == IGNORE or score < min_token_score:
                    current = None
                    continue
                new_price = probs[k, BEGIN] > probs[k, INSIDE]
                if current is None or (new_price and start > current[1]):
                    current = [start, end, []]
                    spans.append(current)
                current[1] = end
                current[2].append(score)
            text = texts[window["index"]]
            for start, end, scores in spans:
                # не обрывать ответ посередине слова или числа
                while start > 0 and text[start - 1].isalnum() and text[start].isalnum():
                    start -= 1
                while end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
                    end += 1
                fragment = text[start:end].strip(" \n\t?!,;:")
                score = float(np.mean(scores))
                if re.search(r"\w", fragment) and score > best[window["index"]][1]:
                    best[window["index"]] = (fragment, score)
    return best
