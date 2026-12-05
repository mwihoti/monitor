"""Room labelling with CLIP zero-shot classification, smoothed over time.

A single frame can be ambiguous (a dark IR frame, a close-up of a wall), so the
label is the majority vote over the last `window` predictions. This stops the
banner from flickering.
"""
from collections import Counter, deque
from typing import Optional, Sequence, Tuple

import numpy as np

ROOM_LABELS = [
    "a bedroom", "a living room", "a kitchen", "a bathroom", "an office",
    "a dining room", "a hallway", "a garage", "a laundry room", "a nursery",
]


def pretty(label: str) -> str:
    """'a living room' -> 'living room'."""
    for article in ("a ", "an "):
        if label.startswith(article):
            return label[len(article):]
    return label


class RoomClassifier:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32",
                 labels: Sequence[str] = ROOM_LABELS, window: int = 5):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.labels = list(labels)
        self.model = CLIPModel.from_pretrained(model_id).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        with torch.no_grad():
            inputs = self.processor(
                text=[f"a photo of {lbl}" for lbl in self.labels],
                return_tensors="pt", padding=True,
            )
            self.text_emb = self.model.get_text_features(**inputs)
            self.text_emb = self.text_emb / self.text_emb.norm(dim=-1, keepdim=True)
        self.history: deque = deque(maxlen=window)
