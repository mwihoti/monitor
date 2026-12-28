"""Room labelling with CLIP zero-shot classification, smoothed over time.

A single frame can be ambiguous (a dark IR frame, a close-up of a wall), so the
label is the majority vote over the last `window` predictions. This stops the
banner from flickering.
"""
from collections import Counter, deque
from typing import Optional, Sequence, Tuple

import numpy as np

MIN_ROOM_CONFIDENCE = 0.5   # below this, the room is reported as unknown
ROOM_WINDOW = 12            # room votes over the last 12 readings (about a minute at 5 s)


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
                 labels: Sequence[str] = ROOM_LABELS, window: int = ROOM_WINDOW):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.labels = list(labels)
        self.model = CLIPModel.from_pretrained(model_id).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.text_emb = self.embed_text([f"a photo of {lbl}" for lbl in self.labels])
        self.history: deque = deque(maxlen=window)

    def embed_text(self, prompts: Sequence[str]):
        """Turn descriptions into vectors that pictures can be compared with."""
        with self.torch.no_grad():
            inputs = self.processor(text=list(prompts), return_tensors="pt", padding=True)
            emb = _embedding(self.model.get_text_features(**inputs))
            return emb / emb.norm(dim=-1, keepdim=True)

    def score(self, image_bgr: np.ndarray, text_emb) -> np.ndarray:
        """How well each description fits the picture, as probabilities."""
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))
        with self.torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            emb = _embedding(self.model.get_image_features(**inputs))
            emb = emb / emb.norm(dim=-1, keepdim=True)
            return (100.0 * emb @ text_emb.T).softmax(dim=-1)[0].numpy()

    def classify(self, frame_bgr: np.ndarray) -> Tuple[str, float]:
        """Return (label, confidence) for one frame, before smoothing."""
        from PIL import Image

        rgb = frame_bgr[:, :, ::-1]
        image = Image.fromarray(np.ascontiguousarray(rgb))
        with self.torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            img_emb = _embedding(self.model.get_image_features(**inputs))
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_emb @ self.text_emb.T).softmax(dim=-1)[0]
        idx = int(probs.argmax())
        return self.labels[idx], float(probs[idx])

    def update(self, frame_bgr: np.ndarray) -> Tuple[str, float]:
        """Classify a frame and return the smoothed (label, confidence)."""
        label, conf = self.classify(frame_bgr)
        self.history.append(label)
        return smooth(self.history), conf


def _embedding(out):
    """Newer transformers return a model output; older ones return the tensor itself."""
    return out if hasattr(out, "shape") else out.pooler_output


def accept_room(label: str, confidence: float, min_confidence: float = MIN_ROOM_CONFIDENCE) -> Optional[str]:
    """Return the room label only when the model is confident enough, otherwise None."""
    return label if confidence >= min_confidence else None


def smooth(history) -> str:
    """Majority vote over recent labels; ties go to the most recent label."""
    if not history:
        return "unknown"
    counts = Counter(history)
    best = max(counts.values())
    for lbl in reversed(history):
        if counts[lbl] == best:
            return lbl
    return history[-1]


def room_from_objects(counts: dict) -> Optional[str]:
    """Cheap cross-check: infer a room from detected objects, or None."""
    hints = [
        ({"bed"}, "bedroom"),
        ({"toilet", "sink"}, "bathroom"),
        ({"refrigerator", "oven"}, "kitchen"),
        ({"dining table", "chair"}, "dining room"),
        ({"couch", "tv"}, "living room"),
        ({"laptop", "keyboard", "desk"}, "office"),
    ]
    for needed, room in hints:
        if needed.issubset(counts):
            return room
    return None
