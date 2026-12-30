"""Room labelling with CLIP zero-shot classification, smoothed over time.

A single frame can be ambiguous (a dark IR frame, somebody standing in front of the camera), so
the scores are averaged over the last `window` readings. This stops the banner from flickering.
"""
from collections import Counter, deque
from typing import Collection, Optional, Sequence, Tuple

import numpy as np

MIN_ROOM_CONFIDENCE = 0.5   # below this, the room is reported as unknown
KEEP_CONFIDENCE = 0.35      # a room that is already known is kept down to this
NIGHT_CONFIDENCE = 0.75     # without colours another room has to be this certain to replace a known one
HINT_WEIGHT = 4.0           # a room that fits the objects in it counts this many times
ROOM_WINDOW = 4             # readings averaged: the last minute at one per 15 s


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

    def embed_image(self, image_bgr: np.ndarray) -> np.ndarray:
        """Turn a picture into a vector that descriptions can be compared with."""
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))
        with self.torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            emb = _embedding(self.model.get_image_features(**inputs))[0].numpy()
        return emb / np.linalg.norm(emb)

    def score(self, image_bgr: np.ndarray, text_emb) -> np.ndarray:
        """How well each description fits the picture, as probabilities."""
        fit = 100.0 * np.asarray(text_emb) @ self.embed_image(image_bgr)
        fit = np.exp(fit - fit.max())
        return fit / fit.sum()

    def update(self, frame_bgr: np.ndarray, hint: Optional[str] = None) -> Tuple[str, float]:
        """Classify a frame and return the smoothed (label, confidence). `hint` is the room that
        the objects in view point to."""
        self.history.append(weigh(self.labels, self.score(frame_bgr, self.text_emb), hint))
        return strongest(self.labels, self.history)


def _embedding(out):
    """Newer transformers return a model output; older ones return the tensor itself."""
    return out if hasattr(out, "shape") else out.pooler_output


def accept_room(label: str, confidence: float, min_confidence: float = MIN_ROOM_CONFIDENCE) -> Optional[str]:
    """Return the room label only when the model is confident enough, otherwise None."""
    return label if confidence >= min_confidence else None


def weigh(labels: Sequence[str], scores: np.ndarray, hint: Optional[str]) -> np.ndarray:
    """Raise the score of the room that fits the objects. A tiled kitchen looks like a laundry
    room to CLIP, but not when there is a microwave in it."""
    weights = np.array([HINT_WEIGHT if pretty(label) == hint else 1.0 for label in labels])
    return scores * weights / (scores * weights).sum()


def strongest(labels: Sequence[str], history) -> Tuple[str, float]:
    """The label with the highest average score over the readings, and that score."""
    average = np.mean(list(history), axis=0)
    best = int(average.argmax())
    return labels[best], float(average[best])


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


def room_from_objects(counts: Collection[str]) -> Optional[str]:
    """Cheap cross-check: infer a room from detected objects, or None."""
    hints = [
        ({"bed"}, "bedroom"),
        ({"toilet"}, "bathroom"),
        *(({label}, "kitchen") for label in ("microwave", "stove", "refrigerator", "oven", "pot")),
        ({"washing machine"}, "laundry room"),
        ({"dining table", "chair"}, "dining room"),
        ({"couch", "tv"}, "living room"),
        ({"couch", "screen"}, "living room"),
        ({"laptop", "keyboard", "desk"}, "office"),
        ({"screen", "whiteboard"}, "office"),
        ({"screen", "microphone"}, "office"),
    ]
    for needed, room in hints:
        if needed.issubset(counts):
            return room
    return None
