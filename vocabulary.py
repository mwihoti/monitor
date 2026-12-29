"""What the object detector looks for. Edit this list, then run export_models.py.

Each prompt is the wording given to the model; the value is the name shown on screen, so
several wordings can share one name.

The model always answers with the closest name it was given. Something that is common in the room
but missing here is therefore called something else: without "beer can", a can is a cup.
"""
PROMPTS = {
    "person": "person",
    "chair": "chair", "office chair": "chair", "chair headrest": "chair", "stool": "stool",
    "couch": "couch", "sofa": "couch", "bed": "bed",
    "pillow": "pillow", "grey fabric pillow": "pillow",
    "desk": "desk", "table": "table", "shelf": "shelf", "cabinet": "cabinet",
    "computer monitor": "screen", "back of a computer monitor": "screen",
    "television": "screen", "laptop": "laptop",
    "computer keyboard": "keyboard", "computer mouse": "mouse",
    "cell phone": "phone", "tablet computer": "tablet", "remote control": "remote",
    "printer": "printer", "wifi router": "router", "projector": "projector", "camera": "camera",
    "microphone": "microphone", "microphone stand": "microphone", "tripod": "tripod",
    "headphones": "headphones", "speaker": "speaker",
    "stack of paper": "papers", "sheet of paper": "papers", "book": "book", "notebook": "book",
    "pen": "pen", "marker pen": "pen",
    "whiteboard": "whiteboard", "picture frame": "picture", "poster": "picture", "clock": "clock",
    "neon sign": "neon light", "lamp": "lamp", "fan": "fan",
    "backpack": "backpack", "handbag": "bag", "plastic bag": "bag", "suitcase": "suitcase",
    "hat": "hat", "jacket": "jacket", "shoe": "shoe", "wrist watch": "watch",
    "cup": "cup", "bottle": "bottle", "plate": "plate", "bowl": "bowl", "food": "food",
    "rubber duck": "rubber duck", "potted plant": "plant",
    "door": "door", "window": "window", "curtain": "curtain",
    "box": "box", "trash can": "bin", "refrigerator": "refrigerator", "oven": "oven",
    "microwave oven": "microwave", "gas stove": "stove", "cooking pot": "pot", "frying pan": "pan",
    "kettle": "kettle", "faucet": "tap", "dish rack": "dish rack", "knife": "knife",
    "towel": "towel", "washing machine": "washing machine",
    "sink": "sink", "toilet": "toilet", "cat": "cat", "dog": "dog",
}
