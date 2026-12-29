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
    "hard plastic case": "case", "basket": "basket",
    "hat": "hat", "helmet": "helmet", "jacket": "jacket", "shoe": "shoe", "wrist watch": "watch",
    "cup": "cup", "mug": "cup", "drinking glass": "glass", "beer can": "can", "soda can": "can",
    "bottle": "bottle", "spray bottle": "bottle", "jar": "jar", "plate": "plate",
    "bowl": "bowl", "food": "food",
    "toy": "toy", "potted plant": "plant", "vase": "vase",
    "door": "door", "window": "window", "curtain": "curtain",
    "box": "box", "trash can": "bin", "refrigerator": "refrigerator", "oven": "oven",
    "microwave oven": "microwave", "gas stove": "stove", "cooking pot": "pot", "frying pan": "pan",
    "kettle": "kettle", "faucet": "tap", "dish rack": "dish rack", "knife": "knife",
    "spoon": "spoon", "fork": "fork",
    "towel": "towel", "washing machine": "washing machine",
    "sink": "sink", "toilet": "toilet", "cat": "cat", "dog": "dog",
    "bicycle": "bicycle", "bicycle handlebar": "bicycle", "bicycle saddle": "bicycle",
    "carved wooden door": "door", "light switch": "switch", "power socket": "socket",
    "electric cable": "cable", "mirror": "mirror", "carpet": "carpet",
    "broom": "broom", "bucket": "bucket", "ladder": "ladder", "umbrella": "umbrella",
    "iron": "iron", "hair dryer": "hair dryer", "water dispenser": "water dispenser",
    "scissors": "scissors", "coat hanger": "hanger", "guitar": "guitar", "ball": "ball",
}
