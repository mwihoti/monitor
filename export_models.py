"""Build the fast OpenVINO models used by the live system. Run once, and again after
editing vocabulary.py:

  .venv/bin/python export_models.py

The first run downloads the YOLOE weights and a text encoder (about 280 MB) into models/build.
The live system never needs that folder, so it can be deleted afterwards.
"""
import io
import os
import pathlib
import shutil
import subprocess
import urllib.request
import zipfile

import depth
import holding
import moves
import vocabulary

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ROOT / "models"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
            "float16/1/face_landmarker.task")
FACE_PARTS = ("face_detector.tflite", "face_landmarks_detector.tflite", "face_blendshapes.tflite")
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/"
            "float16/1/gesture_recognizer.task")
HAND_PARTS = {"hand_landmarker.task": ["hand_landmarks_detector.tflite", "hand_detector.tflite"],     # zips in a zip
              "hand_gesture_recognizer.task": ["gesture_embedder.tflite", "canned_gesture_classifier.tflite"]}
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"
HOLDING_ID = "google/siglip2-base-patch16-224"
MOVES_NEEDS = ("torch==2.4.1", "torchvision==0.19.1", "numpy<2", "pytorchvideo==0.1.5", "setuptools<80", "openvino")
MOVES_SCRIPT = """
import sys
import openvino, torch, torchvision.transforms.functional as functional
sys.modules["torchvision.transforms.functional_tensor"] = functional    # an old name that pytorchvideo still uses
from pytorchvideo.models import hub
shape = [1, 3, int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[3])]
model = hub.x3d_s(pretrained=True).eval()
openvino.save_model(openvino.convert_model(model, example_input=torch.zeros(shape), input=shape), sys.argv[1])
"""
SIZE = (384, 640)   # height, width: matches the camera's 16:9 picture


def fetch_face_models() -> None:
    """Download the face networks (4 MB). OpenVINO reads them as they are."""
    target = MODELS / "face"
    target.mkdir(parents=True, exist_ok=True)
    if all((target / part).exists() for part in FACE_PARTS):
        return
    bundle = target / "bundle.zip"
    urllib.request.urlretrieve(FACE_URL, bundle)
    with zipfile.ZipFile(bundle) as z:
        for part in FACE_PARTS:
            (target / part).write_bytes(z.read(part))
    bundle.unlink()
    print("Ready:", target)


def fetch_hand_models() -> None:
    """Download the hand networks (8 MB used). OpenVINO reads them as they are."""
    target = MODELS / "hand"
    target.mkdir(parents=True, exist_ok=True)
    if all((target / part).exists() for parts in HAND_PARTS.values() for part in parts):
        return
    with urllib.request.urlopen(HAND_URL) as reply:
        bundle = zipfile.ZipFile(io.BytesIO(reply.read()))
    for inner, parts in HAND_PARTS.items():
        with zipfile.ZipFile(io.BytesIO(bundle.read(inner))) as z:
            for part in parts:
                (target / part).write_bytes(z.read(part))
    print("Ready:", target)


def export_depth_model() -> None:
    """Build the model behind the 3D views (50 MB, downloads 100 MB)."""
    if depth.MODEL.exists():
        return
    import openvino
    import torch
    from transformers import AutoModelForDepthEstimation

    class Plain(torch.nn.Module):
        """Takes a picture and returns only the depth."""

        def __init__(self):
            super().__init__()
            self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).eval()

        def forward(self, picture):
            return self.model(pixel_values=picture).predicted_depth

    shape = [1, 3, *depth.SIZE]
    with torch.no_grad():
        model = openvino.convert_model(Plain(), example_input=torch.zeros(shape), input=shape)
    depth.MODEL.parent.mkdir(parents=True, exist_ok=True)
    openvino.save_model(model, depth.MODEL)     # as 16-bit numbers, half the size
    print("Ready:", depth.MODEL.parent)


def export_holding_model() -> None:
    """Build the model that sees what a hand holds (180 MB, downloads 1.5 GB once). The descriptions are
    turned into vectors here, so that the live system doesn't need the model's larger half."""
    if holding.MODEL.exists() and holding.WORDS.exists():
        return
    import numpy as np
    import openvino
    import torch
    from transformers import AutoModel, AutoProcessor

    model, processor = AutoModel.from_pretrained(HOLDING_ID).eval(), AutoProcessor.from_pretrained(HOLDING_ID)

    def vector(texts) -> np.ndarray:
        words = processor(text=list(texts), return_tensors="pt", padding="max_length", max_length=64)
        with torch.no_grad():
            out = model.get_text_features(**words)
        out = (out if hasattr(out, "shape") else out.pooler_output).numpy()
        return holding.direction(out / np.linalg.norm(out, axis=1, keepdims=True))

    class Plain(torch.nn.Module):
        """Takes a picture and returns only its vector."""

        def __init__(self):
            super().__init__()
            self.model = model.vision_model

        def forward(self, picture):
            return self.model(pixel_values=picture).pooler_output

    holding.FOLDER.mkdir(parents=True, exist_ok=True)
    things = [vector([f"a hand holding {w}", f"a person holding {w}", f"a photo of {w}"]) for w in holding.HELD]
    names = [name or word for word, name in holding.HELD.items()]
    np.savez(holding.WORDS, things=np.array(things + [vector(holding.EMPTY)]), names=np.array(names + ["nothing"]),
             eating=vector(holding.EATS) - vector(holding.RESTS))
    shape = [1, 3, holding.CLOSE_UP, holding.CLOSE_UP]
    with torch.no_grad():
        openvino.save_model(openvino.convert_model(Plain(), example_input=torch.zeros(shape), input=shape), holding.MODEL)
    print("Ready:", holding.FOLDER)


def export_moves_model() -> None:
    """Build the video model that recognises dancing (8 MB). Its library doesn't work with new versions of Python
    and PyTorch, so uv makes a throwaway environment with old ones, which downloads about 300 MB."""
    if moves.MODEL.exists():
        return
    if shutil.which("uv") is None:
        print("Skipped the video model, which recognises dancing: it needs uv (https://docs.astral.sh/uv)")
        return
    moves.MODEL.parent.mkdir(parents=True, exist_ok=True)
    needs = [word for need in MOVES_NEEDS for word in ("--with", need)]
    subprocess.run(["uv", "run", "--isolated", "--no-project", "--python", "3.11", "--index",
                    "https://download.pytorch.org/whl/cpu", *needs, "python", "-c", MOVES_SCRIPT,
                    str(moves.MODEL), str(moves.PICTURES), str(moves.SIZE)], check=True)
    print("Ready:", moves.MODEL.parent)


def main() -> None:
    from ultralytics import YOLO, YOLOE

    export_depth_model()
    export_holding_model()
    export_moves_model()
    fetch_face_models()
    fetch_hand_models()
    build = MODELS / "build"
    build.mkdir(parents=True, exist_ok=True)
    os.chdir(build)     # ultralytics downloads into the current folder
    if not pathlib.Path("yolo11n-pose.pt").exists() and (ROOT / "yolo11n-pose.pt").exists():
        shutil.copy(ROOT / "yolo11n-pose.pt", ".")

    objects = YOLOE("yoloe-26s-seg.pt")
    objects.set_classes(list(vocabulary.PROMPTS))
    for name, model in (("objects", objects), ("pose", YOLO("yolo11n-pose.pt")), ("body", YOLO("yolo26m-pose.pt"))):
        exported = pathlib.Path(model.export(format="openvino", imgsz=SIZE, verbose=False))
        target = MODELS / f"{name}_openvino_model"
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(exported), target)
        print("Ready:", target)


if __name__ == "__main__":
    main()
