"""TrashNet waste sorting: a single-file Streamlit app.

Rebuilds the MobileNetV3-Large classifier from the TrashNet notebook, loads a
checkpoint from models/, and predicts one of six waste classes for an uploaded photo.
Everything runs in this one process: no API, no second server.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MODELS_DIR = Path(__file__).resolve().parent / "models"

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

CHECKPOINT_HINT = (
    "Put the trained checkpoint (`mobilenet_trashnet_best.pth`) in the `models/` "
    "folder next to `app.py`, then reload this page."
)


class CheckpointError(Exception):
    """A problem with the checkpoint file. The message is shown to the user as it is."""


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def _state_dict_from_dict(obj: dict):
    """Return the flat tensor dict inside a state_dict, or inside a small wrapper dict."""
    if not obj:
        return None
    if all(torch.is_tensor(value) for value in obj.values()):
        return obj
    for key in ("state_dict", "model_state_dict", "model_state", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
            return inner
    return None


def _strip_module_prefix(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :] if key.startswith("module.") else key: value
                for key, value in state_dict.items()}
    return state_dict


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text)


def _module_out_features(module: nn.Module) -> int:
    head = getattr(module, "classifier", None)
    if head is None:
        raise CheckpointError(
            "The saved model has no `classifier` head, so it is not the MobileNetV3 "
            "classifier from the notebook."
        )
    for layer in reversed(list(head.modules())):
        if isinstance(layer, nn.Linear):
            return int(layer.out_features)
    raise CheckpointError("Could not find a Linear head inside the saved model.")


def _model_from_state_dict(state_dict: dict):
    head_weight = state_dict.get("classifier.3.weight")
    trunk_weight = state_dict.get("classifier.0.weight")
    if head_weight is None or trunk_weight is None:
        raise CheckpointError(
            "This file holds tensors but not a MobileNetV3 classifier: the keys "
            "`classifier.0.weight` and `classifier.3.weight` are missing."
        )

    num_classes = int(head_weight.shape[0])
    if num_classes != len(CLASS_NAMES):
        raise CheckpointError(
            f"This checkpoint outputs {num_classes} classes, but this app expects "
            f"{len(CLASS_NAMES)} ({', '.join(CLASS_NAMES)})."
        )

    hidden = int(trunk_weight.shape[0])
    if hidden == 1280:
        model, label = models.mobilenet_v3_large(weights=None), "MobileNetV3-Large"
    elif hidden == 1024:
        model, label = models.mobilenet_v3_small(weights=None), "MobileNetV3-Small"
    else:
        raise CheckpointError(
            f"Unrecognised MobileNetV3 width ({hidden} features in `classifier.0`)."
        )

    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(
            "The checkpoint does not fit the MobileNetV3 architecture this app builds: "
            + _first_line(exc)
        ) from exc
    return model, label


def load_checkpoint(path: Path):
    """Load either a plain state_dict or a whole pickled nn.Module. Returns (model, description)."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file, wrong torch version, missing class
        raise CheckpointError(
            f"`models/{path.name}` could not be read by torch ({type(exc).__name__}). "
            "Re-export it from the notebook and upload it again."
        ) from exc

    if isinstance(obj, nn.Module):
        num_classes = _module_out_features(obj)
        if num_classes != len(CLASS_NAMES):
            raise CheckpointError(
                f"The saved model outputs {num_classes} classes, but this app expects "
                f"{len(CLASS_NAMES)} ({', '.join(CLASS_NAMES)})."
            )
        obj.eval()
        return obj, f"full saved model ({type(obj).__name__})"

    state_dict = _state_dict_from_dict(obj) if isinstance(obj, dict) else None
    if state_dict is None:
        raise CheckpointError(
            "This file is neither a state_dict nor a saved model. Save the weights with "
            "`torch.save(model.state_dict(), path)` or `torch.save(model, path)`."
        )

    state_dict = _strip_module_prefix(state_dict)
    model, label = _model_from_state_dict(state_dict)
    model.eval()
    return model, f"{label} state_dict"


def find_checkpoint(models_dir: Path = MODELS_DIR):
    """Return the checkpoint to use: the newest .pth/.pt in models/, or None."""
    if not models_dir.is_dir():
        return None
    candidates = [
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


@st.cache_resource(show_spinner="Loading the model")
def cached_model(path_str: str, modified: float):
    return load_checkpoint(Path(path_str))


def predict(model: nn.Module, image: Image.Image) -> torch.Tensor:
    tensor = EVAL_TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    return torch.softmax(logits.squeeze(0), dim=0)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def about(loaded: str | None = None) -> None:
    st.markdown(
        """
**What this is.** A MobileNetV3-Large image classifier fine-tuned on TrashNet, a
research dataset of 2,527 photos of single pieces of waste, each shot on a plain
background. It sorts a photo into one of six classes: cardboard, glass, metal,
paper, plastic, trash.

**How it was trained.** ImageNet weights loaded, the backbone frozen, the last
linear layer replaced with a 6-class head, then the head trained for 5 epochs and
the last five feature blocks (`features[12:]`) plus the head fine-tuned for 8 more. Input is 224x224,
center crop from a 256px resize, ImageNet normalisation.

**How well it does.** 92.5% accuracy on a held-out 253-image split (80/10/10 of the
2,527 photos, seed 0). Per class recall: cardboard 1.00, glass 0.90, metal 0.90,
paper 0.87, plastic 0.98, trash 0.92. The trash class has only 137 photos in the
whole dataset, 13 of them in that test split, so its number is the least certain.

**What it is not.** It is not a general image classifier and not recycling advice.
It saw one object per photo, centered, on a plain background. A cluttered photo
from a kitchen bin, several objects at once, or a crumpled item half in shadow
will do worse than 92.5%. The label is the dataset's label, not your council's
rules: "plastic" here means the TrashNet plastic class, not "recyclable here".
"""
    )
    if loaded:
        st.caption(f"Loaded checkpoint: `models/{loaded}`.")


def main() -> None:
    st.set_page_config(page_title="TrashNet waste sorting", page_icon="♻️", layout="wide")

    st.title("TrashNet waste sorting")
    st.markdown(
        "Upload a photo of one piece of waste. The model sorts it into one of six "
        "classes: **cardboard, glass, metal, paper, plastic, trash**."
    )
    st.caption(
        "MobileNetV3-Large fine-tuned on TrashNet. Six-class waste sorting, not a "
        "general image classifier."
    )

    checkpoint = find_checkpoint()
    if checkpoint is None:
        st.error(f"No checkpoint found in `models/`. {CHECKPOINT_HINT}")
        with st.expander("About this model"):
            about()
        st.stop()

    try:
        model, description = cached_model(str(checkpoint), checkpoint.stat().st_mtime)
    except CheckpointError as exc:
        st.error(str(exc))
        st.caption(f"File: `models/{checkpoint.name}`")
        with st.expander("About this model"):
            about()
        st.stop()

    left, right = st.columns([1, 1.1], gap="large")

    image = None
    with left:
        upload = st.file_uploader(
            "Photo of one piece of waste",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be opened as an image. Try a JPEG or PNG.")
                image = None
        if image is not None:
            st.image(image, caption=f"Your photo ({image.width}x{image.height})", width=420)

    with right:
        if image is None:
            st.info("Add a photo to see the prediction.")
        else:
            probs = predict(model, image)
            order = torch.argsort(probs, descending=True).tolist()
            top = order[0]

            c1, c2 = st.columns(2)
            c1.metric("Top prediction", CLASS_NAMES[top])
            c2.metric("Confidence", f"{probs[top].item():.1%}")

            st.markdown("**All six classes**")
            for index in order:
                p = probs[index].item()
                bar, pct = st.columns([4, 1])
                bar.progress(p, text=CLASS_NAMES[index])
                pct.markdown(f"{p:.1%}")

    with st.expander("About this model"):
        about(f"{checkpoint.name} ({description})")

    st.divider()
    st.caption(
        "Data: TrashNet, Gary Thung and Mindy Yang, Stanford CS229 project, 2016. "
        "Six classes, 2,527 photos. Model: torchvision MobileNetV3-Large."
    )


if __name__ == "__main__":
    main()
