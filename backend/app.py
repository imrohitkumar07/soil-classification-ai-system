import io
import json
import os
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageStat
from torchvision import transforms

from backend.model_utils import IMAGE_SIZE, build_model, get_device, unpack_checkpoint
from backend.rules import get_soil_profile, recommend_crops


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
DEVICE = get_device()

DEFAULT_MODEL_NAME = os.getenv("MODEL_NAME", "mobilenet").lower()
DEFAULT_MODEL_PATHS = {
    "mobilenet": [
        PROJECT_DIR / "models" / "soil_mobilenet.pth",
        BASE_DIR / "models" / "soil_mobilenet.pth",
    ],
    "efficientnet": [
        PROJECT_DIR / "models" / "soil_efficientnet.pth",
        BASE_DIR / "models" / "soil_efficientnet.pth",
    ],
    "xception": [
        PROJECT_DIR / "models" / "soil_xception.pth",
        BASE_DIR / "models" / "soil_xception.pth",
    ],
}
DEFAULT_CLASSES_PATHS = [
    PROJECT_DIR / "models" / "class_names.json",
    BASE_DIR / "models" / "class_names.json",
]

# Confidence thresholds for interpretability.
CONFIDENCE_HIGH = 0.70
CONFIDENCE_LOW = 0.40
PATCH_GRID_STEPS = 3
PATCH_SIZE_RATIO = 0.6
PATCH_BLEND_WEIGHT = 0.55

image_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)

app = FastAPI(title="Soil Classification AI System", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")

MODEL = None
CLASS_NAMES: list[str] = []
MODEL_LOAD_ERROR = ""
MODEL_NAME_LOADED = ""
MODEL_PATH_LOADED = ""
MODEL_ACCURACY_HINT = None


def _read_class_names(model_path: Path, checkpoint_metadata: dict) -> list[str]:
    checkpoint_class_names = checkpoint_metadata.get("class_names")
    if isinstance(checkpoint_class_names, list) and checkpoint_class_names:
        return [str(item) for item in checkpoint_class_names]

    candidate_paths = [model_path.with_name("class_names.json"), *DEFAULT_CLASSES_PATHS]
    seen_paths = set()

    for path in candidate_paths:
        resolved_path = str(path.resolve())
        if resolved_path in seen_paths:
            continue
        seen_paths.add(resolved_path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not data:
                raise ValueError("class_names.json must contain a non-empty JSON array.")
            return [str(item) for item in data]

    raise FileNotFoundError("class_names.json not found in backend/models or models.")


def _find_model_path(model_name: str) -> Path:
    override = os.getenv("MODEL_PATH")
    if override:
        return Path(override)

    for path in DEFAULT_MODEL_PATHS.get(model_name, []):
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Checkpoint for '{model_name}' not found. Train a model and save it first."
    )


def _load_model() -> tuple[torch.nn.Module, list[str], str, str]:
    model_name = DEFAULT_MODEL_NAME
    model_path = _find_model_path(model_name)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict, checkpoint_metadata = unpack_checkpoint(checkpoint)

    checkpoint_model_name = checkpoint_metadata.get("model_name")
    if checkpoint_model_name and checkpoint_model_name.lower() != model_name:
        raise ValueError(
            f"Checkpoint {model_path} was saved for '{checkpoint_model_name}', not '{model_name}'."
        )

    class_names = _read_class_names(model_path, checkpoint_metadata)
    model = build_model(model_name, num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model, class_names, model_name, str(model_path)


def _top_predictions(probabilities: torch.Tensor, top_k: int = 3) -> list[dict]:
    top_scores, top_indices = torch.topk(probabilities, k=min(top_k, len(CLASS_NAMES)))
    output = []

    for score, index in zip(top_scores.tolist(), top_indices.tolist()):
        output.append(
            {
                "soil_type": CLASS_NAMES[index],
                "confidence": round(float(score), 6),
            }
        )

    return output


def _axis_positions(length: int, window_size: int, steps: int) -> list[int]:
    if length <= window_size or steps <= 1:
        return [0]

    max_offset = length - window_size
    positions = [round((max_offset * step) / (steps - 1)) for step in range(steps)]
    return list(dict.fromkeys(positions))


def _extract_patches(image: Image.Image) -> tuple[list[Image.Image], tuple[int, int]]:
    width, height = image.size
    patch_size = max(IMAGE_SIZE, int(min(width, height) * PATCH_SIZE_RATIO))
    patch_size = min(patch_size, min(width, height))

    x_positions = _axis_positions(width, patch_size, PATCH_GRID_STEPS)
    y_positions = _axis_positions(height, patch_size, PATCH_GRID_STEPS)
    patches: list[Image.Image] = []

    for top in y_positions:
        for left in x_positions:
            patches.append(image.crop((left, top, left + patch_size, top + patch_size)))

    return patches, (len(y_positions), len(x_positions))


def _confidence_level(score: float) -> str:
    """Return a human-readable confidence level label."""
    if score >= CONFIDENCE_HIGH:
        return "high"
    if score >= CONFIDENCE_LOW:
        return "medium"
    return "low"


def _calibrate_probabilities(image: Image.Image, probabilities: torch.Tensor) -> torch.Tensor:
    """Apply colour-based calibration to reduce known confusion pairs.

    Pairs handled:
      • Black Soil ↔ Red soil   (brightness / redness)
      • Peat Soil  ↔ Clay soil  (greenness / darkness)
    """
    adjusted = probabilities.clone()

    resized_image = image.resize((64, 64)).convert("RGB")
    mean_r, mean_g, mean_b = ImageStat.Stat(resized_image).mean
    brightness = (mean_r + mean_g + mean_b) / 3
    redness = mean_r - ((mean_g + mean_b) / 2)
    greenness = mean_g - ((mean_r + mean_b) / 2)

    # ── Black Soil ↔ Red soil ──────────────────────────────────────────
    if "Black Soil" in CLASS_NAMES and "Red soil" in CLASS_NAMES:
        black_idx = CLASS_NAMES.index("Black Soil")
        red_idx = CLASS_NAMES.index("Red soil")
        black_score = float(adjusted[black_idx].item())
        red_score = float(adjusted[red_idx].item())

        # Dark images with a close black-soil score → nudge toward Black Soil.
        if brightness < 70 and black_score + 0.12 >= red_score:
            boost = min(0.12, 0.05 + ((70 - brightness) / 400))
            adjusted[black_idx] += boost
            adjusted[red_idx] = max(adjusted[red_idx] - (boost * 0.6), 0.0)

        # Strong red tones with a close red-soil score → nudge toward Red soil.
        if redness > 20 and red_score + 0.10 >= black_score:
            boost = min(0.10, 0.04 + ((redness - 20) / 400))
            adjusted[red_idx] += boost
            adjusted[black_idx] = max(adjusted[black_idx] - (boost * 0.5), 0.0)

    # ── Peat Soil ↔ Clay soil ─────────────────────────────────────────
    if "Peat Soil" in CLASS_NAMES and "Clay soil" in CLASS_NAMES:
        peat_idx = CLASS_NAMES.index("Peat Soil")
        clay_idx = CLASS_NAMES.index("Clay soil")
        peat_score = float(adjusted[peat_idx].item())
        clay_score = float(adjusted[clay_idx].item())

        # Peat soil tends to be darker with a slight greenish/brownish hue.
        if brightness < 80 and greenness > 5 and peat_score + 0.10 >= clay_score:
            boost = min(0.08, 0.03 + ((80 - brightness) / 500))
            adjusted[peat_idx] += boost
            adjusted[clay_idx] = max(adjusted[clay_idx] - (boost * 0.5), 0.0)

        # Clay soil tends to be lighter grey.
        if brightness > 100 and greenness < 0 and clay_score + 0.10 >= peat_score:
            boost = min(0.08, 0.03 + ((brightness - 100) / 500))
            adjusted[clay_idx] += boost
            adjusted[peat_idx] = max(adjusted[peat_idx] - (boost * 0.5), 0.0)

    # Re-normalise.
    total = adjusted.sum()
    if float(total.item()) > 0:
        adjusted = adjusted / total

    return adjusted


def _predict_probabilities_for_images(images: list[Image.Image]) -> torch.Tensor:
    batch = torch.stack([image_transform(image) for image in images]).to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(batch)
        probabilities = torch.softmax(outputs, dim=1)

    for index, image in enumerate(images):
        probabilities[index] = _calibrate_probabilities(image, probabilities[index])

    return probabilities


def _patch_vote_summary(patch_probabilities: torch.Tensor, grid_shape: tuple[int, int]) -> dict:
    patch_predictions = torch.argmax(patch_probabilities, dim=1)
    vote_counts = torch.bincount(patch_predictions, minlength=len(CLASS_NAMES))
    total_patches = int(patch_predictions.size(0))
    top_votes, top_indices = torch.topk(vote_counts, k=min(3, len(CLASS_NAMES)))

    top_patch_votes = []
    for votes, index in zip(top_votes.tolist(), top_indices.tolist()):
        if votes <= 0:
            continue
        top_patch_votes.append(
            {
                "soil_type": CLASS_NAMES[index],
                "votes": int(votes),
                "vote_ratio": round(float(votes / total_patches), 4),
            }
        )

    winner_index = int(torch.argmax(vote_counts).item())
    winner_votes = int(vote_counts[winner_index].item())

    return {
        "grid_rows": grid_shape[0],
        "grid_cols": grid_shape[1],
        "patch_count": total_patches,
        "vote_winner": CLASS_NAMES[winner_index],
        "winner_votes": winner_votes,
        "winner_vote_ratio": round(float(winner_votes / total_patches), 4),
        "top_patch_votes": top_patch_votes,
    }


@app.on_event("startup")
def startup_event() -> None:
    global MODEL, CLASS_NAMES, MODEL_LOAD_ERROR, MODEL_NAME_LOADED, MODEL_PATH_LOADED, MODEL_ACCURACY_HINT
    try:
        MODEL, CLASS_NAMES, MODEL_NAME_LOADED, MODEL_PATH_LOADED = _load_model()
        checkpoint = torch.load(MODEL_PATH_LOADED, map_location="cpu")
        _, checkpoint_metadata = unpack_checkpoint(checkpoint)
        MODEL_ACCURACY_HINT = checkpoint_metadata.get("accuracy")
        MODEL_LOAD_ERROR = ""
    except Exception as exc:  # pragma: no cover
        MODEL = None
        CLASS_NAMES = []
        MODEL_LOAD_ERROR = str(exc)
        MODEL_NAME_LOADED = ""
        MODEL_PATH_LOADED = ""
        MODEL_ACCURACY_HINT = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if MODEL is not None else "error",
        "device": str(DEVICE),
        "model_loaded": MODEL is not None,
        "model_name": MODEL_NAME_LOADED,
        "model_path": MODEL_PATH_LOADED,
        "supported_classes": CLASS_NAMES,
        "accuracy_hint": MODEL_ACCURACY_HINT,
        "error": MODEL_LOAD_ERROR,
    }


@app.get("/")
def home() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FileResponse(index_path)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {MODEL_LOAD_ERROR}")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload a valid image file.")

    raw_data = await file.read()

    try:
        image = Image.open(io.BytesIO(raw_data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    patch_images, patch_grid_shape = _extract_patches(image)
    probability_images = [image, *patch_images]

    probabilities = _predict_probabilities_for_images(probability_images)
    global_probabilities = probabilities[0]
    patch_probabilities = probabilities[1:]
    patch_average = patch_probabilities.mean(dim=0)
    # Blend whole-image context with local soil-texture evidence from patches.
    final_probabilities = ((1 - PATCH_BLEND_WEIGHT) * global_probabilities) + (
        PATCH_BLEND_WEIGHT * patch_average
    )
    final_probabilities = final_probabilities / final_probabilities.sum()
    confidence, prediction = torch.max(final_probabilities, dim=0)

    index = int(prediction.item())
    confidence_score = round(float(confidence.item()), 6)
    soil_type = CLASS_NAMES[index]
    soil_profile = get_soil_profile(soil_type)
    top_predictions = _top_predictions(final_probabilities)
    level = _confidence_level(confidence_score)
    patch_voting = _patch_vote_summary(patch_probabilities, patch_grid_shape)
    crop_recommendations = recommend_crops(
        soil_type=soil_type,
        moisture_level=soil_profile["moisture_level"],
        texture=soil_profile["texture"],
    )

    return {
        "soil_type": soil_type,
        "texture": soil_profile["texture"],
        "moisture_level": soil_profile["moisture_level"],
        "confidence_score": confidence_score,
        "confidence_level": level,
        "low_confidence": level == "low",
        "prediction_method": "patch_voting_blend",
        "global_prediction": CLASS_NAMES[int(torch.argmax(global_probabilities).item())],
        "global_confidence_score": round(float(torch.max(global_probabilities).item()), 6),
        "top_3_soil_predictions": top_predictions,
        "patch_voting": patch_voting,
        "top_3_crop_recommendations": crop_recommendations,
    }
