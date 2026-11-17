"""Stage 2: local Sapiens2 models and crop inference."""

import gc
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from core.paths import MODELS_DIR
from core.log import log

DEVICE = "cuda:0"
DTYPE = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
         else torch.float16)
VRAM_FRACTION = 0.90
MODEL_SPECS = {
    "seg": ("facebook/sapiens2-seg-0.4b",
            "449b3c5335e6722bb94990abdd1aa6e612432f22", MODELS_DIR / "sapiens2/seg-0.4b"),
    "pointmap": ("facebook/sapiens2-pointmap-0.4b",
                 "b7324eef041873fd127c53ca66f660eec4b73219", MODELS_DIR / "sapiens2/pointmap-0.4b"),
}
CHECKPOINTS = tuple(
    directory / name
    for _, _, directory in MODEL_SPECS.values()
    for name in ("config.json", "preprocessor_config.json", "model.safetensors")
)


def park_models(models):
    """Move dense weights to CPU and release the CUDA cache."""
    for record in models.values():
        record["model"].to("cpu")
    gc.collect()
    torch.cuda.empty_cache()


def _try_resident(models):
    try:
        for record in models.values():
            record["model"].to(DEVICE)
        return True
    except torch.cuda.OutOfMemoryError:
        return False


def load_models():
    from transformers import (
        AutoImageProcessor, Sapiens2ForPointmapEstimation, Sapiens2ForSemanticSegmentation,
    )

    # WSL can spill CUDA allocations into shared RAM without raising OOM.
    # Bound the allocator so it reclaims cached blocks within physical VRAM.
    fraction = min(VRAM_FRACTION, torch.cuda.get_per_process_memory_fraction(DEVICE))
    torch.cuda.set_per_process_memory_fraction(fraction, DEVICE)
    classes = {"seg": Sapiens2ForSemanticSegmentation, "pointmap": Sapiens2ForPointmapEstimation}
    models = {}
    for task, (_, _, directory) in MODEL_SPECS.items():
        models[task] = {
            "processor": AutoImageProcessor.from_pretrained(directory, local_files_only=True),
            "model": classes[task].from_pretrained(
                directory, local_files_only=True, dtype=DTYPE, attn_implementation="sdpa"
            ).eval(),
        }
    parking = not _try_resident(models)
    if parking:
        park_models(models)
        log("GPU memory limited; parking inactive models on CPU.")
    else:
        log("Keeping both Sapiens2 models on GPU.")
    return models, parking


@torch.inference_mode()
def predict(image, record, task):
    """BGR crop -> uint8 labels or float32 XYZ on the crop's pixel grid."""
    processor = record["processor"]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt").to(device=DEVICE, dtype=DTYPE)
    outputs = record["model"](**inputs)
    # Restore full crop resolution on CPU to leave VRAM for the decoder.
    if task == "seg":
        cpu = SimpleNamespace(logits=outputs.logits.float().cpu())
    else:
        cpu = SimpleNamespace(
            pointmaps=outputs.pointmaps.float().cpu(),
            scales=outputs.scales.float().cpu() if outputs.scales is not None else None,
        )
    del outputs, inputs
    size = image.shape[:2]
    if task == "seg":
        labels = processor.post_process_semantic_segmentation(cpu, target_sizes=[size])[0]
        return labels.numpy().astype(np.uint8)
    # The postprocessor removes padding and applies the predicted focal scale.
    points = processor.post_process_pointmap_estimation(
        cpu, source_sizes=[size], target_sizes=[size]
    )[0]["pointmap"]
    return points.permute(1, 2, 0).contiguous().numpy().astype(np.float32)


def predict_people(models, crops, parking):
    results = []
    for task in ("seg", "pointmap"):
        record = models[task]
        if parking:
            record["model"].to(DEVICE)
        results.append([predict(crop, record, task) for crop in crops])
        if parking:
            park_models({task: record})
    return results
