"""Stages 1-2: DensePose person detection and surface coordinates."""

import sys
import warnings

import torch

from core.paths import MODELS_DIR, PROJECT_ROOT

SOURCE = PROJECT_ROOT / "third_party/detectron2"
CONFIG = SOURCE / "projects/DensePose/configs/densepose_rcnn_R_50_FPN_s1x.yaml"
CHECKPOINT = MODELS_DIR / "densepose/model_final_162be9.pkl"
MODEL_URL = ("https://dl.fbaipublicfiles.com/densepose/"
             "densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl")
DEVICE = "cuda:0"
MIN_SCORE = 0.7
MIN_PERSON_HEIGHT = 0.25  # fraction of frame height, to skip distant spectators


def load_model():
    sys.path.insert(0, str(SOURCE / "projects/DensePose"))
    # Detectron2 scripts its box transforms at import time; this still works.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"`torch\.jit\.script` is deprecated\.",
            category=FutureWarning, module=r"torch\.jit\._script",
        )
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from densepose import add_densepose_config

    fraction = min(0.90, torch.cuda.get_per_process_memory_fraction(DEVICE))
    torch.cuda.set_per_process_memory_fraction(fraction, DEVICE)
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(str(CONFIG))
    cfg.MODEL.WEIGHTS = str(CHECKPOINT)
    cfg.MODEL.DEVICE = DEVICE
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = MIN_SCORE
    cfg.freeze()
    return DefaultPredictor(cfg)


@torch.inference_mode()
def predict(model, frame):
    from densepose.converters import ToChartResultConverter

    # Resample the dense outputs on CPU rather than expanding all charts in VRAM.
    instances = model(frame)["instances"].to("cpu")
    people = []
    for i in range(len(instances)):
        box = instances.pred_boxes.tensor[i]
        if float(box[3] - box[1]) < MIN_PERSON_HEIGHT * frame.shape[0]:
            continue
        result = ToChartResultConverter.convert(
            instances.pred_densepose[i], instances.pred_boxes[i:i + 1]
        )
        x, y = instances.pred_boxes.tensor[i, :2].int().tolist()
        height, width = result.labels.shape
        people.append({
            "box": (x, y, x + width, y + height),
            "score": float(instances.scores[i]),
            "labels": result.labels.numpy(),
            "uv": result.uv.permute(1, 2, 0).numpy(),
        })
    return people
