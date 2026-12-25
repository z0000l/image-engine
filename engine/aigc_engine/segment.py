"""Segmentation by words for editing a picture: SAM 3 (8-bit MLX, `models/sam3`) finds what a short English phrase names (the
person, clothes, skin, face) and returns it as one mask. About 1 GB; loaded on first use and kept, alongside MOSS.

The model code is mlx-vlm 0.8.3's (MIT), in `aigc_engine/sam3`; on a PC transformers' (`pytorch/segment.py`)."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from . import backends, paths

MODEL_DIR = paths.MODELS / "sam3"
THRESHOLD = 0.3
# At most this many things found are looked at again, the largest first.
REFINE = 8
# How far, in the squares SAM 3 draws its outlines in (288 along a picture's longer side), a coarse outline may lie off.
COARSE = 1.5


def _mlx_predictor(model_dir):
    import mlx.core as mx
    import mlx.nn as nn

    from .memory import clear_mlx_cache, configure_mlx_cache
    from .sam3.config import ModelConfig
    from .sam3.predictor import Sam3Predictor
    from .sam3.processing_sam3 import Sam3Processor
    from .sam3.sam3 import Model

    configure_mlx_cache(mx)
    clear_mlx_cache(mx)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = Model(ModelConfig.from_dict(config))
    weights = {}
    for file in sorted(model_dir.glob("model*.safetensors")):
        weights.update(mx.load(str(file)))
    if quantization := config.get("quantization"):
        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"],
                    mode=quantization.get("mode", "affine"),
                    class_predicate=lambda path, module: f"{path}.scales" in weights)
    model.load_weights(list(weights.items()), strict=False)
    del weights
    mx.eval(model.parameters())
    model.eval()
    clear_mlx_cache(mx)
    return Sam3Predictor(model, Sam3Processor.from_pretrained(str(model_dir)), score_threshold=THRESHOLD)


class Segmenter:
    def __init__(self, model_dir=MODEL_DIR):
        if backends.on_torch():
            from .pytorch.segment import Predictor

            self.predictor = Predictor(Path(model_dir), THRESHOLD)
        else:
            self.predictor = _mlx_predictor(Path(model_dir))

    def close(self):
        """Lets go of the model's memory (MLX does so by itself once nobody has the segmenter any more)."""
        close = getattr(self.predictor, "close", None)
        if close is not None:
            close()

    def mask(self, image, phrase, threshold=THRESHOLD):
        """Everything in `image` that `phrase` names, as one L mask the image's size (255 on it); all black when
        nothing is found. SAM 3 sees a picture at 1008 pixels square: in a large or long picture (a collage) each thing
        found is small and its outline coarse, so each is looked at again in a box around it (`REFINE`). That look
        only sharpens outlines: what it finds beside them is a neighbour cut off by the box (a white sleeve taken for
        the white glove next to it) and is left out."""
        image = image.convert("RGB")
        whole = self._mask(image, phrase, threshold)
        on = np.asarray(whole) > 127
        count, labels, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
        width, height = image.size
        out = on.copy()
        reach = round(COARSE * max(width, height) / 288)
        near = cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) > 0
        for i in sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:REFINE]:
            x, y, w, h, area = stats[i]
            if area < 0.001 * width * height:
                break
            box = (max(0, int(x - 0.2 * w) - 16), max(0, int(y - 0.2 * h) - 16), min(width, int(x + 1.2 * w) + 16),
                   min(height, int(y + 1.2 * h) + 16))
            if (box[2] - box[0]) * (box[3] - box[1]) > 0.5 * width * height:
                continue  # as large as the picture: SAM 3 saw it well enough
            box_labels = labels[box[1]:box[3], box[0]:box[2]]
            box_near = near[box[1]:box[3], box[0]:box[2]]
            again = np.zeros(box_labels.shape, bool)
            for found in self._found(image.crop(box), phrase, threshold):
                if 2 * np.count_nonzero(found & box_near) >= np.count_nonzero(found):
                    again |= found
            if np.count_nonzero(again & (box_labels == i)) < 0.3 * area:
                continue  # looked at closer, it was not found again: keep what was
            other = (box_labels > 0) & (box_labels != i)
            out[box[1]:box[3], box[0]:box[2]] = again | (other & out[box[1]:box[3], box[0]:box[2]])
        return Image.fromarray(out.astype(np.uint8) * 255)

    def _found(self, image, phrase, threshold):
        """Each thing one look finds, as a bool array of the picture's size."""
        result = self.predictor.predict(image, text_prompt=phrase, score_threshold=threshold)
        return [np.asarray(mask) > 0 for mask in result.masks]

    def _mask(self, image, phrase, threshold):
        width, height = image.size
        union = np.zeros((height, width), bool)
        for found in self._found(image, phrase, threshold):
            union |= found
        return Image.fromarray(union.astype(np.uint8) * 255)

    def instances(self, image, phrase, threshold=THRESHOLD):
        """Each thing `phrase` names, as its own L mask, from the left (by the middle of its box)."""
        image = image.convert("RGB")
        result = self.predictor.predict(image, text_prompt=phrase, score_threshold=threshold)
        order = np.argsort([(box[0] + box[2]) / 2 for box in result.boxes]) if len(result.boxes) else []
        return [Image.fromarray((np.asarray(result.masks[i]) > 0).astype(np.uint8) * 255) for i in order]

    def scored(self, image, phrase, threshold=THRESHOLD):
        """Each thing `phrase` names with how sure the model is of it, the surest first: `(score, mask)`, `mask` a
        bool array of the picture's size. For a part that scores low wherever it is (a chest under a coat): the caller
        passes a low `threshold` and takes the best."""
        result = self.predictor.predict(image.convert("RGB"), text_prompt=phrase, score_threshold=threshold)
        scores = [float(score) for score in result.scores]
        return [(scores[i], np.asarray(result.masks[i]) > 0) for i in np.argsort(scores)[::-1]]


class Selection:
    """Click selection: the picture's image features, kept while clicks come for the same picture."""

    def __init__(self, segmenter):
        self.segmenter = segmenter
        self.key = None
        self.features = None

    def masks(self, image, key, points):
        """Three masks around `points` ([x, y, positive] in the picture's pixels): from small to large (a part, the
        thing, all of it), each with its score. Positive points are in the selection, the others out of it."""
        predictor = self.segmenter.predictor
        image = image.convert("RGB")
        width, height = image.size
        if key != self.key:
            self.features = predictor.look(image)
            self.key = key
        logits, scores = predictor.clicked(self.features, [(x / width, y / height, positive)
                                                           for x, y, positive in points])
        out = []
        for logit, score in zip(logits, scores):
            # Upsampled as logits, then cut at 0: smooth edges where the low-resolution mask would be blocky.
            smooth = np.asarray(Image.fromarray(logit).resize((width, height), Image.BILINEAR))
            out.append((Image.fromarray(solid(smooth > 0)), float(score)))
        return sorted(out, key=lambda m: np.count_nonzero(np.asarray(m[0])))


def solid(selected):
    """A click's mask without its specks and pinholes: closed over gaps of about 1% of the picture, holes inside
    filled, blobs under 0.05% of the picture dropped. 0/255 uint8."""
    import cv2

    mask = selected.astype(np.uint8) * 255
    side = max(3, int(round(0.01 * max(mask.shape))) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    least = 0.0005 * mask.size
    cv2.drawContours(out, [c for c in contours if cv2.contourArea(c) >= least], -1, 255, thickness=cv2.FILLED)
    return out


def grown(mask, pixels):
    """`mask` grown by `pixels` all round."""
    side = 2 * max(0, int(pixels)) + 1
    return mask if side == 1 else mask.filter(ImageFilter.MaxFilter(side))
