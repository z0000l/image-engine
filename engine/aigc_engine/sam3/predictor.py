"""SAM 3 image segmentation by a text prompt: `Sam3Predictor` from mlx-vlm 0.8.3 (MIT), models/sam3/generate.py,
without the video tracking. What it makes of the model's numbers is the same for the model's PyTorch twin
(`pytorch/segment.py`), so MLX is asked for only where its model runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    """Single detection result."""

    boxes: np.ndarray  # (N, 4) xyxy format
    masks: np.ndarray  # (N, H, W) binary masks
    scores: np.ndarray  # (N,) confidence scores
    labels: Optional[List[str]] = None
    track_ids: Optional[np.ndarray] = None  # (N,) stable IDs for color consistency



class Sam3Predictor:
    """Image-level segmentation predictor."""

    def __init__(self, model, processor, score_threshold: float = 0.5):
        self.model = model
        self.processor = processor
        self.score_threshold = score_threshold
        self._text_cache = {}  # prompt -> (inputs_embeds, attention_mask)

    def _get_input_embeddings(self, text_prompt: str):
        """Get text features, using cache if same prompt was seen before."""
        import mlx.core as mx

        if text_prompt not in self._text_cache:
            text_inputs = self.processor.preprocess_text(text_prompt)
            input_ids = mx.array(text_inputs["input_ids"])
            attention_mask = mx.array(text_inputs["attention_mask"])
            inputs_embeds, attention_mask = self.model.get_input_embeddings(
                input_ids, attention_mask
            )
            self._text_cache[text_prompt] = (inputs_embeds, attention_mask)
        return self._text_cache[text_prompt]

    def predict(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        boxes: Optional[np.ndarray] = None,
        score_threshold: Optional[float] = None,
    ) -> DetectionResult:
        """Run detection + segmentation on a single image.

        Text encoding is cached — repeated calls with the same prompt
        skip the text encoder entirely (~10ms saved per call).

        Args:
            image: PIL Image or numpy array (H, W, 3)
            text_prompt: text description of objects to detect
            boxes: optional (N, 4) box prompts in xyxy format
            score_threshold: confidence threshold (default: self.score_threshold)
        Returns:
            DetectionResult with boxes, masks, and scores
        """
        import mlx.core as mx

        threshold = score_threshold or self.score_threshold

        # Preprocess image
        inputs = self.processor.preprocess_image(image)
        pixel_values = mx.array(inputs["pixel_values"])

        # Get cached text features
        inputs_embeds, attention_mask = self._get_input_embeddings(text_prompt)

        box_input = None
        if boxes is not None:
            boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            if isinstance(image, Image.Image):
                img_w, img_h = image.size
            else:
                img_h, img_w = image.shape[:2]
            x1 = boxes_arr[:, 0] / img_w
            y1 = boxes_arr[:, 1] / img_h
            x2 = boxes_arr[:, 2] / img_w
            y2 = boxes_arr[:, 3] / img_h
            cxcywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=-1)
            box_input = mx.array(cxcywh)[None]

        # Run detection (text encoding skipped via cache)
        outputs = self.model.detect(
            pixel_values,
            attention_mask=attention_mask,
            boxes=box_input,
            inputs_embeds=inputs_embeds,
        )
        mx.eval(outputs)

        # Post-process
        return self._postprocess(
            outputs,
            image_size=(
                image.size if isinstance(image, Image.Image) else image.shape[:2]
            ),
            threshold=threshold,
        )

    def look(self, image):
        """What `clicked` needs of `image` (RGB): the backbone's features."""
        import mlx.core as mx

        features = self.model.detector_model.vision_encoder.backbone(
            mx.array(self.processor.preprocess_image(image)["pixel_values"]))
        mx.eval(features)
        return features

    def clicked(self, features, points):
        """The masks around `points` ([x, y, positive], x and y from 0 to 1 across the picture): their logits (three,
        height, width) and how good each is."""
        import mlx.core as mx

        grid = self.model.tracker_model.prompt_encoder.image_embedding_size[0]
        coords = mx.array([[[x * grid - 0.5, y * grid - 0.5] for x, y, _ in points]], dtype=mx.float32)
        labels = mx.array([[1 if positive else 0 for _, _, positive in points]], dtype=mx.int32)
        result = self.model.track_step(features, [], prompt_points=(coords, labels), multimask_output=True)
        mx.eval(result["pred_masks"])
        return tuple(np.array(result[name][0], dtype=np.float32) for name in ("pred_masks", "iou_scores"))

    def _postprocess(
        self,
        outputs: Dict[str, mx.array],
        image_size: Tuple[int, int],
        threshold: float = 0.5,
    ) -> DetectionResult:
        """Post-process model outputs into final detections."""
        pred_logits = np.array(outputs["pred_logits"][0])  # (Q,) or (Q, 1)
        pred_boxes = np.array(outputs["pred_boxes"][0])  # (Q, 4) xyxy
        pred_masks = np.array(outputs["pred_masks"][0])  # (Q, H_mask, W_mask)

        scores = _sigmoid(pred_logits).squeeze()  # (Q,)
        if "presence_logits" in outputs and outputs["presence_logits"] is not None:
            pres = _sigmoid(np.array(outputs["presence_logits"][0]))
            scores = scores * pres  # broadcast (Q,) * (1,)

        # Filter by score
        keep = scores > threshold
        scores = scores[keep]
        boxes = pred_boxes[keep]
        masks = pred_masks[keep]

        if len(scores) == 0:
            return DetectionResult(
                boxes=np.zeros((0, 4)),
                masks=np.zeros((0, *image_size[::-1])),
                scores=np.zeros((0,)),
            )

        # Boxes already in xyxy normalized format
        if isinstance(image_size, tuple) and len(image_size) == 2:
            W, H = image_size
        else:
            H, W = image_size

        # Scale boxes to image size
        boxes[:, [0, 2]] *= W
        boxes[:, [1, 3]] *= H
        boxes = np.clip(boxes, 0, max(H, W))
        boxes_xyxy = boxes

        # Resize masks to image size
        masks_resized = _resize_masks(masks, (H, W))
        masks_binary = (masks_resized > 0).astype(np.uint8)

        return DetectionResult(
            boxes=boxes_xyxy,
            masks=masks_binary,
            scores=scores,
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))




def _resize_masks(masks: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize masks to target size using bilinear interpolation."""
    from PIL import Image as PILImage

    H, W = target_size
    resized = []
    for mask in masks:
        pil_mask = PILImage.fromarray(mask.astype(np.float32))
        pil_mask = pil_mask.resize((W, H), PILImage.BILINEAR)
        resized.append(np.array(pil_mask))
    return np.stack(resized) if resized else np.zeros((0, H, W))


