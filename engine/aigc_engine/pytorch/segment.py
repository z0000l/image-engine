"""SAM 3 on a PC's graphics card: the PyTorch model of transformers with the Mac's weights (`models/sam3`)."""

import json

import numpy as np
import torch

from ..sam3.predictor import Sam3Predictor
from ..sam3.processing_sam3 import Sam3Processor
from . import device as devices
from .attention import fused
from .checkpoint import Shards
from .foreign import fill, without_weights
from .residency import Whole, shared

# Beside the weights: 200 masks; and where the card has no fused kernel, the attention of 5184 patches to each other,
# once as scores and once as shares.
WORK, WRITTEN_OUT = 2 * devices.GB, 2 * 16 * 5184**2 * 4


class _Model(torch.nn.Module):
    def __init__(self, config):
        from transformers import Sam3Config, Sam3Model, Sam3TrackerConfig, Sam3TrackerModel
        from transformers.models.sam3.modeling_sam3 import Sam3VisionNeck

        super().__init__()
        self.detector_model = Sam3Model(Sam3Config(**config["detector_config"]))
        tracker = Sam3TrackerConfig(**{name: config["tracker_config"][name] for name in (
            "vision_config", "prompt_encoder_config", "mask_decoder_config")})
        self.tracker_neck = Sam3VisionNeck(tracker.vision_config)
        self.tracker_model = Sam3TrackerModel(tracker)
        self.tracker_model.vision_encoder = None  # it looks through the detector's


class Predictor(Sam3Predictor):
    """Runs in float32, as on the Mac."""

    def __init__(self, folder, threshold, keeper=None):
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        with without_weights():
            model = _Model(config)
        fill(model, Shards(folder))
        super().__init__(model, Sam3Processor.from_pretrained(str(folder)), threshold)
        self.held, self.keeper = Whole("sam3", model), keeper or shared()
        self.device = devices.current().torch

    def close(self):
        self.keeper.release(self.held)

    def _run(self, function):
        with torch.inference_mode():
            return self.keeper.run(self.held, WORK + (0 if fused(torch.float32) else WRITTEN_OUT), function)

    def _pixels(self, image):
        pixels = torch.from_numpy(self.processor.preprocess_image(image)["pixel_values"])
        return pixels.permute(0, 3, 1, 2).to(self.device)

    def _words(self, text_prompt):
        if text_prompt not in self._text_cache:
            inputs = self.processor.preprocess_text(text_prompt)
            ids, mask = (torch.from_numpy(np.asarray(inputs[name], np.int64)).to(self.device)
                         for name in ("input_ids", "attention_mask"))
            self._text_cache[text_prompt] = self.model.detector_model.get_text_features(ids, mask), mask
        return self._text_cache[text_prompt]

    def predict(self, image, text_prompt, score_threshold=None):
        def run():
            words, mask = self._words(text_prompt)
            found = self.model.detector_model(pixel_values=self._pixels(image), text_embeds=words, attention_mask=mask)
            return {name: getattr(found, name).float().cpu().numpy()
                    for name in ("pred_logits", "pred_boxes", "pred_masks", "presence_logits")}

        return self._postprocess(self._run(run), image_size=image.size,
                                 threshold=score_threshold or self.score_threshold)

    def look(self, image):
        """What `clicked` needs of `image` (RGB), in the computer's memory."""
        def run():
            seen = self.model.detector_model.vision_encoder.backbone(self._pixels(image)).last_hidden_state
            side = round(seen.shape[1] ** 0.5)
            levels = list(self.model.tracker_neck(seen.reshape(1, side, side, -1).permute(0, 3, 1, 2))[0][:3])
            tracker = self.model.tracker_model
            levels[0] = tracker.mask_decoder.conv_s0(levels[0])
            levels[1] = tracker.mask_decoder.conv_s1(levels[1])
            levels[2] = levels[2] + tracker.no_memory_embedding.reshape(1, -1, 1, 1)
            return [level.cpu() for level in levels]
        return self._run(run)

    def clicked(self, features, points):
        side = self.processor.image_size

        def run():
            coords = torch.tensor([[[[x * side - 0.5, y * side - 0.5] for x, y, _ in points]]], device=self.device)
            labels = torch.tensor([[[int(positive) for _, _, positive in points]]], device=self.device)
            found = self.model.tracker_model(input_points=coords, input_labels=labels, multimask_output=True,
                                             image_embeddings=[level.to(self.device) for level in features])
            return tuple(tensor[0, 0].float().cpu().numpy() for tensor in (found.pred_masks, found.iou_scores))
        return self._run(run)
