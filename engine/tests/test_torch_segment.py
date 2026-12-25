"""The segmentation model of the Mac and transformers' one the PC runs, with the same small random weights."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from torch_parity import ParityTest, mx

from aigc_engine.pytorch import segment
from aigc_engine.pytorch.residency import Keeper

VISION = {"backbone_config": {
    "attention_dropout": 0.0, "global_attn_indexes": [1, 2], "hidden_act": "gelu", "hidden_dropout": 0.0,
    "hidden_size": 64, "image_size": 168, "initializer_range": 0.02, "intermediate_size": 96, "layer_norm_eps": 1e-6,
    "layer_scale_init_value": None, "model_type": "sam3_vit_model", "num_attention_heads": 2, "num_channels": 3,
    "num_hidden_layers": 3, "patch_size": 14, "pretrain_image_size": 84, "qkv_bias": True, "rope_theta": 10000.0,
    "window_size": 6}, "backbone_feature_sizes": [[48, 48], [24, 24], [12, 12]], "fpn_hidden_size": 64,
    "fpn_kernel_size": 2, "fpn_stride": 2, "hidden_act": "gelu", "initializer_range": 0.02, "layer_norm_eps": 1e-6,
    "model_type": "sam3_vision_model", "num_feature_levels": 3, "scale_factors": [4.0, 2.0, 1.0, 0.5]}
LAYERS = {"dropout": 0.0, "hidden_act": "relu", "hidden_dropout": 0.0, "hidden_size": 64, "initializer_range": 0.02,
          "intermediate_size": 512, "layer_norm_eps": 1e-6, "num_attention_heads": 4, "num_layers": 2}
CONFIG = {
    "detector_config": {
        "model_type": "sam3", "initializer_range": 0.02, "vision_config": VISION,
        "detr_decoder_config": dict(LAYERS, box_rpb_mode="log", model_type="sam3_detr_decoder", num_queries=20,
                                    use_presence_token=True),
        "detr_encoder_config": dict(LAYERS, model_type="sam3_detr_encoder"),
        "geometry_encoder_config": dict(LAYERS, model_type="sam3_geometry_encoder", num_layers=1, roi_size=7),
        "mask_decoder_config": {"dropout": 0.0, "hidden_size": 64, "initializer_range": 0.02, "layer_norm_eps": 1e-6,
                                "model_type": "sam3_mask_decoder", "num_attention_heads": 4,
                                "num_upsampling_stages": 3},
        "text_config": {"attention_dropout": 0.0, "hidden_act": "gelu", "hidden_size": 64, "initializer_factor": 1.0,
                        "initializer_range": 0.02, "intermediate_size": 96, "layer_norm_eps": 1e-5,
                        "max_position_embeddings": 32, "model_type": "clip_text_model", "num_attention_heads": 4,
                        "num_hidden_layers": 2, "projection_dim": 32, "vocab_size": 128}},
    "tracker_config": {
        "vision_config": VISION, "image_size": 168, "memory_attention_hidden_size": 64,
        "memory_attention_rope_feat_sizes": [12, 12], "memory_encoder_hidden_size": 64, "mask_downsampler_embed_dim": 64,
        "memory_fuser_embed_dim": 64, "memory_encoder_output_channels": 16,
        "prompt_encoder_config": {"hidden_act": "gelu", "hidden_size": 64, "image_size": 168, "layer_norm_eps": 1e-6,
                                  "mask_input_channels": 16, "model_type": "", "num_point_embeddings": 4,
                                  "patch_size": 14, "scale": 1},
        "mask_decoder_config": {"attention_downsample_rate": 2, "dynamic_multimask_stability_delta": 0.05,
                                "dynamic_multimask_stability_thresh": 0.98, "dynamic_multimask_via_stability": True,
                                "hidden_act": "gelu", "hidden_size": 64, "iou_head_depth": 3, "iou_head_hidden_dim": 64,
                                "mlp_dim": 96, "model_type": "", "num_attention_heads": 4, "num_hidden_layers": 2,
                                "num_multimask_outputs": 3}}}


def words(_processor, text):
    ids = [3, *(4 + ord(letter) % 90 for letter in text), 127]
    padded = np.array([ids + [1] * (32 - len(ids))])
    return {"input_ids": padded, "attention_mask": (np.arange(32) < len(ids)).astype(np.int64)[None]}


class SegmentTest(ParityTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from mlx import nn
        from mlx.utils import tree_flatten

        from aigc_engine.sam3.config import ModelConfig
        from aigc_engine.sam3.predictor import Sam3Predictor
        from aigc_engine.sam3.processing_sam3 import Sam3Processor
        from aigc_engine.sam3.sam3 import Model

        cls.enterClassContext(patch.object(Sam3Processor, "preprocess_text", words))
        model = Model(ModelConfig.from_dict(copy.deepcopy(CONFIG)))
        cls.randomized(cls, model)
        tracker = model.tracker_model  # one and the same in the real checkpoint too
        tracker.shared_image_embedding.positional_embedding = tracker.prompt_encoder.shared_embedding.positional_embedding
        nn.quantize(model, group_size=64, bits=8, class_predicate=lambda path, layer: (
            isinstance(layer, nn.Linear) and layer.weight.shape[-1] % 64 == 0 and "text_encoder" not in path
            or path.endswith("token_embedding")))
        cls.folder = cls.directory / "sam3"
        cls.folder.mkdir()
        (cls.folder / "config.json").write_text(json.dumps(CONFIG))
        (cls.folder / "processor_config.json").write_text(json.dumps(
            {"image_processor": {"size": {"height": 168, "width": 168}}}))
        weights = dict(tree_flatten(model.parameters()))
        assert any(value.dtype == mx.uint32 for value in weights.values())
        mx.save_safetensors(str(cls.folder / "model.safetensors"), weights)
        model.eval()
        cls.theirs = Sam3Predictor(model, Sam3Processor.from_pretrained(str(cls.folder)), 0.3)
        cls.ours = segment.Predictor(cls.folder, 0.3, Keeper())
        cls.picture = Image.fromarray(np.random.default_rng(0).integers(0, 255, (9, 12, 3), np.uint8)).resize(
            (240, 180), Image.Resampling.BICUBIC)

    def test_what_is_found_by_words(self):
        from aigc_engine.sam3.predictor import Sam3Predictor

        numbers = []

        def kept(self, outputs, image_size, threshold=0.5):
            numbers.append({name: np.array(outputs[name], np.float32) for name in (
                "pred_logits", "pred_boxes", "pred_masks", "presence_logits")})
            return self_postprocess(self, outputs, image_size, threshold)

        self_postprocess = Sam3Predictor._postprocess
        with patch.object(Sam3Predictor, "_postprocess", kept):
            for phrase in ("person", "a red hat"):
                numbers.clear()
                a, b = (side.predict(self.picture, phrase, score_threshold=0.01) for side in (self.theirs, self.ours))
                for name in numbers[0]:
                    with self.subTest(phrase=phrase, name=name):
                        self.assertClose(numbers[0][name], numbers[1][name], 2e-3)
                self.assertGreater(len(a.masks), 0)
                self.assertEqual(a.masks.shape, b.masks.shape)
                self.assertLess(np.mean(a.masks != b.masks), 2e-3)

    def test_what_a_click_sees(self):
        """The levels of the picture the click model looks at."""
        look = self.theirs.look(self.picture)
        levels = self.theirs.model.tracker_neck(look)
        ours = self.ours.look(self.picture)
        decoder = self.theirs.model.tracker_model.mask_decoder
        extra = self.theirs.model.tracker_model.no_memory_embedding.reshape(1, 1, 1, -1)
        for index, theirs in enumerate((decoder.conv_s0(levels[0]), decoder.conv_s1(levels[1]), levels[2] + extra)):
            with self.subTest(level=index):
                self.assertClose(theirs.transpose(0, 3, 1, 2), ours[index], 1e-3)

    def test_what_a_click_selects(self):
        for points in ([(0.3, 0.6, True)], [(0.3, 0.6, True), (0.9, 0.1, False)]):
            a, b = (side.clicked(side.look(self.picture), points) for side in (self.theirs, self.ours))
            self.assertEqual((b[0].shape, b[1].shape), ((3, 48, 48), (3,)))
            for name, theirs, ours in zip(("masks", "quality"), a, b):
                with self.subTest(points=len(points), name=name):
                    self.assertClose(theirs, ours, 2e-3)

    def test_it_goes_from_the_card_when_told(self):
        self.ours.predict(self.picture, "person")
        self.assertGreater(self.ours.held.on_card, 0)
        self.ours.close()
        self.assertEqual((self.ours.held.on_card, self.ours.keeper.models), (0, []))


if __name__ == "__main__":
    unittest.main()
