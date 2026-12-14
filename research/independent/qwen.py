"""Fresh base VLM with a randomly initialized, factorized order readout."""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
from mlx_vlm.utils import prepare_inputs

from clausewitz.llm.vision import MLXVLMStaffBackend
from .observation import RULES, draw, prompt
from .orders import MAX_CORPS, MAX_UNITS, CELLS, HORIZON
from .rollout import REVISION

REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
SOURCE = Path.home()/".cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots"/REVISION
SLOTS = MAX_CORPS + MAX_UNITS


def resolve_source():
    if SOURCE.exists():
        return str(SOURCE)
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REVISION)


class Actor(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        base.freeze()
        linear_to_lora_layers(base.language_model, 2, {"rank": 4, "scale": 8., "dropout": 0.})
        base.vision_tower.merger.unfreeze()
        width = base.language_model.args.hidden_size
        self.kind = nn.Linear(width, 3, bias=False)
        self.actor = nn.Linear(width, SLOTS, bias=False)
        self.features = nn.Linear(width, SLOTS*32, bias=False)
        self.readout = {key: nn.Linear(32, n, bias=False)
                        for key, n in dict(mode=7, target=CELLS, later=2, date=HORIZON).items()}
        self.eval()

    def __call__(self, batch):
        ids, mask = batch["input_ids"], batch["attention_mask"]
        emb = self.base.get_input_embeddings(ids, batch["pixel_values"], mask=mask,
                                             image_grid_thw=batch["image_grid_thw"])
        lm = self.base.language_model
        h = lm.model(ids, inputs_embeds=emb.inputs_embeds, mask=mask,
                     position_ids=emb.position_ids)[:, -1, :].astype(mx.float32)
        h = h * mx.rsqrt(mx.mean(h*h, axis=-1, keepdims=True) + 1e-6)
        features = mx.tanh(self.features(h).reshape(SLOTS, 32))
        return dict(kind=self.kind(h), actor=self.actor(h),
                    **{k: layer(features) for k, layer in self.readout.items()})


def load(seed):
    mx.random.seed(seed)
    backend = MLXVLMStaffBackend(resolve_source())
    model = Actor(backend.model)
    mx.eval(model.parameters())
    counts = {}
    for k, a in tree_flatten(model.trainable_parameters()):
        if k.startswith("base.vision_tower.merger."):
            group = "projector"
        elif k.startswith("base.language_model.") and "lora_" in k:
            group = "lora"
        elif not k.startswith("base."):
            group = "heads"
        else:
            raise ValueError(k)
        counts[group] = counts.get(group, 0) + a.size
    assert set(counts) == {"projector", "lora", "heads"}
    return backend, model, counts


def inputs(backend, obs, terrain, limit):
    return prepare_inputs(backend.processor, images=[draw(obs, terrain)],
                          prompts=backend.format_prompt(RULES, prompt(obs, limit), 1),
                          image_token_index=backend.model.config.image_token_index,
                          return_tensors="mlx")
