"""Inference attention adapters for down/up attn2 modules.

The adapters collect attention scores and support optional raw-score output.
"""

import torch
from torch import nn


class AttentionStore:
    def __init__(self):
        self.num_att_layers = 0
        self.reset()

    @staticmethod
    def empty_store():
        return {f"{place}_{kind}": [] for place in ("down", "mid", "up")
                for kind in ("cross", "self")}

    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0
        self.step_store = self.empty_store()
        self.attention_store = {}

    def __call__(self, attention, is_cross, place):
        self.step_store[f"{place}_{'cross' if is_cross else 'self'}"].append(attention)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
            self.attention_store = self.step_store
            self.step_store = self.empty_store()
        return attention


def attention_forward(module, controller, place):
    to_out = module.to_out[0] if isinstance(module.to_out, (nn.ModuleList, list)) else module.to_out

    def heads_to_batch(tensor):
        batch, sequence, channels = tensor.shape
        head_size = channels // module.heads
        tensor = tensor.reshape(batch, sequence, module.heads, head_size)
        return tensor.permute(0, 2, 1, 3).reshape(batch * module.heads, sequence, head_size)

    def batch_to_heads(tensor):
        batch, sequence, head_size = tensor.shape
        tensor = tensor.reshape(batch // module.heads, module.heads, sequence, head_size)
        return tensor.permute(0, 2, 1, 3).reshape(batch // module.heads, sequence, head_size * module.heads)

    def forward(hidden_states, encoder_hidden_states=None, attention_mask=None,
                return_cross_map=False, **kwargs):
        batch = hidden_states.shape[0]
        is_cross = encoder_hidden_states is not None
        context = encoder_hidden_states if is_cross else hidden_states
        query = heads_to_batch(module.to_q(hidden_states))
        key = heads_to_batch(module.to_k(context))
        value = heads_to_batch(module.to_v(context))
        scores = torch.einsum("b i d, b j d -> b i j", query, key) * module.scale
        if attention_mask is not None:
            # Attention masks use boolean keep/drop values.
            mask = attention_mask.reshape(batch, -1)
            if mask.dtype != torch.bool:
                raise TypeError("The source inference attention expects a boolean attention mask.")
            mask = mask[:, None, :].repeat(module.heads, 1, 1)
            scores.masked_fill_(~mask, -torch.finfo(scores.dtype).max)
        attention = controller(scores.softmax(dim=-1), is_cross, place)
        hidden_states = torch.einsum("b i j, b j d -> b i d", attention, value)
        hidden_states = to_out(batch_to_heads(hidden_states))
        if return_cross_map:
            return hidden_states, scores
        return hidden_states

    return forward


def register_attention_control(unet, controller):
    """Install attention adapters on down/up attn2 modules."""
    count = 0

    def register(module, place):
        nonlocal count
        for name, child in module.named_children():
            if name == "attn2":
                child.forward = attention_forward(child, controller, place)
                count += 1
            else:
                register(child, place)

    for name, module in unet.named_children():
        if "down" in name:
            register(module, "down")
        elif "up" in name:
            register(module, "up")
    if count == 0:
        raise ValueError("No down/up attn2 modules found in the generation U-Net.")
    controller.num_att_layers = count
    return count
