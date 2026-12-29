"""Training cross-attention with optional attention-map output."""

import torch


def cross_attention_forward(module):
    to_out = module.to_out
    if isinstance(to_out, torch.nn.ModuleList):
        # The first output module is the projection layer.
        to_out = to_out[0]

    def split_heads(tensor):
        batch, length, channels = tensor.shape
        tensor = tensor.reshape(batch, length, module.heads, channels // module.heads)
        return tensor.permute(0, 2, 1, 3).reshape(
            batch * module.heads, length, channels // module.heads
        )

    def merge_heads(tensor):
        batch_heads, length, channels = tensor.shape
        tensor = tensor.reshape(batch_heads // module.heads, module.heads, length, channels)
        return tensor.permute(0, 2, 1, 3).reshape(
            batch_heads // module.heads, length, channels * module.heads
        )

    def forward(
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        return_cross_map=False,
        timestep=None,
        box=None,
        **cross_attention_kwargs,
    ):
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = split_heads(module.to_q(hidden_states))
        key = split_heads(module.to_k(context))
        value = split_heads(module.to_v(context))
        scores = torch.einsum("b i d, b j d -> b i j", query, key) * module.scale
        cross_map = scores
        if attention_mask is not None:
            # Attention masks use boolean keep/drop values.
            if attention_mask.dtype != torch.bool:
                raise ValueError("The training attention adapter expects a boolean mask.")
            batch_size = hidden_states.shape[0]
            mask = attention_mask.reshape(batch_size, -1)
            mask = mask[:, None, :].repeat(module.heads, 1, 1)
            scores.masked_fill_(~mask, -torch.finfo(scores.dtype).max)
        attention = scores.softmax(dim=-1)
        output = torch.einsum("b i j, b j d -> b i d", attention, value)
        output = to_out(merge_heads(output))
        return (output, cross_map) if return_cross_map else output

    return forward


def register_training_attention(unet):
    """Install the adapter on U-Net attn2 modules and return their count."""
    count = 0
    for name, module in unet.named_modules():
        if name.rsplit(".", 1)[-1] == "attn2":
            module.forward = cross_attention_forward(module)
            count += 1
    if not count:
        raise ValueError("No attn2 modules found in the UniScale training UNet.")
    return count
