import torch.nn as nn
from transformers.models.qwen3.modeling.qwen3 import Qwen3Attention, Qwen3RMSNorm, Qwen3MLP

class MyDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps= config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps= config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)

    def forward(self, x, position_embeddings, attention_mask):
        attn_out, _= self.self_attn(
            hidden_states = self.input_layernorm(x),
            position_embeddings = position_embeddings,
            attention_mask = attention_mask)
        h = x + attn_out
        y = h + self.mlp(self.post_attention_layernorm(h))

        return y