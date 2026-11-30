import json, os
import torch
from safetensors import safe_open
from miniengine.block import MyDecoderLayer


def load_layer_state_dict(model_dir, layer_idx):
    prefix = f"model.layers.{layer_idx}."                                       # the final dot matters: "model.layers.1." must not match layer 13
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):                                              # sharded: the index says which file holds which key
        weight_map = json.load(open(index_path))["weight_map"]                  # {key: file name}
        keys_by_file = {}
        for key, fname in weight_map.items():
            if key.startswith(prefix):
                keys_by_file.setdefault(fname, []).append(key)
    else:                                                                       # one file: its own header lists the keys
        fname = "model.safetensors"
        with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
            keys_by_file = {fname: [k for k in f.keys() if k.startswith(prefix)]}
    state = {}
    for fname, keys in keys_by_file.items():
        with safe_open(os.path.join(model_dir, fname), framework="pt") as f:
            for key in keys:
                state[key[len(prefix):]] = f.get_tensor(key).to(torch.float32)  # ONE tensor at a time; strip the prefix; widen to float32
    return state


def load_layer(model_dir, cfg, layer_idx):
    layer = MyDecoderLayer(cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads,
                           cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps)    # every number comes from the config
    layer.load_state_dict(load_layer_state_dict(model_dir, layer_idx), strict=True)    # every name accounted for, or it raises
    return layer.eval()
