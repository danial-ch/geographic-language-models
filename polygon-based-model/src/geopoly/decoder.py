"""Load the attributed upstream decoder with minimal Fairseq compatibility helpers."""

import ast, math, random, types, sys, logging, uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter

SOURCE = Path(__file__).resolve().parent / "vendor/polyformer"


class FairseqIncrementalDecoder(nn.Module):
    def __init__(self, dictionary):
        super().__init__()
        self.dictionary = dictionary


def LayerNorm(dim, export=False, **kwargs):
    return nn.LayerNorm(dim, **kwargs)


def quant_noise(module, p=0, block_size=8):
    if p:
        raise ValueError("Quantization noise not supported by compatibility layer")
    return module


def fsdp_wrap(layer, **kwargs):
    return layer


def selected(path, names, namespace):
    text = path.read_text()
    tree = ast.parse(text)
    body = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    if {node.name for node in body} != set(names):
        raise RuntimeError("Missing original definition")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)


module = types.ModuleType("polyformer_original_decoder")
sys.modules[module.__name__] = module
ns = module.__dict__
ns.update(globals())
ns["__name__"] = module.__name__
ns.update(
    DEFAULT_MAX_SOURCE_POSITIONS=1024,
    DEFAULT_MAX_TARGET_POSITIONS=1024,
    DEFAULT_MIN_PARAMS_TO_WRAP=int(1e8),
)
ns["utils"] = types.SimpleNamespace(
    softmax=lambda x, dim, onnx_trace=False: F.softmax(x, dim=dim, dtype=torch.float32),
    new_arange=lambda x: torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1),
    fill_with_neg_inf=lambda x: x.float().fill_(float("-inf")).type_as(x),
    get_activation_fn=lambda activation: F.relu if activation == "relu" else F.gelu,
)
selected(SOURCE / "incremental.py", ["FairseqIncrementalState", "with_incremental_state"], ns)
selected(SOURCE / "dropout.py", ["FairseqDropout"], ns)
selected(SOURCE / "attention.py", ["MultiheadAttention"], ns)
selected(SOURCE / "layers.py", ["drop_path", "DropPath", "TransformerDecoderLayer"], ns)
selected(
    SOURCE / "transformer.py",
    [
        "make_token_bucket_position",
        "make_image_bucket_position",
        "Embedding",
        "Linear",
        "MLP",
        "TransformerDecoder",
    ],
    ns,
)
OriginalDecoder = ns["TransformerDecoder"]


class Dictionary:
    def pad(self):
        return 1


def build_decoder(dim=128, layers=2, bins=32, max_length=128):
    args = types.SimpleNamespace(
        dropout=0.0,
        decoder_layerdrop=0.0,
        share_decoder_input_output_embed=False,
        decoder_attention_heads=4,
        decoder_embed_dim=dim,
        decoder_output_dim=dim,
        max_target_positions=max_length,
        no_scale_embedding=True,
        adaptive_input=False,
        quant_noise_pq=0.0,
        quant_noise_pq_block_size=8,
        code_image_size=32,
        image_bucket_size=4,
        attn_scale_factor=2.0,
        decoder_drop_path_rate=0.0,
        decoder_layers=layers,
        decoder_normalize_before=True,
        tie_adaptive_weights=False,
        token_bucket_size=16,
        entangle_position_embedding=True,
        disable_entangle=False,
        decoder_ffn_embed_dim=dim * 4,
        encoder_embed_dim=dim,
        attention_dropout=0.0,
        activation_fn="relu",
        activation_dropout=0.0,
        layernorm_embedding=False,
        code_layernorm_embedding=False,
        base_layers=0,
    )
    decoder = OriginalDecoder(args, Dictionary(), nn.Embedding(4 + bins * bins, dim, padding_idx=1))
    return decoder
