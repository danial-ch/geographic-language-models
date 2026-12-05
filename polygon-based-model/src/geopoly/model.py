"""Single-path geometry/language encoder with location, size and polygon heads."""

from types import SimpleNamespace
import math
from contextlib import nullcontext
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch
from torch import nn
from .vendor.poly2vec.model import Poly2Vec
from .decoder import build_decoder


def geometry_encoder():
    args = SimpleNamespace(
        fusion="concat",
        d_input=210,
        d_hid=100,
        d_out=32,
        dropout=0.1,
        gfm_params={"w_min": 0.1, "w_max": 1.0, "n_freqs": 10},
    )
    return Poly2Vec(args, "cpu")


class PolygonModel(nn.Module):
    def __init__(self, initial_log_size=-8.0):
        super().__init__()
        self.geometry = geometry_encoder()
        self.geometry_projection = nn.Linear(32, 128)
        self.text_projection = nn.Linear(768, 128)
        self.boundary_projection = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128))
        self.scale_projection = nn.Linear(3, 128)
        self.positions = nn.Embedding(512, 128)
        self.modalities = nn.Embedding(3, 128)
        self.reference_identity = nn.Embedding(37, 128, padding_idx=0)
        self.geometry_type = nn.Embedding(6, 128, padding_idx=0)
        self.component = nn.Embedding(17, 128, padding_idx=0)
        self.fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 512, dropout=0.0, batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.decoder = build_decoder(dim=128, layers=2, bins=32, max_length=128)
        with torch.no_grad():
            self.decoder.reg_head.layers[-1].weight.mul_(0.01)
            self.decoder.reg_head.layers[-1].bias.zero_()
        self.location = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
        self.log_size = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
        self.anchor_score = nn.Linear(128, 1)
        self.hole_presence = nn.Linear(128, 1)
        nn.init.zeros_(self.location[-1].weight)
        nn.init.zeros_(self.location[-1].bias)
        nn.init.zeros_(self.log_size[-1].weight)
        nn.init.constant_(self.log_size[-1].bias, initial_log_size)
        angle = math.pi + torch.arange(32) * 2 * math.pi / 32
        unit = torch.stack([angle.cos(), angle.sin()], 1)
        self.register_buffer("local_prior", torch.cat([0.5 * unit, 0.2 * unit], 0))

    def memory(self, batch):
        nr = batch["ref_padding"].shape[1]
        coords = (
            self.boundary_projection(batch["xy"])
            + self.geometry_type(batch["types"])
            + self.component(batch["components"])
            + self.positions(batch["positions"])
            + self.reference_identity(batch["refids"])
        )
        z = batch["fourier"]
        feature = self.geometry(z)
        geometry = self.geometry_projection(feature)
        summaries = []
        for identity in range(1, nr + 1):
            mask = (batch["refids"] == identity) & ~batch["geometry_padding"]
            mean = (coords * mask[:, :, None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
            weights = batch["ftweights"] * (batch["ftrefs"] == identity)
            polygon = (geometry * weights[:, :, None]).sum(1)
            summaries.append(
                mean
                + polygon
                + self.scale_projection(batch["scale_features"])
                + self.reference_identity.weight[identity]
                + self.geometry_type.weight[5]
            )
        text = (
            self.text_projection(batch["text_hidden"])
            + self.reference_identity(batch["textids"])
            + self.modalities.weight[2]
            + self.positions(65 + torch.arange(batch["text_hidden"].shape[1], device=coords.device))
        )
        tokens = torch.cat([torch.stack(summaries, 1), coords + self.modalities.weight[1], text], 1)
        mask = torch.cat(
            [batch["ref_padding"], batch["geometry_padding"], batch["text_padding"]], 1
        )
        # CPU flash-attention backward can produce nonfinite gradients.
        context = sdpa_kernel(SDPBackend.MATH) if tokens.device.type == "cpu" and self.training else nullcontext()
        with context:
            memory = self.fusion(tokens, src_key_padding_mask=mask)
        return {
            "encoder_out": [memory.transpose(0, 1)],
            "encoder_padding_mask": [mask],
            "position_embeddings": [torch.zeros_like(memory)],
        }

    def forward(self, batch):
        memory = self.memory(batch)
        enc = memory["encoder_out"][0].transpose(0, 1)
        padding = memory["encoder_padding_mask"][0]
        nr = batch["ref_padding"].shape[1]
        pooled = (enc * ~padding[:, :, None]).sum(1) / (~padding).sum(1)[:, None]
        weights = (
            self.anchor_score(enc[:, :nr])
            .squeeze(-1)
            .masked_fill(batch["ref_padding"], float("-inf"))
            .softmax(-1)
        )
        center = (weights.double()[:, :, None] * batch["reference_centers"]).sum(
            1
        ) + 0.125 * self.location(pooled).tanh().double()
        log_size = self.log_size(pooled).clamp(-20.0, 0.0)
        ids = (4 + torch.arange(64, device=enc.device)).expand(len(enc), -1).clone()
        zero = torch.zeros(len(enc), 64, device=enc.device)
        features, _, _ = self.decoder(
            ids,
            ids,
            ids,
            ids,
            zero,
            zero,
            1 - zero,
            1 - zero,
            code_masks=None,
            encoder_out=memory,
            features_only=True,
            full_context_alignment=True,
        )
        local = self.local_prior[None] + 0.25 * self.decoder.reg_head(features).tanh()
        xy = center[:, None] + log_size.exp().double()[:, None] * local.double()
        return {
            "outer_xy": xy[:, :32],
            "hole_xy": xy[:, 32:],
            "hole_logit": self.hole_presence(features[:, 32:].mean(1)).squeeze(-1),
            "center": center,
            "log_size": log_size,
            "local_outer": local[:, :32],
            "local_hole": local[:, 32:],
        }

    @torch.no_grad()
    def generate(self, batch):
        self.eval()
        return self(batch)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    initial = saved.get("initial_log_size", saved.get("progress", {}).get("initial_log_size", -8.0))
    model = PolygonModel(initial)
    state = dict(saved["state"])
    state.pop("coordinate_prior_logits", None)  # Unused buffer in historical checkpoints.
    model.load_state_dict(state, strict=True)
    return model, saved
