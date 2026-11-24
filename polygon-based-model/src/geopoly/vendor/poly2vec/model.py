# Selected definitions from Poly2Vec/poly2vec-main/models/poly2vec.py; see README.md (Third-party components).
import torch
from torch import nn
from .fourier_encoder import GeometryFourierEncoder

class MLP(nn.Module):
    # For fusion weights
    def __init__(self, d_model, dropout=0.1):
        super(MLP, self).__init__()
        self.w_1 = nn.Linear(d_model, d_model * 2)
        self.w_2 = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


class SimpleMLP(nn.Module):
    def __init__(self, d_input, d_hid, d_out, dropout):
        super(SimpleMLP, self).__init__()
        self.nn = nn.Sequential(
            nn.Linear(d_input, d_hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid, d_out)
        )

    def forward(self, x):
        return self.nn(x)


class Poly2Vec(nn.Module):
    """
    Poly2Vec model: Learns an embedding vector for any polymorphic 2D shape.
        Operates on encoded Fourier features of the shapes.
    """

    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.device = device
        self.fusion = args.fusion
        # simple MLP
        if self.fusion == 'learned_fusion' or self.fusion == 'concat':
            d_input = 2 * args.d_input
        else:
            d_input = args.d_input
        self.nn = SimpleMLP(d_input, args.d_hid, args.d_out, args.dropout)
        # fourier encoder
        self.ft_encoder = GeometryFourierEncoder(args=args, device=self.device)
        self.param_mag = nn.Sequential(nn.Linear(args.d_input, args.d_input, bias=False),
                                       MLP(args.d_input, dropout=args.dropout))
        self.param_phase = nn.Sequential(nn.Linear(args.d_input, args.d_input, bias=False),
                                         MLP(args.d_input, dropout=args.dropout))

    def forward(self, fourier):
        """Embed cached complex polygon Fourier features."""
        magnitude = self.param_mag(fourier.abs())
        phase = self.param_phase(fourier.angle())
        return self.nn(torch.cat([magnitude, phase], dim=-1))
