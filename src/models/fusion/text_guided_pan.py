from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1):
        padding = kernel_size // 2
        groups = 32 if out_channels % 32 == 0 else 16
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )


class TextConditionedGate(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.to_scale_shift = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.to_scale_shift[-1].weight)
        nn.init.zeros_(self.to_scale_shift[-1].bias)

    def forward(self, feature: torch.Tensor, text_context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_scale_shift(text_context).chunk(2, dim=-1)
        scale = torch.tanh(scale).unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return feature * (1.0 + scale) + shift


class TextGuidedPAN(nn.Module):
    """
    RepVL-PAN-inspired P3/P4/P5 bidirectional fusion.

    It does not reproduce YOLO-World code. It keeps the proven PAN topology and
    injects frozen-CLIP context through trainable FiLM-style residual gates.
    """

    def __init__(self, in_channels: list[int], d_model: int = 256) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("TextGuidedPAN requires exactly P3, P4 and P5.")

        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, d_model, kernel_size=1, bias=False),
                    nn.GroupNorm(32, d_model),
                )
                for channels in in_channels
            ]
        )

        self.top_down_p4 = ConvNormAct(2 * d_model, d_model, 3)
        self.top_down_p3 = ConvNormAct(2 * d_model, d_model, 3)
        self.down_p3 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p4 = ConvNormAct(2 * d_model, d_model, 3)
        self.down_p4 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p5 = ConvNormAct(2 * d_model, d_model, 3)
        self.gates = nn.ModuleList([TextConditionedGate(d_model) for _ in range(3)])

    @staticmethod
    def masked_text_mean(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(
        self,
        features: list[torch.Tensor],
        text_tokens: torch.Tensor,
        text_attention_mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        p3, p4, p5 = [projection(feature) for projection, feature in zip(self.input_proj, features)]
        context = self.masked_text_mean(text_tokens, text_attention_mask)

        td4 = self.top_down_p4(
            torch.cat((p4, F.interpolate(p5, size=p4.shape[-2:], mode="nearest")), dim=1)
        )
        td3 = self.top_down_p3(
            torch.cat((p3, F.interpolate(td4, size=p3.shape[-2:], mode="nearest")), dim=1)
        )
        bu4 = self.bottom_up_p4(torch.cat((td4, self.down_p3(td3)), dim=1))
        bu5 = self.bottom_up_p5(torch.cat((p5, self.down_p4(bu4)), dim=1))

        output = [td3, bu4, bu5]
        return [gate(feature, context) for gate, feature in zip(self.gates, output)]
