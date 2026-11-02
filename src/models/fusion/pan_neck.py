"""Fuse spatial phrase guides into the P3/P4/P5 PAN neck."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        *,
        activate: bool = True,
    ) -> None:
        padding = kernel_size // 2
        groups = 32 if out_channels % 32 == 0 else 16
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GroupNorm(groups, out_channels),
        ]
        if activate:
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)


class Bottleneck(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, 3)
        self.conv2 = ConvNormAct(channels, channels, 3, activate=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class TextGuidedCSPBlock(nn.Module):
    """Condition the CSP feature branch on its spatial phrase guide."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_blocks: int = 2,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = max(1, int(out_channels * expansion))
        self.input_projection = ConvNormAct(in_channels, 2 * hidden, 1)
        self.blocks = nn.ModuleList(Bottleneck(hidden) for _ in range(num_blocks))
        self.visual_gate = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.phrase_projection = nn.Conv2d(out_channels, hidden, 1, bias=False)
        self.output_projection = ConvNormAct(
            (2 + num_blocks) * hidden,
            out_channels,
            1,
        )

    def forward(
        self,
        x: torch.Tensor,
        phrase_features: torch.Tensor,
        foreground_probability: torch.Tensor,
    ) -> torch.Tensor:
        branches = list(self.input_projection(x).chunk(2, dim=1))
        for block in self.blocks:
            branches.append(block(branches[-1]))
        guide = self.phrase_projection(phrase_features)
        gate = (self.visual_gate(branches[-1]) * guide).sigmoid()
        branches[-1] = branches[-1] * (1 + foreground_probability * (gate - 1))
        return self.output_projection(torch.cat(branches, dim=1))


class PANNeck(nn.Module):
    """Text-guided top-down and bottom-up multiscale fusion."""

    def __init__(
        self,
        in_channels: list[int],
        d_model: int = 256,
        *,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("PANNeck requires exactly P3, P4 and P5.")
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive.")

        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, d_model, kernel_size=1, bias=False),
                    nn.GroupNorm(32, d_model),
                )
                for channels in in_channels
            ]
        )
        block = lambda: TextGuidedCSPBlock(2 * d_model, d_model, num_blocks=num_blocks)
        self.top_down_p4 = block()
        self.top_down_p3 = block()
        self.down_p3 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p4 = block()
        self.down_p4 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p5 = block()

    def project(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(features) != 3:
            raise ValueError("Expected P3, P4 and P5 features.")
        return [
            projection(feature)
            for projection, feature in zip(self.input_proj, features)
        ]

    def forward(
        self,
        features: list[torch.Tensor],
        phrase_features: list[torch.Tensor],
        foreground_probabilities: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        if not len(features) == len(phrase_features) == len(foreground_probabilities) == 3:
            raise ValueError("Expected P3, P4 and P5 features and phrase guides.")
        p3, p4, p5 = features
        phrase3, phrase4, phrase5 = phrase_features
        foreground3, foreground4, foreground5 = foreground_probabilities

        td4 = self.top_down_p4(
            torch.cat((p4, F.interpolate(p5, size=p4.shape[-2:], mode="nearest")), dim=1),
            phrase4,
            foreground4,
        )
        td3 = self.top_down_p3(
            torch.cat((p3, F.interpolate(td4, size=p3.shape[-2:], mode="nearest")), dim=1),
            phrase3,
            foreground3,
        )
        bu4 = self.bottom_up_p4(
            torch.cat((td4, self.down_p3(td3)), dim=1), phrase4, foreground4,
        )
        bu5 = self.bottom_up_p5(
            torch.cat((p5, self.down_p4(bu4)), dim=1), phrase5, foreground5,
        )
        return [td3, bu4, bu5]
