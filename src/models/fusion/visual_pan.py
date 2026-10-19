"""Fuse P3-P5 features with a visual-only top-down and bottom-up PAN neck. Caption conditioning
occurs later in the encoder.
"""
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


class VisualCSPBlock(nn.Module):
    """Visual-only CSP block used by the P3/P4/P5 PAN neck."""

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
        self.output_projection = ConvNormAct(
            (2 + num_blocks) * hidden,
            out_channels,
            1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = list(self.input_projection(x).chunk(2, dim=1))
        for block in self.blocks:
            branches.append(block(branches[-1]))
        return self.output_projection(torch.cat(branches, dim=1))


class VisualPAN(nn.Module):
    """Visual-only P3/P4/P5 top-down and bottom-up feature fusion.

    Caption tokens are deliberately absent here. Open-vocabulary language fusion
    occurs inside the multimodal transformer encoder after phrase locations are
    predicted from the full caption token sequence.
    """

    def __init__(
        self,
        in_channels: list[int],
        d_model: int = 256,
        *,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("VisualPAN requires exactly P3, P4 and P5.")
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
        block = lambda: VisualCSPBlock(2 * d_model, d_model, num_blocks=num_blocks)
        self.top_down_p4 = block()
        self.top_down_p3 = block()
        self.down_p3 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p4 = block()
        self.down_p4 = ConvNormAct(d_model, d_model, 3, stride=2)
        self.bottom_up_p5 = block()

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(features) != 3:
            raise ValueError("Expected P3, P4 and P5 features.")
        p3, p4, p5 = [
            projection(feature)
            for projection, feature in zip(self.input_proj, features)
        ]

        td4 = self.top_down_p4(
            torch.cat((p4, F.interpolate(p5, size=p4.shape[-2:], mode="nearest")), dim=1)
        )
        td3 = self.top_down_p3(
            torch.cat((p3, F.interpolate(td4, size=p3.shape[-2:], mode="nearest")), dim=1)
        )
        bu4 = self.bottom_up_p4(torch.cat((td4, self.down_p3(td3)), dim=1))
        bu5 = self.bottom_up_p5(torch.cat((p5, self.down_p4(bu4)), dim=1))
        return [td3, bu4, bu5]
