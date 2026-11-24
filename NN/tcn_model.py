"""Causal TCN for ego-centric lateral path planning.

Expected input shape: [batch, time, features]
Default input:        [batch, 40, 16]
Default output:       [batch, 4]

The output contract is fixed to the 2.5 s terminal state:
    [y_T, y_dot_T, y_ddot_T, log_sigma_y]
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    """Conv1d with left-only padding, so no future sample is used."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            bias=bias,
        )
        self.left_padding = (kernel_size - 1) * dilation

    def forward(self, x: Tensor) -> Tensor:
        x = F.pad(x, (self.left_padding, 0))
        return super().forward(x)


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name in {"silu", "swish"}:
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name!r}. Use 'relu' or 'silu'.")


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels independently at every timestep.

    nn.GroupNorm(1, channels) is not suitable here because it computes its
    statistics over both channels and time. Consequently, later samples in an
    input window can change features at earlier timesteps. This layer keeps
    normalization causal by normalizing only the channel vector at each time.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        # [batch, channels, time] -> [batch, time, channels]
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x.transpose(1, 2)


class TemporalResidualBlock(nn.Module):
    """Residual TCN block containing two causal convolutions (optionally gated)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        activation: str,
        gated: bool = False,
    ) -> None:
        super().__init__()
        self.gated = bool(gated)

        self.conv1 = CausalConv1d(
            in_channels, out_channels, kernel_size, dilation
        )
        self.norm1 = ChannelLayerNorm(out_channels)
        self.act1 = make_activation(activation)
        self.drop1 = nn.Dropout(dropout)

        conv2_out = 2 * out_channels if self.gated else out_channels
        self.conv2 = CausalConv1d(
            out_channels, conv2_out, kernel_size, dilation
        )
        self.norm2 = ChannelLayerNorm(conv2_out)
        self.act2 = make_activation(activation)
        self.drop2 = nn.Dropout(dropout)

        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.out_activation = make_activation(activation)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.residual(x)

        y = self.conv1(x)
        y = self.norm1(y)
        y = self.act1(y)
        y = self.drop1(y)

        y = self.conv2(y)
        y = self.norm2(y)
        if self.gated:
            y_f, y_g = y.chunk(2, dim=1)
            y = self.act2(y_f) * torch.sigmoid(y_g)
        else:
            y = self.act2(y)
        y = self.drop2(y)

        return self.out_activation(y + residual)


class LateralPlanningTCN(nn.Module):
    """TCN that predicts local lateral-planning parameters."""

    def __init__(
        self,
        input_features: int = 16,
        output_features: int = 4,
        channels: Sequence[int] = (32, 48, 64, 64),
        dilations: Sequence[int] = (1, 2, 4, 8),
        kernel_size: int = 3,
        head_hidden: Sequence[int] = (128, 64, 32),
        dropout: float = 0.10,
        activation: str = "relu",
        enable_aux_head: bool = False,
        current_state_skip: bool = False,
        gated: bool = False,
        use_object_encoder: bool = False,
        object_features: int = 7,
        object_embed_dim: int = 32,
    ) -> None:
        super().__init__()

        if len(channels) != len(dilations):
            raise ValueError("channels and dilations must have equal lengths")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if kernel_size < 2:
            raise ValueError("kernel_size must be at least 2")

        self.gated = bool(gated)
        self.use_object_encoder = bool(use_object_encoder)
        self.object_features = int(object_features)
        self.object_embed_dim = int(object_embed_dim)

        blocks: list[nn.Module] = []
        in_channels = input_features
        for out_channels, dilation in zip(channels, dilations):
            blocks.append(
                TemporalResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                    activation=activation,
                    gated=self.gated,
                )
            )
            in_channels = out_channels
        self.tcn = nn.Sequential(*blocks)

        if self.use_object_encoder:
            self.obj_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(self.object_features, self.object_embed_dim),
                make_activation(activation),
                nn.Linear(self.object_embed_dim, self.object_embed_dim),
                make_activation(activation),
            )
        else:
            self.obj_encoder = None

        self.current_state_skip = bool(current_state_skip)
        head_layers: list[nn.Module] = []
        head_in = (
            channels[-1]
            + (input_features if self.current_state_skip else 0)
            + (self.object_embed_dim if self.use_object_encoder else 0)
        )
        for head_out in head_hidden:
            head_layers.extend(
                [
                    nn.Linear(head_in, head_out),
                    make_activation(activation),
                    nn.Dropout(dropout),
                ]
            )
            head_in = head_out
        head_layers.append(nn.Linear(head_in, output_features))
        self.head = nn.Sequential(*head_layers)

        self.enable_aux_head = bool(enable_aux_head)
        if self.enable_aux_head:
            # Auxiliary multi-task head: [yaw_bias_est_rad, lane_fault_logit]
            self.aux_head: nn.Module | None = nn.Sequential(
                nn.Linear(channels[-1], 32),
                make_activation(activation),
                nn.Linear(32, 2),
            )
        else:
            self.aux_head = None

        self.input_features = input_features
        self.output_features = output_features
        self.channels = tuple(int(c) for c in channels)
        self.activation = str(activation)
        self.kernel_size = kernel_size
        self.dilations = tuple(dilations)
        self.convolutions_per_block = 2

    @property
    def receptive_field(self) -> int:
        return 1 + self.convolutions_per_block * (self.kernel_size - 1) * sum(
            self.dilations
        )

    def _encode_objects(self, objects: Tensor | None, batch_size: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        if self.obj_encoder is None or objects is None:
            return torch.zeros((batch_size, self.object_embed_dim), dtype=dtype, device=device)
        # objects: [B, K, 7], col 6 is valid_mask in {0, 1}
        valid = (objects[..., 6:7] > 0.5).to(dtype)
        emb = self.obj_encoder(objects.to(dtype=dtype, device=device))  # [B, K, D]
        masked = emb.masked_fill(valid < 0.5, -1.0e9)
        pooled = masked.amax(dim=1)  # [B, D]
        any_valid = (valid.sum(dim=1) > 0.5).to(dtype)  # [B, 1]
        return pooled * any_valid

    def _encode_current(self, x: Tensor, objects: Tensor | None = None) -> Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Expected [batch, time, features], received {tuple(x.shape)}"
            )
        if x.shape[-1] != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} features, received {x.shape[-1]}"
            )

        # Conv1d expects [batch, channels, time].
        curr_x = x[:, -1, :]
        x_t = x.transpose(1, 2)
        features = self.tcn(x_t)

        # Causal prediction at the current (last) timestep.
        parts = [features[:, :, -1]]
        if self.current_state_skip:
            parts.append(curr_x)
        if self.use_object_encoder:
            parts.append(self._encode_objects(objects, x.shape[0], x.dtype, x.device))
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    def forward(self, x: Tensor, objects: Tensor | None = None) -> Tensor:
        return self.head(self._encode_current(x, objects=objects))

    def forward_with_aux(self, x: Tensor, objects: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        current_features = self._encode_current(x, objects=objects)
        pred = self.head(current_features)
        aux_in = current_features[:, : self.channels[-1]]
        aux = self.aux_head(aux_in) if self.aux_head is not None else None
        return pred, aux


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(7)

    model = LateralPlanningTCN()
    example = torch.randn(8, 40, 16)
    output = model(example)

    print(model)
    print(f"Input shape:          {tuple(example.shape)}")
    print(f"Output shape:         {tuple(output.shape)}")
    print(f"Receptive field:      {model.receptive_field} timesteps")
    print(f"History represented:  {40 / 20:.2f} s at 20 Hz")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

