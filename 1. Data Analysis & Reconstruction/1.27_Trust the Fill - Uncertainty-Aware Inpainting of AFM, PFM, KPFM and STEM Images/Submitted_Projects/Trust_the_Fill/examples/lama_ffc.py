"""FFCResNetGenerator of LaMa, reduced to the options used by big-lama.

Source: https://github.com/advimman/lama, commit 786f5936b27fb3dacd2b1ad799e4de968ea697e7,
saicinpainting/training/modules/ffc.py. Copyright Samsung AI Center Moscow (LaMa authors),
licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
Based on Fast Fourier Convolution, Chi et al., NeurIPS 2020.

Changes: removed the unused options (local Fourier unit, squeeze-excitation, spatial transform,
spectral position encoding, 3D FFT, gating, output FFC block, discriminator); the Fourier unit
always runs in float32, also under autocast; type hints and docstrings. Module and attribute
names are unchanged, so the big-lama generator state dict loads with strict=True.
"""

import torch
from torch import nn

BIG_LAMA = {
    "input_channels": 4,
    "output_channels": 3,
    "base_channels": 64,
    "downsampling": 3,
    "blocks": 18,
    "global_ratio": 0.75,
}


class FourierUnit(nn.Module):
    """1x1 convolution on the real and imaginary parts of the 2D real FFT, in float32."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build the unit.

        Args:
            in_channels: input channels.
            out_channels: output channels.
        """
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the spectral convolution.

        Args:
            x: features, shape (batch, channels, height, width).

        Returns:
            Float32 features, shape (batch, out_channels, height, width).
        """
        batch = x.shape[0]
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            spectrum = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
            spectrum = torch.stack((spectrum.real, spectrum.imag), dim=-1)
            spectrum = spectrum.permute(0, 1, 4, 2, 3).contiguous()
            spectrum = spectrum.view((batch, -1) + spectrum.size()[3:])
            spectrum = self.relu(self.bn(self.conv_layer(spectrum)))
            spectrum = spectrum.view((batch, -1, 2) + spectrum.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
            spectrum = torch.complex(spectrum[:, :, :, :, 0], spectrum[:, :, :, :, 1])
            return torch.fft.irfftn(spectrum, s=x.shape[-2:], dim=(-2, -1), norm="ortho")


class SpectralTransform(nn.Module):
    """Global branch: 1x1 reduction, Fourier unit, 1x1 expansion."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        """Build the transform.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            stride: 1 or 2 (average pooling first).
        """
        super().__init__()
        self.downsample = nn.AvgPool2d(kernel_size=(2, 2), stride=2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the transform.

        Args:
            x: features, shape (batch, in_channels, height, width).

        Returns:
            Features, shape (batch, out_channels, height / stride, width / stride).
        """
        x = self.conv1(self.downsample(x))
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Fast Fourier convolution with a local and a global channel group."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ) -> None:
        """Build the four paths local/global to local/global.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: spatial kernel size of the local paths.
            ratio_gin: global share of the input channels.
            ratio_gout: global share of the output channels.
            stride: 1 or 2.
            padding: reflect padding of the local paths.
            dilation: dilation of the local paths.
        """
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.global_in_num = in_cg

        def local(inputs: int, outputs: int) -> nn.Module:
            if inputs == 0 or outputs == 0:
                return nn.Identity()
            return nn.Conv2d(inputs, outputs, kernel_size, stride, padding, dilation, 1, False, padding_mode="reflect")

        self.convl2l = local(in_cl, out_cl)
        self.convl2g = local(in_cl, out_cg)
        self.convg2l = local(in_cg, out_cl)
        self.convg2g = nn.Identity() if in_cg == 0 or out_cg == 0 else SpectralTransform(in_cg, out_cg, stride)
        self.gate = nn.Identity()

    def forward(self, x: tuple) -> tuple:
        """Mix the local and global groups.

        Args:
            x: tensor or (local, global) tuple; a missing group is the integer 0.

        Returns:
            (local, global) outputs; a missing group is the integer 0.
        """
        x_l, x_g = x if type(x) is tuple else (x, 0)
        out_xl, out_xg = 0, 0
        if self.ratio_gout != 1:
            out_xl = self.convl2l(x_l) + self.convg2l(x_g)
        if self.ratio_gout != 0:
            out_xg = self.convl2g(x_l) + self.convg2g(x_g)
        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    """FFC followed by batch normalization and activation for each group."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ) -> None:
        """Build the block.

        Args:
            in_channels: input channels.
            out_channels: output channels.
            kernel_size: spatial kernel size.
            ratio_gin: global share of the input channels.
            ratio_gout: global share of the output channels.
            stride: 1 or 2.
            padding: reflect padding.
            dilation: dilation.
        """
        super().__init__()
        self.ffc = FFC(in_channels, out_channels, kernel_size, ratio_gin, ratio_gout, stride, padding, dilation)
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = nn.Identity() if ratio_gout == 1 else nn.BatchNorm2d(out_channels - global_channels)
        self.bn_g = nn.Identity() if ratio_gout == 0 else nn.BatchNorm2d(global_channels)
        self.act_l = nn.Identity() if ratio_gout == 1 else nn.ReLU(inplace=True)
        self.act_g = nn.Identity() if ratio_gout == 0 else nn.ReLU(inplace=True)

    def forward(self, x: tuple) -> tuple:
        """Apply the block.

        Args:
            x: tensor or (local, global) tuple.

        Returns:
            (local, global) outputs.
        """
        x_l, x_g = self.ffc(x)
        return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))


class FFCResnetBlock(nn.Module):
    """Two FFC blocks with a residual connection on both groups."""

    def __init__(self, dim: int, ratio: float) -> None:
        """Build the block.

        Args:
            dim: channels.
            ratio: global share of the channels.
        """
        super().__init__()
        self.conv1 = FFC_BN_ACT(dim, dim, kernel_size=3, ratio_gin=ratio, ratio_gout=ratio, padding=1)
        self.conv2 = FFC_BN_ACT(dim, dim, kernel_size=3, ratio_gin=ratio, ratio_gout=ratio, padding=1)

    def forward(self, x: tuple) -> tuple:
        """Apply the block.

        Args:
            x: (local, global) tuple.

        Returns:
            (local, global) outputs.
        """
        x_l, x_g = x if type(x) is tuple else (x, 0)
        y_l, y_g = self.conv2(self.conv1((x_l, x_g)))
        return x_l + y_l, x_g + y_g


class ConcatTupleLayer(nn.Module):
    """Concatenate the (local, global) tuple along the channels."""

    def forward(self, x: tuple) -> torch.Tensor:
        """Concatenate.

        Args:
            x: (local, global) tuple.

        Returns:
            Tensor, shape (batch, channels, height, width).
        """
        x_l, x_g = x
        return x_l if not torch.is_tensor(x_g) else torch.cat(x, dim=1)


class FFCResNetGenerator(nn.Module):
    """LaMa generator: downsampling, FFC residual blocks, upsampling, sigmoid output."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        base_channels: int,
        downsampling: int,
        blocks: int,
        global_ratio: float,
    ) -> None:
        """Build the generator with the big-lama layout.

        Args:
            input_channels: image channels plus mask channel.
            output_channels: image channels.
            base_channels: channels after the first convolution (ngf).
            downsampling: number of stride-2 stages.
            blocks: number of FFC residual blocks.
            global_ratio: global share in the residual blocks.
        """
        super().__init__()
        model = [nn.ReflectionPad2d(3), FFC_BN_ACT(input_channels, base_channels, kernel_size=7, ratio_gin=0, ratio_gout=0)]
        for index in range(downsampling):
            channels = base_channels * 2**index
            ratio_gout = global_ratio if index == downsampling - 1 else 0
            model.append(FFC_BN_ACT(channels, channels * 2, kernel_size=3, ratio_gin=0, ratio_gout=ratio_gout, stride=2, padding=1))
        bottleneck = base_channels * 2**downsampling
        model += [FFCResnetBlock(bottleneck, global_ratio) for _ in range(blocks)]
        model.append(ConcatTupleLayer())
        for index in range(downsampling):
            channels = base_channels * 2 ** (downsampling - index)
            model += [
                nn.ConvTranspose2d(channels, channels // 2, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(channels // 2),
                nn.ReLU(True),
            ]
        model += [nn.ReflectionPad2d(3), nn.Conv2d(base_channels, output_channels, kernel_size=7, padding=0), nn.Sigmoid()]
        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inpaint.

        Args:
            x: image with zeros in the gaps and the mask (1 = missing), shape (batch, 4, height, width),
                sides divisible by 2**downsampling.

        Returns:
            Image in (0, 1), shape (batch, 3, height, width).
        """
        return self.model(x)
