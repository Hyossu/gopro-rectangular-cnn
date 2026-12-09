import torch
from torch import nn
from torch.nn import functional as F


BLOCK_KERNELS = {
    "square": ((3, 3), (3, 3)),
    "rectangular": ((1, 5), (5, 1)),
}


class ResidualBlock(nn.Module):
    def __init__(self, channels, block_kernel="square"):
        super().__init__()
        first_kernel, second_kernel = BLOCK_KERNELS[block_kernel]
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, first_kernel, padding=tuple(size // 2 for size in first_kernel)),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, second_kernel, padding=tuple(size // 2 for size in second_kernel)),
        )

    def forward(self, x):
        return x + self.layers(x)


class ResidualUNet(nn.Module):
    """Three feature scales, residual blocks, skip connections and RGB residual."""
    alignment = 4

    def __init__(self, channels=32, blocks=2, block_kernel="square"):
        super().__init__()
        self.block_kernel = block_kernel

        def stage(width, count):
            return nn.Sequential(*(ResidualBlock(width, block_kernel) for _ in range(count)))

        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.encoder1 = stage(channels, blocks)
        self.down1 = nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1)
        self.encoder2 = stage(2 * channels, blocks)
        self.down2 = nn.Conv2d(2 * channels, 4 * channels, 3, stride=2, padding=1)
        self.center = stage(4 * channels, 2 * blocks)
        self.up2 = nn.Sequential(nn.Conv2d(4 * channels, 8 * channels, 1), nn.PixelShuffle(2))
        self.decoder2 = stage(2 * channels, blocks)
        self.up1 = nn.Sequential(nn.Conv2d(2 * channels, 4 * channels, 1), nn.PixelShuffle(2))
        self.decoder1 = stage(channels, blocks)
        self.head = nn.Conv2d(channels, 3, 3, padding=1)
        self.radius = 16 + 32 * blocks
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        for layer in self.modules():
            if isinstance(layer, ResidualBlock):
                nn.init.normal_(layer.layers[-1].weight, std=0.01)
        nn.init.normal_(self.head.weight, std=0.001)

    def forward(self, x):
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, -width % 4, 0, -height % 4))
        detail = self.encoder1(self.stem(padded))
        middle = self.encoder2(self.down1(detail))
        coarse = self.center(self.down2(middle))
        decoded = self.decoder2(middle + self.up2(coarse))
        decoded = self.decoder1(detail + self.up1(decoded))
        return x + self.head(decoded)[..., :height, :width]
