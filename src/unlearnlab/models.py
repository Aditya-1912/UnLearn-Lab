import torch
from torch import nn


def model(name):
    if name == "resnet18":
        from torchvision.models import resnet18

        net = resnet18(num_classes=10)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net
    if name == "tiny":
        return nn.Sequential(nn.AvgPool2d(8), nn.Flatten(), nn.Linear(48, 10))
    if name != "smallcnn":
        raise ValueError(name)
    blocks = []
    channels = 3
    for width in [64, 128, 256]:
        blocks.extend(
            [
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
        channels = width
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 10))


class Images:
    """On-device uint8 CIFAR cache. All batching uses explicit generators, no workers."""

    def __init__(self, x, y, device):
        self.device = device
        self.x = torch.as_tensor(x, device=device).permute(0, 3, 1, 2).contiguous()
        self.y = torch.as_tensor(y, device=device)
        self.mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device)[None, :, None, None]
        self.std = torch.tensor([0.247, 0.2435, 0.2616], device=device)[None, :, None, None]

    def batch(self, ids, generator=None):
        i = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        x = self.x[i].float() / 255
        if generator is not None:
            x = nn.functional.pad(x, (4, 4, 4, 4))
            row, col = torch.randint(9, (2, len(i), 1, 1), device=self.device, generator=generator)
            axis = torch.arange(32, device=self.device)
            flip = torch.rand((len(i), 1, 1), device=self.device, generator=generator) < 0.5
            index = (row + axis[:, None]) * 40 + col + torch.where(flip, 31 - axis, axis)
            x = (
                x.flatten(2)
                .gather(2, index.reshape(len(i), 1, -1).expand(-1, 3, -1))
                .reshape(-1, 3, 32, 32)
            )
        return (x - self.mean) / self.std, self.y[i]
