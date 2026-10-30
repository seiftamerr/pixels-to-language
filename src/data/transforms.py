"""Image transforms and the augmentation strategy.

Design decisions (justify these in the report):
  * Horizontal flip: a bird facing left is still the same species.
  * NO vertical flip / large rotations: birds are never upside down in the test data.
  * RandomResizedCrop with scale >= 0.6: birds are small in many photos, a very aggressive
    crop can remove the bird and leave only background (label noise).
  * Colour jitter is mild and hue is (almost) untouched: colour is the main cue for species
    (e.g. "Vermilion Flycatcher" is red), so hue shifts would corrupt labels.
  * RandomErasing simulates occlusion by branches/leaves.
  * Evaluation: Resize(1.14x) + CenterCrop, the standard ImageNet protocol.
"""
from __future__ import annotations

from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

AUGMENTATION_LEVELS = ("none", "light", "standard", "strong")


def build_eval_transform(image_size: int = 224, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> T.Compose:
    resize = int(round(image_size * 256 / 224))
    return T.Compose(
        [
            T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def build_train_transform(
    image_size: int = 224, level: str = "standard", mean=IMAGENET_MEAN, std=IMAGENET_STD
) -> T.Compose:
    if level not in AUGMENTATION_LEVELS:
        raise ValueError(f"augmentation level must be one of {AUGMENTATION_LEVELS}, got {level!r}")
    if level == "none":
        return build_eval_transform(image_size, mean, std)

    bicubic = T.InterpolationMode.BICUBIC
    if level == "light":
        ops = [
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0), interpolation=bicubic),
            T.RandomHorizontalFlip(),
        ]
        tail = [T.ToTensor(), T.Normalize(mean, std)]
    elif level == "standard":
        ops = [
            T.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10, interpolation=T.InterpolationMode.BILINEAR),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        ]
        tail = [T.ToTensor(), T.Normalize(mean, std), T.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random")]
    else:  # strong
        ops = [
            T.RandomResizedCrop(image_size, scale=(0.5, 1.0), ratio=(0.75, 1.33), interpolation=bicubic),
            T.RandomHorizontalFlip(),
            T.TrivialAugmentWide(interpolation=T.InterpolationMode.BILINEAR),
        ]
        tail = [T.ToTensor(), T.Normalize(mean, std), T.RandomErasing(p=0.35, scale=(0.02, 0.2), value="random")]
    return T.Compose(ops + tail)


def build_plain_transform(image_size: int = 224) -> T.Compose:
    """Resize + crop WITHOUT normalisation, for visualising samples."""
    return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), T.ToTensor()])


def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """(C,H,W) or (B,C,H,W) normalised tensor -> same shape in [0,1]."""
    import torch

    m = torch.tensor(mean, device=tensor.device).view(-1, 1, 1)
    s = torch.tensor(std, device=tensor.device).view(-1, 1, 1)
    return (tensor * s + m).clamp(0, 1)
