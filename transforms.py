import albumentations as alb
from albumentations.pytorch.transforms import ToTensorV2
import cv2


def create_data_transforms(opt):
    data_transform = {
        "PN": alb.Compose(
            [
                alb.GaussNoise(var_limit=(1.0, 3.0), mean=0, per_channel=True, p=1),
                alb.RandomGamma(gamma_limit=(95, 105), p=1),
                alb.RandomResizedCrop(
                    opt["datasets"]["image_size"],
                    opt["datasets"]["image_size"],
                    scale=(0.3, 1.0),
                    p=1,
                ),
                alb.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ToTensorV2(),
            ]
        ),
        "VE": alb.Compose(
            [
                alb.RandomBrightnessContrast(p=1),
                alb.HueSaturationValue(p=1),
                alb.GaussianBlur(blur_limit=3, sigma_limit=0, p=1),
                alb.RandomResizedCrop(
                    opt["datasets"]["image_size"],
                    opt["datasets"]["image_size"],
                    scale=(0.9, 1.0),
                    p=1,
                ),
                alb.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ToTensorV2(),
            ]
        ),
        "LIC": alb.Compose(
            [
                alb.ImageCompression(quality_lower=60, quality_upper=100, p=1),
                alb.Downscale(scale_min=0.5, scale_max=0.8, p=1),
                alb.RandomResizedCrop(
                    opt["datasets"]["image_size"],
                    opt["datasets"]["image_size"],
                    scale=(0.9, 1.0),
                    p=1,
                ),
                alb.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ToTensorV2(),
            ]
        ),
    }
    return data_transform
