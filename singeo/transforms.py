import random

import albumentations as A
import cv2
import torch
from albumentations.core.transforms_interface import ImageOnlyTransform
from albumentations.pytorch import ToTensorV2


def get_dynamic_rotate_prob(epoch, max_epoch, min_prob=1.0, max_prob=0.25):
    return min_prob - (min_prob - max_prob) * (epoch / max_epoch)


def get_dynamic_fov(epoch, max_epoch, fov_start=360.0, fov_end=90.0):
    return fov_start - (fov_start - fov_end) * (epoch / max_epoch)


class DynamicRandomRotate(ImageOnlyTransform):
    def __init__(self, always_apply=False, p=1.0, keep_prob=1.0):
        super().__init__(always_apply, p)
        self.keep_prob = keep_prob

    def apply(self, img, **params):
        rand = random.random()
        if rand < self.keep_prob:
            return img
        elif rand < self.keep_prob + (1 - self.keep_prob) / 2:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        else:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def build_satellite_dynamic_transforms(image_size_sat, mean, std, rotate_prob):
    return A.Compose(
        [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            DynamicRandomRotate(p=1.0, keep_prob=rotate_prob),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.4, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * image_size_sat[0]),
                        max_width=int(0.2 * image_size_sat[0]),
                        min_holes=10,
                        min_height=int(0.1 * image_size_sat[0]),
                        min_width=int(0.1 * image_size_sat[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )


class RandomRotateWithProb_50(ImageOnlyTransform):
    def __init__(self, always_apply=False, p=1.0):
        super(RandomRotateWithProb_50, self).__init__(always_apply, p)

    def apply(self, img, **params):
        rand = random.random()

        if rand < 0.5:
            return img
        elif rand < 0.75:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        else:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


class Cut(ImageOnlyTransform):
    def __init__(self, cutting=None, always_apply=False, p=1.0):

        super(Cut, self).__init__(always_apply, p)
        self.cutting = cutting

    def apply(self, image, **params):

        if self.cutting:
            image = image[self.cutting : -self.cutting, :, :]

        return image

    def get_transform_init_args_names(self):
        return ("cutting",)


class LimitedFoV(ImageOnlyTransform):
    def __init__(self, fov=360.0):
        super().__init__(always_apply=bool(fov), p=0.5)
        self.fov = fov

    def apply(self, x, **params):

        if self.fov > 0:
            angle = random.randint(0, 359)
            rotate_index = int(angle / 360.0 * x.shape[2])
            fov_index = int(self.fov / 360.0 * x.shape[2])
            if rotate_index > 0:
                img_shift = torch.zeros(x.shape)
                img_shift[:, :, :rotate_index] = x[:, :, -rotate_index:]
                img_shift[:, :, rotate_index:] = x[:, :, : (x.shape[2] - rotate_index)]
            else:
                img_shift = x
            return img_shift[:, :, :fov_index]
        else:
            return x


def get_transforms_val(
    image_size_sat,
    img_size_ground,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
    ground_cutting=0,
    fov=0.0,
    rotate=False,
    mask_ratio=0.0,
):

    satellite_transforms = A.Compose(
        [
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    ground_transforms = A.Compose(
        [
            Cut(cutting=ground_cutting, p=1.0),
            A.Resize(
                img_size_ground[0],
                img_size_ground[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
            LimitedFoV(fov=fov),
        ]
    )

    return satellite_transforms, ground_transforms


def get_transforms_train_singeo(
    image_size_sat,
    img_size_ground,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
    ground_cutting=0,
    fov=180,
):

    satellite_transforms = A.Compose(
        [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.4, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * image_size_sat[0]),
                        max_width=int(0.2 * image_size_sat[0]),
                        min_holes=10,
                        min_height=int(0.1 * image_size_sat[0]),
                        min_width=int(0.1 * image_size_sat[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    satellite_transforms_con = A.Compose(
        [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.4, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * image_size_sat[0]),
                        max_width=int(0.2 * image_size_sat[0]),
                        min_holes=10,
                        min_height=int(0.1 * image_size_sat[0]),
                        min_width=int(0.1 * image_size_sat[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    ground_transforms = A.Compose(
        [
            Cut(cutting=ground_cutting, p=1.0),
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                img_size_ground[0],
                img_size_ground[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.5, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * img_size_ground[0]),
                        max_width=int(0.2 * img_size_ground[0]),
                        min_holes=10,
                        min_height=int(0.1 * img_size_ground[0]),
                        min_width=int(0.1 * img_size_ground[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    ground_transforms_con = A.Compose(
        [
            Cut(cutting=ground_cutting, p=1.0),
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                img_size_ground[0],
                img_size_ground[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.5, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * img_size_ground[0]),
                        max_width=int(0.2 * img_size_ground[0]),
                        min_holes=10,
                        min_height=int(0.1 * img_size_ground[0]),
                        min_width=int(0.1 * img_size_ground[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
            LimitedFoV(fov=fov),
        ]
    )

    return (
        satellite_transforms,
        satellite_transforms_con,
        ground_transforms,
        ground_transforms_con,
    )


def get_transforms_train_singeo_rot(
    image_size_sat,
    img_size_ground,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
    ground_cutting=0,
    fov=180,
):

    satellite_transforms = A.Compose(
        [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.4, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * image_size_sat[0]),
                        max_width=int(0.2 * image_size_sat[0]),
                        min_holes=10,
                        min_height=int(0.1 * image_size_sat[0]),
                        min_width=int(0.1 * image_size_sat[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    satellite_transforms_con_rot = A.Compose(
        [
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                image_size_sat[0],
                image_size_sat[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            # Rot occasion
            RandomRotateWithProb_50(p=1.0),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.4, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * image_size_sat[0]),
                        max_width=int(0.2 * image_size_sat[0]),
                        min_holes=10,
                        min_height=int(0.1 * image_size_sat[0]),
                        min_width=int(0.1 * image_size_sat[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    ground_transforms = A.Compose(
        [
            Cut(cutting=ground_cutting, p=1.0),
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                img_size_ground[0],
                img_size_ground[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.5, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * img_size_ground[0]),
                        max_width=int(0.2 * img_size_ground[0]),
                        min_holes=10,
                        min_height=int(0.1 * img_size_ground[0]),
                        min_width=int(0.1 * img_size_ground[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
        ]
    )

    ground_transforms_con = A.Compose(
        [
            Cut(cutting=ground_cutting, p=1.0),
            A.ImageCompression(quality_lower=90, quality_upper=100, p=0.5),
            A.Resize(
                img_size_ground[0],
                img_size_ground[1],
                interpolation=cv2.INTER_LINEAR_EXACT,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.15,
                always_apply=False,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.AdvancedBlur(p=1.0),
                    A.Sharpen(p=1.0),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GridDropout(ratio=0.5, p=1.0),
                    A.CoarseDropout(
                        max_holes=25,
                        max_height=int(0.2 * img_size_ground[0]),
                        max_width=int(0.2 * img_size_ground[0]),
                        min_holes=10,
                        min_height=int(0.1 * img_size_ground[0]),
                        min_width=int(0.1 * img_size_ground[0]),
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.Normalize(mean, std),
            ToTensorV2(),
            LimitedFoV(fov=fov),
        ]
    )

    return (
        satellite_transforms,
        satellite_transforms_con_rot,
        ground_transforms,
        ground_transforms_con,
    )
