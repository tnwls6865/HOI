
import torch
import sys
from PIL import Image
import numpy as np
import sys
from numpy import random
from typing import Tuple

from fvcore.transforms.transform import (
    BlendTransform,
    CropTransform,
    HFlipTransform,
    NoOpTransform,
    PadTransform,
    Transform,
    TransformList,
    VFlipTransform,
)

from detectron2.data.transforms.augmentation import Augmentation
from detectron2.data.transforms.transform import ResizeTransform

# from detectron2.data import transforms as T

__all__ = [
    "ResizeLargestEdge",
    "ResizeLargestEdge_And_Padding",
]


class ResizeLargestEdge(Augmentation):
    """
    Resize the image while keeping the aspect ratio unchanged.
    It attempts to scale the larger edge to the given `large_edge_length`,
    as long as the longer edge does not exceed `max_size`.
    If `max_size` is reached, then downscale so that the longer edge does not exceed max_size.
    """

    @torch.jit.unused
    def __init__(
        self, large_edge_length, max_size=sys.maxsize, sample_style="range", interp=Image.BILINEAR
    ):
        """
        Args:
            large_edge_length (list[int]): If ``sample_style=="range"``,
                a [min, max] interval from which to sample the largest edge length.
                If ``sample_style=="choice"``, a list of largest edge lengths to sample from.
            max_size (int): maximum allowed longest edge length.
            sample_style (str): either "range" or "choice".
        """
        super().__init__()
        assert sample_style in ["range", "choice"], sample_style

        self.is_range = sample_style == "range"
        if isinstance(large_edge_length, int):
            large_edge_length = (large_edge_length, large_edge_length)
        if self.is_range:
            assert len(large_edge_length) == 2, (
                "large_edge_length must be two values using 'range' sample style."
                f" Got {large_edge_length}!"
            )
        self._init(locals())

    @torch.jit.unused
    def get_transform(self, image):
        h, w = image.shape[:2]
        if self.is_range:
            size = np.random.randint(self.large_edge_length[0], self.large_edge_length[1] + 1)
        else:
            size = np.random.choice(self.large_edge_length)
        if size == 0:
            return NoOpTransform()

        newh, neww = ResizeLargestEdge.get_output_shape(h, w, size, self.max_size)
        return ResizeTransform(h, w, newh, neww, self.interp)

    @staticmethod
    def get_output_shape(
        oldh: int, oldw: int, large_edge_length: int, max_size: int
    ) -> Tuple[int, int]:
        """
        Compute the output size given input size and target large edge length.
        """
        h, w = oldh, oldw
        size = large_edge_length * 1.0
        scale = size / max(h, w)
        if h > w:
            newh, neww = size, scale * w
        else:
            newh, neww = scale * h, size
        if min(newh, neww) > max_size:
            scale = max_size * 1.0 / min(newh, neww)
            newh = newh * scale
            neww = neww * scale
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        return (newh, neww)



class ResizeLargestEdge_And_Padding(Augmentation):
    """
    Resize the image while keeping the aspect ratio unchanged.
    It attempts to scale the larger edge to the given `large_edge_length`,
    as long as the longer edge does not exceed `max_size`.
    If `max_size` is reached, then downscale so that the longer edge does not exceed max_size.
    """

    @torch.jit.unused
    def __init__(
        self, large_edge_length, max_size=sys.maxsize, sample_style="range", interp=Image.BILINEAR
    ):
        """
        Args:
            large_edge_length (list[int]): If ``sample_style=="range"``,
                a [min, max] interval from which to sample the largest edge length.
                If ``sample_style=="choice"``, a list of largest edge lengths to sample from.
            max_size (int): maximum allowed longest edge length.
            sample_style (str): either "range" or "choice".
        """
        super().__init__()
        assert sample_style in ["range", "choice"], sample_style

        self.is_range = sample_style == "range"
        if isinstance(large_edge_length, int):
            large_edge_length = (large_edge_length, large_edge_length)
        if self.is_range:
            assert len(large_edge_length) == 2, (
                "large_edge_length must be two values using 'range' sample style."
                f" Got {large_edge_length}!"
            )
        self._init(locals())

    @torch.jit.unused
    def get_transform(self, image):
        h, w = image.shape[:2]
        if self.is_range:
            size = np.random.randint(self.large_edge_length[0], self.large_edge_length[1] + 1)
        else:
            size = np.random.choice(self.large_edge_length)
        if size == 0:
            return NoOpTransform()

        newh, neww = ResizeLargestEdge.get_output_shape(h, w, size, self.max_size)
        return ResizeTransform(h, w, newh, neww, self.interp)

    @staticmethod
    def get_output_shape(
        oldh: int, oldw: int, large_edge_length: int, max_size: int
    ) -> Tuple[int, int]:
        """
        Compute the output size given input size and target large edge length.
        """
        h, w = oldh, oldw
        size = large_edge_length * 1.0
        scale = size / max(h, w)
        if h > w:
            newh, neww = size, scale * w
        else:
            newh, neww = scale * h, size
        if min(newh, neww) > max_size:
            scale = max_size * 1.0 / min(newh, neww)
            newh = newh * scale
            neww = neww * scale
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        return (newh, neww)
