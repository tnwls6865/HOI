import os
import logging

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from copy import deepcopy
from torchvision import transforms
from detectron2.data import transforms as T
from detectron2.data.detection_utils import read_image
from utils.model import align_and_update_state_dicts

from seg2hoi.utils import detectron2_transforms as seg2hoi_T

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    def __init__(self, opt, module: nn.Module):
        super(BaseModel, self).__init__()
        self.opt = opt
        self.model = module


    def forward(self, *inputs, **kwargs):
        outputs = self.model(*inputs, **kwargs)
        return outputs

    def inference(self, image_paths, task="hoi", thr=0.5, transform=None, random_resize=True):
        if transform is None:
            try:
                cfg_input = self.opt["VCOCO"]["INPUT"]
            except:
                cfg_input = self.opt["HICO"]["INPUT"]
                
            if random_resize:
                min_size = cfg_input["MIN_SIZE_TEST"]
                max_size = cfg_input["MAX_SIZE_TEST"]
                sample_style = cfg_input["MIN_SIZE_TRAIN_SAMPLING"]
                aug = T.ResizeShortestEdge(min_size, max_size, sample_style)
            else:
                image_size = cfg_input["IMAGE_SIZE"]
                aug = T.Resize((image_size, image_size))
                # aug = [seg2hoi_T.ResizeLargestEdge(image_size, image_size),
                #        T.FixedSizeCrop(crop_size=(image_size, image_size))]

        outputs = []
        org_images = []

        for image_path in image_paths:
            img = read_image(image_path, format="RGB")
            
            with torch.no_grad():
                height, width = img.shape[:2]
                orig_target_sizes = torch.as_tensor([int(height), int(width)])
                if type(aug) == list:
                    for aug_ in aug:
                        img = aug_.get_transform(img).apply_image(img)
                    image = img 
                else:
                    image = aug.get_transform(img).apply_image(img)
                image = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
                image.to(self.model.device)
                
                batched_inputs = {'image': image, 'orig_size' : orig_target_sizes, 'height': height, 'width': width}
                output = self.model([batched_inputs], inference_task=task, only_inference=True, thr=thr)
            
            outputs.append(output[0])
            org_images.append(img)

        return outputs, org_images
    
    def save_pretrained(self, save_dir):
        torch.save(self.model.state_dict(), os.path.join(save_dir, "model_state_dict.pt"))

    def from_pretrained(self, load_dir, load_only_encoder=True, load_all_params=True):
        state_dict = torch.load(load_dir, map_location='cpu')
        if "model" in state_dict.keys():
            state_dict = state_dict["model"]
        state_dict = align_and_update_state_dicts(self.model.state_dict(), state_dict, load_only_encoder, load_all_params)
        self.model.load_state_dict(state_dict, strict=False)
        return self