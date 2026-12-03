import copy
import torch
import numpy as np
from PIL import Image
import cv2 

from torchvision import transforms

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from seg2hoi.utils import detectron2_transforms as seg2hoi_T

from detectron2.structures import (
    Boxes,
    BoxMode,
    Instances,
)

from seg2hoi.utils import configurable
from utils.box_ops import box_xyxy_to_cxcywh

__all__ = ["VCOCODatasetMapper"]


# def build_transform_gen(cfg, is_train):
#     """
#     Create a list of default :class:`Augmentation` from config.
#     Now it includes resizing and flipping.
#     Returns:
#         list[Augmentation]
#     """
#     if is_train:
#         cfg_input = cfg["INPUT"]
#         min_size = cfg_input["MIN_SIZE_TRAIN"]
#         max_size = cfg_input["MAX_SIZE_TRAIN"]
#         sample_style = cfg_input["MIN_SIZE_TRAIN_SAMPLING"]
#         augmentation = [T.ResizeShortestEdge(min_size, max_size, sample_style)]
        
#         if cfg_input["RANDOM_FLIP"] != "none":
#             augmentation.append(
#                 T.RandomFlip(
#                     horizontal=cfg_input["RANDOM_FLIP"] == "horizontal",
#                     vertical=cfg_input["RANDOM_FLIP"] == "vertical",
#                 )
#             )
#     else:
#         cfg_input = cfg["INPUT"]
#         min_size = cfg_input["MIN_SIZE_TEST"]
#         max_size = cfg_input["MAX_SIZE_TEST"]
#         sample_style = cfg_input["MIN_SIZE_TRAIN_SAMPLING"]
#         augmentation = [T.ResizeShortestEdge(min_size, max_size, sample_style)]

#     return augmentation

def build_transform_gen(cfg, is_train):
    """
    Create a list of default :class:`Augmentation` from config.
    Now it includes resizing and flipping.
    Returns:
        list[Augmentation]
    """
    print("VCOCO transform_gen !!!")

    if is_train:

        cfg_input = cfg["INPUT"]
        image_size = cfg_input["IMAGE_SIZE"]
        min_scale = cfg_input["MIN_SCALE"]
        max_scale = cfg_input["MAX_SCALE"]
        augmentation = []

        enable_scale = False
        if cfg_input.get("SCALE", None):
            enable_scale = cfg_input["SCALE"]["ENABLED"]

        if enable_scale:
            if cfg_input["RANDOM_FLIP"] != "none":
                augmentation.append(
                    seg2hoi_T.RandomFlip(
                        horizontal=cfg_input["RANDOM_FLIP"] == "horizontal",
                        vertical=cfg_input["RANDOM_FLIP"] == "vertical",
                    )
                )
            augmentation.extend(
                [     
                    seg2hoi_T.ResizeScale(
                        min_scale=min_scale,
                        max_scale=max_scale,
                        target_height=image_size,
                        target_width=image_size,
                    ),
                    seg2hoi_T.FixedSizeCrop(crop_size=(image_size, image_size)),
                ]
            )
        else:
            augmentation = [
                seg2hoi_T.ResizeShortestEdge(
                    cfg_input['MIN_SIZE_TRAIN'],
                    cfg_input['MAX_SIZE_TRAIN'],
                    cfg_input['MIN_SIZE_TRAIN_SAMPLING'],
                )
            ]

            if cfg_input["RANDOM_FLIP"] != "none":
                augmentation.append(
                    seg2hoi_T.RandomFlip(
                        horizontal=cfg_input["RANDOM_FLIP"] == "horizontal",
                        vertical=cfg_input["RANDOM_FLIP"] == "vertical",
                    )
                )
    else:
        cfg_input = cfg["INPUT"]
        image_size = cfg_input["IMAGE_SIZE"]
        eval_load_with_pad = cfg_input.get("EVAL_LOAD_WITH_PAD", False)

        augmentation = []

        if not eval_load_with_pad:
            augmentation.extend(
                [
                    T.Resize((image_size, image_size))
                ]
            )
        else:
            augmentation.extend(
                [
                    seg2hoi_T.ResizeLargestEdge(image_size, image_size), # new 
                    T.FixedSizeCrop(crop_size=(image_size, image_size)),

                ]
            )
    return augmentation


# def ResizeLargestEdge(img:torch.Tensor):
#     # 1024로 바꿈 
#     h, w = img.shape[:2]
    
#     # 이미지의 높이와 너비 중 더 큰 쪽을 찾습니다.
#     max_dim = max(h, w)
#     # 큰 쪽을 1024 픽셀로 만들고, 비율을 유지하여 다른 쪽을 조정합니다.
#     scale_factor = 1024 / max_dim
#     new_h = int(h * scale_factor)
#     new_w = int(w * scale_factor)
#     # 조정된 이미지를 resize하여 1024 픽셀 이내로 만듭니다.
#     resized_img = cv2.resize(img, (new_w, new_h))
    
#     output_img = np.zeros((1024,1024,3), dtype=np.uint8)

#     output_img[:resized_img.shape[0], :resized_img.shape[1], :] = resized_img
    
#     return output_img


# def build_transform_gen(cfg, is_train):
#     """
#     Create a list of :class:`TransformGen` from config.
#     Returns:
#         list[TransformGen]
#     """
#     cfg_input = cfg["INPUT"]
#     if is_train:
#         min_size = cfg_input['MIN_SIZE_TRAIN']
#         max_size = cfg_input['MAX_SIZE_TRAIN']
#         sample_style = cfg_input['MIN_SIZE_TRAIN_SAMPLING']
#     else:
#         min_size = cfg_input['MIN_SIZE_TEST']
#         max_size = cfg_input['MAX_SIZE_TEST']
#         sample_style = "choice"

#     if sample_style == "range":
#         assert len(min_size) == 2, "more than 2 ({}) min_size(s) are provided for ranges".format(len(min_size))

#     tfm_gens = []
#     if is_train:
#         tfm_gens.append(T.RandomFlip())
    
#     enable_scale = False
#     if cfg_input.get("SCALE", None):
#         enable_scale = cfg_input["SCALE"]["ENABLED"]
    
#     if not is_train and enable_scale:
#         image_size = cfg_input["IMAGE_SIZE"]
#         tfm_gens.extend(
#             [
#                 T.Resize((image_size, image_size)),
#             ]
#         )
#     else:
#         tfm_gens.append(T.ResizeShortestEdge(min_size, max_size, sample_style))

#     return tfm_gens

class VCOCODatasetMapper:
    @configurable
    def __init__(
        self,
        is_train=True,
        tfm_gens=None,
        image_format=None,
        num_queries=100,
        crop_gen=True,
    ):

        self.is_train = is_train
        self.tfm_gens = tfm_gens
        print("vcoco mapper's tfm_gens : ", tfm_gens)
        self.img_format = image_format
        self.num_queries = num_queries        

        scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
        
        if crop_gen:
            print("use crop")
            
        if crop_gen and is_train:
            self.crop_gen = [
                T.ResizeShortestEdge([400, 500, 600], sample_style="choice"),
                T.RandomCrop("absolute", [384, 600]),
                T.ResizeShortestEdge(scales, sample_style="choice"),
            ]
        else:
            self.crop_gen = None

        self._valid_obj_ids = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13,
                               14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                               24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
                               37, 38, 39, 40, 41, 42, 43, 44, 46, 47,
                               48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
                               58, 59, 60, 61, 62, 63, 64, 65, 67, 70,
                               72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                               82, 84, 85, 86, 87, 88, 89, 90)
        
        self._valid_verb_ids = range(29)

    @classmethod
    def from_config(cls, cfg, is_train=True):
        # Build augmentation
        print("I am in this function")

        tfm_gens = build_transform_gen(cfg, is_train)

        ret = {
            "is_train": is_train,
            "tfm_gens": tfm_gens,
            "image_format": cfg["INPUT"].get("FORMAT", "RGB"),
        }
        
        cls.img_size = cfg['INPUT']['IMAGE_SIZE']
        cls.eval_load_with_pad = cfg['INPUT'].get("EVAL_LOAD_WITH_PAD", False)
        
        return ret

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)
        # image
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)

        org_h, org_w = image.shape[0], image.shape[1]
        dataset_dict["orig_size"] = torch.as_tensor([int(org_h), int(org_w)])
        
        # print("self.eval_load_with_pad and not self.is_train ", self.eval_load_with_pad, self.is_train)
        if self.eval_load_with_pad and not self.is_train:
            new_h, new_w = seg2hoi_T.ResizeLargestEdge.get_output_shape(org_h, org_w, self.img_size, self.img_size)
            dataset_dict["new_size"] = torch.as_tensor([int(new_h), int(new_w)])
        
        if self.is_train and len(dataset_dict["annotations"]) > self.num_queries:
            dataset_dict["annotations"] = dataset_dict["annotations"][:self.num_queries]
        
        # image, transforms = T.apply_transform_gens(self.tfm_gens, image)

        # print("apply transform gen : ", self.tfm_gens, image.shape)

        if self.crop_gen is None:
            image, transforms_first = T.apply_transform_gens(self.tfm_gens[:-1], image)
        else:
            # print("Crop use !!!")
            if np.random.rand() > 0.5:
                image, transforms_first = T.apply_transform_gens(self.tfm_gens[:-1], image)
            else:
                image, transforms_first = T.apply_transform_gens(
                    self.tfm_gens[:-1] + self.crop_gen , image
                )
        
        rsz_image_shape = image.shape[:2] # h, w
        rsz_image_shape = list(np.clip(np.array(rsz_image_shape), a_max=1024, a_min=0))
        
        if self.is_train:
            dataset_dict["new_size"] = torch.as_tensor([int(rsz_image_shape[0]), int(rsz_image_shape[1])])

        image, transforms = T.apply_transform_gens(self.tfm_gens[-1:], image)
        transforms = transforms_first + transforms
        

        image_shape = image.shape[:2] # h, w
        h, w = image_shape[0], image_shape[1]
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        
        if not self.is_train:
            valid_instances = self._get_valid_instances(dataset_dict)
            dataset_dict["instances"] = valid_instances
            dataset_dict.pop("annotations", None)
            return dataset_dict

        dataset_dict['width'] = int(w)
        dataset_dict['height'] = int(h)
        if "annotations" in dataset_dict:
            boxes = [obj["bbox"] for obj in dataset_dict["annotations"]]
            boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)

            annos = [
                self._transform_instance_annotations(obj, transforms, rsz_image_shape)
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0
            ]
            
            instances = self._annotations_to_instances(annos, image_shape)            
            dataset_dict["instances"] = instances

            hoi_annos = [hoi_anno for hoi_anno in dataset_dict.pop("hoi_annotation")]
            file_names = dataset_dict["file_name"]
            dataset_dict["hoi_instances"] = self._annotations_to_hoi_instances(instances, hoi_annos, file_names)
        return dataset_dict


    @staticmethod
    def _transform_instance_annotations(annotation, transforms, image_size):
        if isinstance(transforms, (tuple, list)):
            transforms = T.TransformList(transforms)
        bbox = annotation["bbox"]
        bbox = transforms.apply_box(np.array([bbox]))[0].clip(min=0)
        annotation["bbox"] = np.minimum(bbox, list(image_size + image_size)[::-1])
        annotation["bbox_mode"] = BoxMode.XYXY_ABS
        return annotation
    
    def _annotations_to_instances(self, annos, image_size):
        if self.is_train:
            # boxes = np.array([obj["bbox"] for obj in annos])
            boxes = [obj['bbox'] for obj in annos]
            boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            target = Instances(image_size)
            h, w = image_size[0], image_size[1]
            # tmp_boxes = Boxes(boxes)
            boxes[:, 0::2].clamp_(min=0, max=image_size[1])
            boxes[:, 1::2].clamp_(min=0, max=image_size[0])
            keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
            boxes = boxes[keep]

            nomalized_box = box_xyxy_to_cxcywh(boxes)
            nomalized_box = nomalized_box / torch.tensor([w, h, w, h], dtype=torch.float32)
            target.gt_boxes = Boxes(nomalized_box)
            
            classes = [
                (i, self._valid_obj_ids.index(obj["category_id"]))
                for i, obj in enumerate(annos)
            ]

            classes = torch.tensor(classes, dtype=torch.int64)
            classes = classes[keep]
            kept_box_indices = [label[0] for label in classes]
            classes = classes[:, 1]

            target.gt_classes = classes
            target.gt_kept_box_indices = kept_box_indices

        return target

    def _annotations_to_hoi_instances(self, instances, hoi_annos, file_names):
        obj_labels, verb_labels, sub_boxes, obj_boxes = [], [], [], []
        sub_obj_pairs = []
        for hoi in hoi_annos:
            if hoi["subject_id"] not in instances.gt_kept_box_indices or (
                hoi["object_id"] != -1 and hoi["object_id"] not in instances.gt_kept_box_indices
            ):
                continue
            sub_obj_pair = (hoi["subject_id"], hoi["object_id"])
            if sub_obj_pair in sub_obj_pairs:
                verb_labels[sub_obj_pairs.index(sub_obj_pair)][self._valid_verb_ids.index(hoi["category_id"])] = 1
            else:
                sub_obj_pairs.append(sub_obj_pair)
                if hoi["object_id"] == -1:
                    obj_labels.append(torch.tensor(len(self._valid_obj_ids)))
                else:
                    obj_labels.append(instances.gt_classes[instances.gt_kept_box_indices.index(hoi["object_id"])])
                verb_label = [0 for _ in range(len(self._valid_verb_ids))]
                verb_label[self._valid_verb_ids.index(hoi["category_id"])] = 1
                sub_box = instances.gt_boxes.tensor[instances.gt_kept_box_indices.index(hoi["subject_id"])]
                if hoi["object_id"] == -1:
                    obj_box = torch.zeros((4,), dtype=torch.float32)
                else:
                    obj_box = instances.gt_boxes.tensor[instances.gt_kept_box_indices.index(hoi["object_id"])]
                verb_labels.append(verb_label)
                sub_boxes.append(sub_box)
                obj_boxes.append(obj_box)

        hoi_instacnes = {}
        hoi_instacnes["file_name"] = file_names
        if len(sub_obj_pairs) == 0:
            hoi_instacnes["obj_labels"] = torch.zeros((0,), dtype=torch.int64)
            hoi_instacnes["verb_labels"] = torch.zeros(
                (0, len(self._valid_verb_ids)), dtype=torch.float32
            )
            hoi_instacnes["sub_boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            hoi_instacnes["obj_boxes"] = torch.zeros((0, 4), dtype=torch.float32)
        else:
            hoi_instacnes["obj_labels"] = torch.stack(obj_labels)
            hoi_instacnes["verb_labels"] = torch.as_tensor(
                verb_labels, dtype=torch.float32
            )
            hoi_instacnes["sub_boxes"] = torch.stack(sub_boxes)
            hoi_instacnes["obj_boxes"] = torch.stack(obj_boxes)
        return hoi_instacnes
    
    def _get_valid_instances(self, dataset_dict):
        valid_instances = {}
        boxes = [obj["bbox"] for obj in dataset_dict["annotations"]]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        classes = [self._valid_obj_ids.index(obj["category_id"]) for obj in dataset_dict["annotations"]]
        classes = torch.tensor(classes, dtype=torch.int64)
        valid_instances["boxes"] = boxes
        valid_instances["labels"] = classes
        valid_instances["id"] = dataset_dict["id"]
        valid_instances["img_id"] = int(dataset_dict["file_name"].rstrip(".jpg").split("/")[-1].split("_")[-1])
        valid_instances["filename"] = dataset_dict["file_name"]
        hois = []
        for hoi in dataset_dict["hoi_annotation"]:
            hois.append(
                (
                    hoi["subject_id"],
                    hoi["object_id"],
                    self._valid_verb_ids.index(hoi["category_id"]),
                )
            )
        valid_instances["hois"] = torch.as_tensor(hois, dtype=torch.int64)
        return valid_instances