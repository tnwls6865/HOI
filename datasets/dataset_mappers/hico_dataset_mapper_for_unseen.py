import copy
import torch
import numpy as np
from PIL import Image

from torchvision import transforms

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from seg2hoi.utils import detectron2_transforms as seg2hoi_T

from detectron2.structures import (
    Boxes,
    BoxMode,
    Instances,
)
from detectron2.data import MetadataCatalog


from detectron2.config import configurable
from utils.box_ops import box_xyxy_to_cxcywh

from datasets.utils.hico_utils import hico_text_label, hico_unseen_index
import json 

__all__ = ["HICODatasetMapper"]

def build_transform_gen(cfg, is_train):
    """
    Create a list of default :class:`Augmentation` from config.
    Now it includes resizing and flipping.
    Returns:
        list[Augmentation]
    """
    if is_train:
        cfg_input = cfg["INPUT"]
        image_size = cfg_input["IMAGE_SIZE"]
        min_scale = cfg_input["MIN_SCALE"]
        max_scale = cfg_input["MAX_SCALE"]

        augmentation = []

        if cfg_input["RANDOM_FLIP"] != "none":
            augmentation.append(
                T.RandomFlip(
                    horizontal=cfg_input["RANDOM_FLIP"] == "horizontal",
                    vertical=cfg_input["RANDOM_FLIP"] == "vertical",
                )
            )

        augmentation.extend(
            [
                T.ResizeScale(
                    min_scale=min_scale,
                    max_scale=max_scale,
                    target_height=image_size,
                    target_width=image_size,
                ),
                T.FixedSizeCrop(crop_size=(image_size, image_size)),
            ]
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

# Hico-det for human object interaction
class HICODatasetMapper:
    @configurable
    def __init__(
        self,
        cfg,
        is_train=True,
        tfm_gens=None,
        image_format=None,
        min_size_test=None,
        max_size_test=None,
        num_queries=100,
        crop_gen=True,
    ):
        self.is_train = is_train
        # print("self.is_train : ", is_train)
        # print("tfm_gens : ", tfm_gens)
        self.tfm_gens = build_transform_gen(cfg, is_train)
        
        # if is_train:
        #     dataset_meta_catalog = MetadataCatalog.get(cfg['DATASETS']['TRAIN'][-1])
        # else:
        #     dataset_meta_catalog = MetadataCatalog.get(cfg['DATASETS']['TEST'][-1])
        
        # with open(dataset_meta_catalog.json_file, 'r') as f:
        #     self.annotations = json.load(f)
                
        self.img_format = image_format
        self.min_size_test = min_size_test
        self.max_size_test = max_size_test
        self.num_queries = num_queries
                
        self.img_size = cfg['INPUT']['IMAGE_SIZE']
        self.eval_load_with_pad = cfg['INPUT'].get("EVAL_LOAD_WITH_PAD", False)
        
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
        
        self._valid_verb_ids = list(range(1, 118))

        self.unseen_index = hico_unseen_index.get(cfg['DATASETS'].get('ZERO_SHOT_TYPE','default'), [])

        self.text_label_dict = hico_text_label
        self.text_label_ids = list(self.text_label_dict.keys())
        if is_train and len(self.unseen_index) != 0:
            tmp = []
            for idx, k in enumerate(self.text_label_ids):
                if idx in self.unseen_index:
                    continue
                else:
                    tmp.append(k)
            self.text_label_ids = tmp

        print("For unseen dataset ")
        # print("text_labels_idx : ", self.text_label_ids)
        print("text_labels_ size : ", len(self.text_label_ids))
        # print("self.unseen_index : ", self.unseen_index)
        print("self.unseen_index size : ", len(self.unseen_index))

    @classmethod
    def from_config(cls, cfg, is_train=True):
        # Build augmentation
        tfm_gens = build_transform_gen(cfg, is_train)

        ret = {
            "is_train": is_train,
            "tfm_gens": tfm_gens,
            "image_format": cfg["INPUT"].get("FORMAT", "RGB"),
            "min_size_test": cfg["INPUT"]["MIN_SIZE_TEST"],
            "max_size_test": cfg["INPUT"]["MAX_SIZE_TEST"],
        }
        return ret
    
    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        # print("data dict : ", dataset_dict)
        dataset_dict = copy.deepcopy(dataset_dict)
        # image
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        org_h, org_w = image.shape[0], image.shape[1]
        dataset_dict["orig_size"] = torch.as_tensor([int(org_h), int(org_w)])
        
        if self.eval_load_with_pad and not self.is_train:
            new_h, new_w = seg2hoi_T.ResizeLargestEdge.get_output_shape(org_h, org_w, self.img_size, self.img_size)
            dataset_dict["new_size"] = torch.as_tensor([int(new_h), int(new_w)])
        
        if self.is_train and len(dataset_dict["annotations"]) > self.num_queries:
            dataset_dict["annotations"] = dataset_dict["annotations"][:self.num_queries]
                    
        # image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        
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

        if len(image.shape) == 2:
            image = image.reshape(h,w,1)
            image = np.repeat(image, repeats=3, axis=-1)


        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        dataset_dict['width'] = int(w)
        dataset_dict['height'] = int(h)
        if not self.is_train:
            valid_instances = self._get_valid_instances(dataset_dict)
            dataset_dict["instances"] = valid_instances
            dataset_dict.pop("annotations", None)
            return dataset_dict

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
            boxes = np.array([obj["bbox"] for obj in annos])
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
        hoi_labels = []
        for hoi in hoi_annos:
            if hoi["subject_id"] not in instances.gt_kept_box_indices or hoi["object_id"] not in instances.gt_kept_box_indices:
                continue
            verb_obj_pair = (self._valid_verb_ids.index(hoi['category_id']),
                                instances.gt_classes[instances.gt_kept_box_indices.index(hoi['object_id'])])
            if verb_obj_pair not in self.text_label_ids:
                continue
            
            sub_obj_pair = (hoi["subject_id"], hoi["object_id"])
            if sub_obj_pair in sub_obj_pairs:
                verb_labels[sub_obj_pairs.index(sub_obj_pair)][self._valid_verb_ids.index(hoi["category_id"])] = 1
                # hoi_labels[sub_obj_pairs.index(sub_obj_pair)][self.text_label_ids.index(verb_obj_pair)] = 1
            else:
                sub_obj_pairs.append(sub_obj_pair)
                obj_labels.append(instances.gt_classes[instances.gt_kept_box_indices.index(hoi["object_id"])])
                verb_label = [0 for _ in range(len(self._valid_verb_ids))]
                # hoi_label = [0] * len(self.text_label_ids)
                # hoi_label[self.text_label_ids.index(verb_obj_pair)] = 1                
                verb_label[self._valid_verb_ids.index(hoi["category_id"])] = 1
                sub_box = instances.gt_boxes.tensor[instances.gt_kept_box_indices.index(hoi["subject_id"])]
                obj_box = instances.gt_boxes.tensor[instances.gt_kept_box_indices.index(hoi["object_id"])]
                verb_labels.append(verb_label)
                # hoi_labels.append(hoi_label)
                sub_boxes.append(sub_box)
                obj_boxes.append(obj_box)

        hoi_instacnes = {}
        hoi_instacnes["file_name"] = file_names
        if len(sub_obj_pairs) == 0:
            hoi_instacnes["obj_labels"] = torch.zeros((0,), dtype=torch.int64)
            hoi_instacnes["verb_labels"] = torch.zeros((0, len(self._valid_verb_ids)), dtype=torch.float32)
            hoi_instacnes["sub_boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            hoi_instacnes["obj_boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            # hoi_instacnes['hoi_labels'] = torch.zeros((0, len(self.text_label_ids)), dtype=torch.float32)

        else:
            hoi_instacnes["obj_labels"] = torch.stack(obj_labels)
            hoi_instacnes["verb_labels"] = torch.as_tensor(verb_labels, dtype=torch.float32)
            hoi_instacnes["sub_boxes"] = torch.stack(sub_boxes)
            hoi_instacnes["obj_boxes"] = torch.stack(obj_boxes)
            # hoi_instacnes['hoi_labels'] = torch.as_tensor(hoi_labels, dtype=torch.float32)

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
