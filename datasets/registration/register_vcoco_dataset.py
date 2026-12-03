# Copyright (c) Facebook, Inc. and its affiliates.
import os
import json

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

_PREDEFINED_SPLITS_VCOCO_CAPTION = {
    "vcoco_train": (
        "v-coco/images/train2014",
        "v-coco/annotations/trainval_vcoco.json",
        None,
        None,
        None,
        None
    ),
    "vcoco_val": (
        "v-coco/images/val2014", 
        "v-coco/annotations/test_vcoco.json", 
        "v-coco/annotations/corre_vcoco.npy",
        "v-coco/data/vcoco/vcoco_test.json",
        "v-coco/data/instances_vcoco_all_2014.json",
        "v-coco/data/splits/vcoco_test.ids",
    ),
    "vcoco_val_test": (
        "v-coco/images/val2014", 
        "v-coco/annotations/test_vcoco.json", 
        "v-coco/annotations/corre_vcoco.npy",
        "v-coco/data/vcoco/vcoco_test.json",
        "v-coco/data/instances_vcoco_all_2014.json",
        "v-coco/data/splits/vcoco_test.ids",
    )
}

def load_vcoco_json(image_root, anno_file):
    json_file = os.path.join(anno_file)
    with open(json_file, 'r') as f:
        vcoco_anns = json.load(f)

    dataset_dicts = []
    for idx, v in enumerate(vcoco_anns):
        record = {}
        record["id"] = idx
        for key, val in v.items():
            if key == "file_name":
                record[key] = os.path.join(image_root, v["file_name"])
            else:
                record[key] = val
                if key == "annotations":
                    for anno in v[key]:
                        anno["bbox_mode"] = BoxMode.XYXY_ABS
        dataset_dicts.append(record)
    return dataset_dicts


def get_metadata():
    meta = {}
    return meta


def register_vcoco(
        name, 
        metadata, 
        image_root, 
        annot_json, 
        correct_mat_dir=None,
        vsrl_annot_file=None,
        coco_file=None,
        split_file=None
    ):
    DatasetCatalog.register(
        name,
        lambda: load_vcoco_json(image_root, annot_json),
    )
    
    # print("vsrl_annot_file name : ",image_root,  annot_json,  vsrl_annot_file)
    # print("vsrl_annot_file name : ", vsrl_annot_file)
    MetadataCatalog.get(name).set(
        image_root=image_root,
        json_file=annot_json,
        evaluator_type="vcoco",
        correct_mat_dir=correct_mat_dir,
        vsrl_annot_file=vsrl_annot_file,
        coco_annot_file=coco_file,
        split_file=split_file,
        ignore_label=255,
        label_divisor=1000,
        **metadata,
    )


def register_all_vcoco(root):
    for (
        prefix,
        (image_root, annot_root, correct_mat_dir, vsrl_annot_file, coco_file, split_file),
    ) in _PREDEFINED_SPLITS_VCOCO_CAPTION.items():
        if correct_mat_dir:
            correct_mat_dir = os.path.join(root, correct_mat_dir)
        if vsrl_annot_file:
            vsrl_annot_file = os.path.join(root, vsrl_annot_file)
        if coco_file:
            coco_file = os.path.join(root, coco_file)
        if split_file:
            split_file = os.path.join(root, split_file)

        register_vcoco(
            prefix,
            get_metadata(),
            os.path.join(root, image_root),
            os.path.join(root, annot_root),
            correct_mat_dir,
            vsrl_annot_file,
            coco_file,
            split_file,
        )

_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_vcoco(_root)