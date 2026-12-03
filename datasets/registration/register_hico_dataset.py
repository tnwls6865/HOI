# Copyright (c) Facebook, Inc. and its affiliates.
import os
import json
from collections import defaultdict
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

_PREDEFINED_SPLITS_HICO_CAPTION = {
    "hico_train": (
        "hico_20160224_det/images/train2015",
        "hico_20160224_det/annotations/trainval_hico.json",
        None,
        None,
    ),
    "hico_val": (
        "hico_20160224_det/images/test2015", 
        "hico_20160224_det/annotations/test_hico.json", 
        "hico_20160224_det/annotations/corre_hico.npy",
        "hico_20160224_det/annotations/trainval_hico.json",
    )
}

_valid_obj_ids = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13,
                  14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                  24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
                  37, 38, 39, 40, 41, 42, 43, 44, 46, 47,
                  48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
                  58, 59, 60, 61, 62, 63, 64, 65, 67, 70,
                  72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                  82, 84, 85, 86, 87, 88, 89, 90)
_valid_verb_ids = list(range(1, 118))

def get_record(img_anno, image_root, idx):
    record = {}
    record["id"] = idx
    for key, val in img_anno.items():
        if key == "file_name":
            record[key] = os.path.join(image_root, img_anno["file_name"])
        else:
            record[key] = val
    
    return record

def load_hico_json(image_root, anno_file):
    json_file = os.path.join(anno_file)
    with open(json_file, 'r') as f:
        hico_anns = json.load(f)

    dataset_dicts = []
    print("hico original anns : ", image_root, anno_file )
    hoi_num = 0 
    for idx, img_anno in enumerate(hico_anns):
        if "train" in image_root:
            for hoi in img_anno['hoi_annotation']:
                if hoi['subject_id'] >= len(img_anno['annotations']) or hoi['object_id'] >= len(img_anno['annotations']):
                    break
                hoi_num += 1 
            else:
                record = get_record(img_anno, image_root, idx)
                dataset_dicts.append(record)
        else:
            record = get_record(img_anno, image_root, idx)
            dataset_dicts.append(record)
    print("hoi num : ", hoi_num, "dataset num : ", len(dataset_dicts))
    return dataset_dicts

def set_rare_hois(anno_file):
    with open(anno_file, 'r') as f:
        annotations = json.load(f)

    counts = defaultdict(lambda: 0)
    for img_anno in annotations:
        hois = img_anno['hoi_annotation']
        bboxes = img_anno['annotations']
        for hoi in hois:
            triplet = (_valid_obj_ids.index(bboxes[hoi['subject_id']]['category_id']),
                        _valid_obj_ids.index(bboxes[hoi['object_id']]['category_id']),
                        _valid_verb_ids.index(hoi['category_id']))
            counts[triplet] += 1
    rare_triplets = []
    non_rare_triplets = []
    for triplet, count in counts.items():
        if count < 10:
            rare_triplets.append(triplet)
        else:
            non_rare_triplets.append(triplet)
    
    # print("rare:{}, non-rare:{}".format(len(rare_triplets), len(non_rare_triplets)))

    return rare_triplets, non_rare_triplets

def get_metadata():
    meta = {}
    return meta

def register_hico(
        name, 
        metadata, 
        image_root, 
        annot_json, 
        correct_mat_dir=None,
        rare_triplets=None,
        non_rare_triplets=None,
        eval_cfgs={}
    ):
    DatasetCatalog.register(
        name,
        lambda: load_hico_json(image_root, annot_json),
    )

    MetadataCatalog.get(name).set(
        image_root=image_root,
        json_file=annot_json,
        evaluator_type="hico",
        correct_mat_dir=correct_mat_dir,
        rare_triplets=rare_triplets,
        non_rare_triplets=non_rare_triplets,
        eval_cfgs=eval_cfgs,
        ignore_label=255,
        label_divisor=1000,
        **metadata,
    )

def register_all_hico(root):
    for (
        prefix,
        (image_root, annot_root, correct_mat_dir, trainval_hico_dir),
    ) in _PREDEFINED_SPLITS_HICO_CAPTION.items():
        if correct_mat_dir:
            correct_mat_dir = os.path.join(root, correct_mat_dir)
        if trainval_hico_dir:
            trainval_hico_dir = os.path.join(root, trainval_hico_dir)
            
        rare_triplets, non_rare_triplets = None, None
        eval_cfgs = {}
        if trainval_hico_dir:
            rare_triplets, non_rare_triplets = set_rare_hois(trainval_hico_dir)
            eval_cfgs["use_nms_filter"] = True
            eval_cfgs["thres_nms"] = 0.7
            eval_cfgs["nms_alpha"] = 1.0
            eval_cfgs["nms_beta"] = 0.5
            # eval_cfgs["save_path"] = 'results.json'
            eval_cfgs["save_path"] = None

        register_hico(
            prefix,
            get_metadata(),
            os.path.join(root, image_root),
            os.path.join(root, annot_root),
            correct_mat_dir,
            rare_triplets,
            non_rare_triplets,
            eval_cfgs
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_hico(_root)