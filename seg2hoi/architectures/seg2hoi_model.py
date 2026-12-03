# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2023 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from OpenSeeD https://github.com/IDEA-Research/OpenSeeD by Feng Li and Hao Zhang.
# ------------------------------------------------------------------------
from typing import Tuple

import torch
import numpy as np
import cv2
from torch import nn
from torch.nn import functional as F

from .registry import register_model
from ..utils import configurable, box_ops, get_class_names
from ..backbone import build_backbone, Backbone
from ..body import build_seg2hoi_head
from ..modules import sem_seg_postprocess, HungarianMatcher, SetCriterion
from ..utils.box_ops import box_cxcywh_to_xyxy
from ..modules.postprocessing import PostProcessHOI, OfficialPostProcessHOI
from detectron2.structures import Boxes, ImageList, Instances, BitMasks
from detectron2.utils.memory import retry_if_cuda_oom
from detectron2.data import MetadataCatalog

class Seg2HOI(nn.Module):
    @configurable
    def __init__(
        self, 
        *,
        backbone: Backbone,
        seg_hoi_head: nn.Module,
        criterion: nn.Module,
        num_queries: int,
        object_mask_threshold: float,
        overlap_threshold: float,
        metadata,
        size_divisibility: int,
        sem_seg_postprocess_before_inference: bool,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],

        # inference
        semantic_on: bool,
        panoptic_on: bool,
        instance_on: bool,
        test_topk_per_image:int,
        pano_temp: float,
        focus_on_box: bool = False,
        transform_eval: bool = False,
        semantic_ce_loss: bool = False,
        train_dataset_name: str,
        coco_on: bool,
        hico_od_on: bool,
        hoi_on: bool,
        hoi_postprocessors,
        do_self_sup:bool = False,
        do_self_sup_in_aux:bool = False,
        hungarian_matching_version:int = 1,
        do_union_mask:bool = False, 
        do_intersection_mask:bool = False, 
        input_img_size : int = 1024, 
    ):
        super().__init__()
        self.backbone = backbone
        self.pano_temp = pano_temp
        self.seg_hoi_head = seg_hoi_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.overlap_threshold = overlap_threshold
        self.object_mask_threshold = object_mask_threshold
        self.metadata = metadata
        self.subject_category_id = 0

        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility

        self.size_divisibility = size_divisibility
        self.sem_seg_postprocess_before_inference = sem_seg_postprocess_before_inference
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # additional args
        self.semantic_on = semantic_on
        self.instance_on = instance_on
        self.panoptic_on = panoptic_on
        self.test_topk_per_image = test_topk_per_image
        self.pano_temp = pano_temp
        self.focus_on_box = focus_on_box
        self.transform_eval = transform_eval
        self.semantic_ce_loss = semantic_ce_loss

        self.train_dataset_name = train_dataset_name
        self.hoi_postprocessors = hoi_postprocessors

        # V8 이후 추가 
        self.do_self_sup                = do_self_sup
        self.do_self_sup_in_aux         = do_self_sup_in_aux
        self.hungarian_matching_version = hungarian_matching_version
        self.do_union_mask = do_union_mask
        self.do_intersection_mask = do_intersection_mask
        self.input_img_size =  input_img_size
        
        # update task switch
        self.task_switch = {'seg': coco_on, 'hoi': hoi_on, 'od': hico_od_on}
        print("self.task_switch ", self.task_switch)

        if not self.semantic_on:
            assert self.sem_seg_postprocess_before_inference

        print('criterion.weight_dict ', self.criterion.weight_dict)

    @classmethod
    def from_config(cls, cfg):
        enc_cfg = cfg['MODEL']['ENCODER']
        dec_cfg = cfg['MODEL']['DECODER']

        # Loss parameters:
        deep_supervision                = dec_cfg['DEEP_SUPERVISION']
        no_object_weight                = dec_cfg['NO_OBJECT_WEIGHT']
        do_self_sup                     = dec_cfg.get('DO_SELF_SUPERVISED_MANNER', False)
        do_self_sup_in_aux              = dec_cfg.get('DO_SELF_SUPERVISED_MANNER_IN_AUX', False)
        do_qk_attn_loss                 = dec_cfg.get('DO_QK_ATTN_LOSS', False)
        do_sub_cls_loss                 = dec_cfg.get('DO_SUB_CLS_LOSS', False)
        do_feature_cat                  = dec_cfg.get("FEATURE_CAT", False)
        do_hoi                          = dec_cfg.get("DO_HOI", True)
        hungarian_matching_version      = dec_cfg.get('HUNGARIAN_MATCHING_VERSION', 1)
        query_criterion                 = dec_cfg.get('QUERY_CRITERION', 'obj')
        do_union_mask_loss              = dec_cfg.get('DO_UNION_MASK_LOSS', False)
        do_intersection_mask_loss       = dec_cfg.get('DO_INTERSECTION_MASK_LOSS', False)
        do_intersection_mask_v2         = dec_cfg.get('DO_INTERSECTION_MASK_V2', True)
        cost_class_weight = dec_cfg['COST_CLASS_WEIGHT']
        cost_dice_weight  = dec_cfg['COST_DICE_WEIGHT']
        cost_mask_weight  = dec_cfg['COST_MASK_WEIGHT']
        cost_box_weight   = dec_cfg['COST_BOX_WEIGHT']
        cost_giou_weight  = dec_cfg['COST_GIOU_WEIGHT']
        cost_verb_weight  = dec_cfg['COST_VERB_WEIGHT']
        cost_sub_box_weight   = dec_cfg.get('COST_SUB_BOX_WEIGHT',1.0) 
        cost_intersection_ratio = dec_cfg.get('COST_INTERSECTION_RATIO', 0.1)
        do_vcoco = cfg.get('VCOCO',False)
        do_hico = cfg.get('HICO', False)
        if do_vcoco:
            eval_load_with_pad = do_vcoco['INPUT'].get('EVAL_LOAD_WITH_PAD', False)
            max_img_size = do_vcoco['INPUT'].get('IMAGE_SIZE',  do_vcoco['INPUT']['MAX_SIZE_TEST'])
            input_img_size = do_vcoco['INPUT'].get('IMAGE_SIZE',  do_vcoco['INPUT']['MAX_SIZE_TEST'])
        else:
            eval_load_with_pad = do_hico['INPUT'].get('EVAL_LOAD_WITH_PAD', False)
            max_img_size = do_hico['INPUT'].get('IMAGE_SIZE')
            input_img_size = do_hico['INPUT'].get('IMAGE_SIZE') 
        do_bidirectional_matching = dec_cfg.get('DO_BIDIRECTIONAL_MATCHING', False)
        do_bidirectinal_mask_loss = dec_cfg.get('DO_BIDIRECTIONAL_MASK_LOSS', False)
        verb_focal_alpha = dec_cfg.get('VERB_FOCAL_ALPHA', 0.25)
        hoi_interaction_align  = dec_cfg.get('HOI_ALIGN', False)
        human_idx = dec_cfg.get('HUMAN_IDX', 0)
        # building matcher
        matcher = HungarianMatcher(
            cost_class=cost_class_weight,
            cost_mask=cost_mask_weight,
            cost_dice=cost_dice_weight,
            cost_box=cost_box_weight,
            cost_sub_box=cost_sub_box_weight,
            cost_giou=cost_giou_weight,
            cost_verb_class=cost_verb_weight,
            cost_intersection_ratio = cost_intersection_ratio,
            num_points=dec_cfg['TRAIN_NUM_POINTS'],
            do_qk_attn_loss= do_qk_attn_loss, 
            hungarian_matching_version = hungarian_matching_version,
            query_criterion= query_criterion,
            do_intersection_mask_loss= do_intersection_mask_loss,
            do_intersection_mask_v2= do_intersection_mask_v2,
            do_vcoco = do_vcoco,
            do_hico = do_hico,
            do_bidirectional_matching= do_bidirectional_matching,
            do_sub_cls_loss= do_sub_cls_loss,
            do_feature_cat= do_feature_cat, 
            hoi_interaction_align = hoi_interaction_align, 
            human_idx = human_idx,
        )

        class_weight = dec_cfg['CLASS_WEIGHT']
        dice_weight = dec_cfg['DICE_WEIGHT']
        mask_weight = dec_cfg['MASK_WEIGHT']
        box_weight = dec_cfg['BOX_WEIGHT']
        giou_weight = dec_cfg['GIOU_WEIGHT']
        verb_weight = dec_cfg["VERB_WEIGHT"]
        qk_weight = dec_cfg.get('QK_WEIGHT', 1.0) # qk weight 
        intersection_mask_weight = dec_cfg.get('INTERSECTION_MASK_WEIGHT', 0.1) # intersection  weight 
        intersection_dice_weight = dec_cfg.get('INTERSECTION_DICE_WEIGHT', 0.1) # qk weight 
        sub_cls_weight = dec_cfg.get('SUB_CLS_WEIGHT', 1.0) # qk weight 
        bidirectinal_weight = dec_cfg.get('BIDIRECTIONAL_WEIGHT', 0.5) # qk weight 
        
        weight_dict = {"loss_obj_ce": class_weight}
        weight_dict.update({"loss_mask": mask_weight, "loss_dice": dice_weight})
        weight_dict.update({"loss_obj_bbox":box_weight,"loss_obj_giou":giou_weight})
        weight_dict.update({"loss_sub_bbox":box_weight,"loss_sub_giou":giou_weight, "loss_verb_ce":verb_weight})
        weight_dict.update({"loss_bbox":box_weight,"loss_giou":giou_weight})
        weight_dict.update({"loss_qk_weight":qk_weight})
        weight_dict.update({"loss_intersection_mask":intersection_mask_weight})
        weight_dict.update({"loss_intersection_dice":intersection_dice_weight})
        weight_dict.update({"loss_sub_cls":sub_cls_weight})
        weight_dict.update({"loss_sub_ce":sub_cls_weight})

        # # two stage is the query selection scheme
        # if dec_cfg['TWO_STAGE']:
        #     interm_weight_dict = {}
        #     interm_weight_dict.update({k + f'_interm': v for k, v in weight_dict.items()})
        #     weight_dict.update(interm_weight_dict)
        # # denoising training
        # dn = dec_cfg['DN']
        # # TODO hack for dn lable loss
        # if dn == "standard":
        #     weight_dict.update({k + f"_dn": v for k, v in weight_dict.items() if k!="loss_mask" and k!="loss_dice" })
        #     dn_losses=["dn_labels", "boxes"]
        # elif dn == "seg":
        #     weight_dict.update({k + f"_dn": v for k, v in weight_dict.items()})
        #     dn_losses=["dn_labels", "masks", "boxes"]
        # else:
        #     dn_losses=[]

        if deep_supervision:
            dec_layers = dec_cfg['DEC_LAYERS']
            aux_weight_dict = {}
            aux_bidirec_weight_dict = {}
            for i in range(dec_layers):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items() if ('qk' not in k)})

                if do_bidirectional_matching:
                    if do_bidirectinal_mask_loss:
                        aux_bidirec_weight_dict.update({k + f"_bidirec": v*bidirectinal_weight for k, v in weight_dict.items()})
                    else:
                        aux_bidirec_weight_dict.update({k + f"_bidirec": v*bidirectinal_weight for k, v in weight_dict.items() if ('mask' not in k) and ('dice' not in k)})
                    
            if do_bidirectional_matching:
                bidrect_weight_dict = {}
                if do_bidirectinal_mask_loss:
                    bidrect_weight_dict.update({k + f"_bidirec": v*bidirectinal_weight for k, v in weight_dict.items()})
                else:
                    bidrect_weight_dict.update({k + f"_bidirec": v*bidirectinal_weight for k, v in weight_dict.items() if ('mask' not in k) and ('dice' not in k)})

            weight_dict.update(aux_weight_dict)
            if do_bidirectional_matching:
                weight_dict.update(bidrect_weight_dict)
                weight_dict.update(aux_bidirec_weight_dict)
                
        dn_losses = [] # TODO dn 구현 시, 이 부분 주석 후 위 주석 풀기! 
        losses = ["obj_labels", "obj_boxes"] # , "obj_cardinality"]
        if do_hoi:
            losses.append("verb_labels")
        if do_self_sup:
            if do_union_mask_loss:
                losses.append("obj_masks")
            if do_qk_attn_loss:
                losses.append("qk_weights")
            if do_intersection_mask_loss:
                losses.append("intersection_masks")
                
            # if do_sub_cls_loss:
            #     losses.append("sub_cls")
                
        print("HICO debug losses : ", losses)
        # building criterion
        criterion = SetCriterion(
            seg_num_classes=enc_cfg['NUM_CLASSES'], 
            hoi_num_classes=dec_cfg.get('NUM_HOI_OBJECT_CLASSES', 80), # v6부터 수정됨 
            matcher=matcher,
            weight_dict=weight_dict,
            eos_coef=no_object_weight,
            losses=losses,
            num_points=dec_cfg['TRAIN_NUM_POINTS'],
            oversample_ratio=dec_cfg['OVERSAMPLE_RATIO'],
            importance_sample_ratio=dec_cfg['IMPORTANCE_SAMPLE_RATIO'],
            dn=dec_cfg['DN'],
            dn_losses=dn_losses,
            panoptic_on=dec_cfg.get('PANO_BOX_LOSS', False),
            semantic_ce_loss=dec_cfg['TEST']['SEMANTIC_ON'] and dec_cfg['SEMANTIC_CE_LOSS'] and not dec_cfg['TEST']['PANOPTIC_ON'],
            do_obj_label_focal=dec_cfg.get('DO_OBJ_LABEL_FOCAL', False),
            do_self_sup_in_aux=cfg['MODEL']['DECODER'].get('DO_SELF_SUPERVISED_MANNER_IN_AUX',False),
            do_sub_cls_loss = do_sub_cls_loss,
            do_bidirectional_matching= do_bidirectional_matching,
            verb_focal_alpha= verb_focal_alpha,
            hoi_interaction_align = hoi_interaction_align, 
            human_idx = human_idx,
        )

        # build model
        backbone = build_backbone(cfg)
        seg_hoi_head = build_seg2hoi_head(cfg, backbone.output_shape())

        use_postprocess = cfg.get("POSTPROCESS", None)
        hoi_postprocessors = PostProcessHOI(
                                        max_img_size=max_img_size,
                                        eval_load_with_pad=eval_load_with_pad
                                        )

        if use_postprocess is not None:
            if cfg["POSTPROCESS"]["OFFICIAL"]["USE"]:
                hoi_postprocessors = OfficialPostProcessHOI(
                                        correct_mat_dir=MetadataCatalog.get(cfg["DATASETS"]["TEST"][-1]).correct_mat_dir,
                                        max_img_size=max_img_size,
                                        eval_load_with_pad=eval_load_with_pad
                                        )
            
        return {
            "backbone": backbone,
            "seg_hoi_head": seg_hoi_head,
            "criterion": criterion,
            "num_queries": dec_cfg['NUM_OBJECT_QUERIES'],
            "object_mask_threshold": dec_cfg['TEST']['OBJECT_MASK_THRESHOLD'],
            "overlap_threshold": dec_cfg['TEST']['OVERLAP_THRESHOLD'],
            "metadata": MetadataCatalog.get(cfg['DATASETS']['TRAIN'][0]),
            "size_divisibility": dec_cfg['SIZE_DIVISIBILITY'],
            "sem_seg_postprocess_before_inference": (
                dec_cfg['TEST']['SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE']
                or dec_cfg['TEST']['PANOPTIC_ON']
                or dec_cfg['TEST']['INSTANCE_ON']
            ),
            "pixel_mean": cfg['INPUT']['PIXEL_MEAN'],
            "pixel_std": cfg['INPUT']['PIXEL_STD'],
            # inference
            "semantic_on": dec_cfg['TEST']['SEMANTIC_ON'],
            "instance_on": dec_cfg['TEST']['INSTANCE_ON'],
            "panoptic_on": dec_cfg['TEST']['PANOPTIC_ON'],
            "test_topk_per_image": dec_cfg['TEST'].get('DETECTIONS_PER_IMAGE', 100),
            "focus_on_box": cfg['MODEL']['DECODER']['TEST']['TEST_FOUCUS_ON_BOX'],
            "transform_eval": cfg['MODEL']['DECODER']['TEST']['PANO_TRANSFORM_EVAL'],
            "pano_temp": cfg['MODEL']['DECODER']['TEST']['PANO_TEMPERATURE'],
            "semantic_ce_loss": cfg['MODEL']['DECODER']['TEST']['SEMANTIC_ON'] and cfg['MODEL']['DECODER']['SEMANTIC_CE_LOSS'] and not cfg['MODEL']['DECODER']['TEST']['PANOPTIC_ON'],
            "train_dataset_name": cfg['DATASETS']['TRAIN'], # HACK for only two training set
            # TODO, coco enable
            "coco_on": cfg['LOADER'].get('COCO', False),
            "hico_od_on": cfg['LOADER'].get('HICOOD', False),
            "hoi_on": cfg['LOADER'].get('VCOCO', False) or cfg['LOADER'].get('HICO', False),
            "hoi_postprocessors": hoi_postprocessors,
            "do_self_sup": cfg['MODEL']['DECODER'].get('DO_SELF_SUPERVISED_MANNER',False),
            "do_self_sup_in_aux": cfg['MODEL']['DECODER'].get('DO_SELF_SUPERVISED_MANNER_IN_AUX',False),
            "hungarian_matching_version": cfg['MODEL']['DECODER'].get('HUNGARIAN_MATCHING_VERSION',1),
            "do_union_mask" : cfg['MODEL']['DECODER'].get('DO_UNION_MASK_LOSS',False),
            "do_intersection_mask" : cfg['MODEL']['DECODER'].get('DO_INTERSECTION_MASK_LOSS',False),
            "input_img_size" : input_img_size
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs, inference_task='seg', only_inference=False, thr=0.5, for_flops=False):
        # import ipdb; ipdb.set_trace()
        # print("### seg2hoi_model.py jh added : batched_inputs ", batched_inputs)
        
        # torch.autograd.set_detect_anomaly(True)
        
        if self.training:
            losses = {}
            if self.task_switch['seg']:
                # print("I am here Seg")
                # print("batched input : ", batched_inputs)
                self.criterion.seg_num_classes = 133 if 'pano' in self.train_dataset_name[0] else 80
                losses_seg = self.forward_seg2hoi(batched_inputs['coco'], task='seg')
                new_losses_seg = {}
                for key, value in losses_seg.items():
                    new_losses_seg['seg.'+str(key)] = losses_seg[key]
                losses.update(new_losses_seg)
            if self.task_switch['hoi']:
                # print("I am here HOI")
                if 'vcoco' in batched_inputs.keys():
                    name = 'vcoco'
                elif 'hico' in batched_inputs.keys():
                    name = 'hico'
                else:
                    raise ValueError("Not supported")
                
                if self.do_self_sup:
                    losses_hoi = self.forward_seg2hoi(batched_inputs[name], task='hoi_self_sup')
                else:    
                    losses_hoi = self.forward_seg2hoi(batched_inputs[name], task='hoi')
                    
                new_losses_hoi = {}
                for key, value in losses_hoi.items():
                    new_losses_hoi['hoi.'+str(key)] = losses_hoi[key]
                losses.update(new_losses_hoi)
            if self.task_switch['od']:
                # print("Do Object detection")
                if 'hicood' in batched_inputs.keys():
                    name = 'hicood'
                losses_od = self.forward_seg2hoi(batched_inputs[name], task='od')
                new_losses_od = {}
                for key, value in losses_od.items():
                    new_losses_od['od.'+str(key)] = losses_od[key] * 0.5
                losses.update(new_losses_od)
            return losses
        else:
            if "seg" in inference_task:
                # print("Hello~~~~~")
                # print("batched input : ", batched_inputs)
                processed_results = self.evaluate_seg(batched_inputs, task=inference_task)
            if 'hoi' in inference_task:
                processed_results = self.evaluate_hoi(batched_inputs, only_inference=only_inference, thr=thr, task = inference_task, for_flops=for_flops)
            return processed_results

    def forward_seg2hoi(self, batched_inputs, task='seg'):
        images = [x["image"].to(self.device) for x in batched_inputs]
        
        # attn_masks = torch.stack([(img[0] == 128) & (img[1] == 128) & (img[2] == 128) \
        #                 for img in images], dim=0).float()
        attn_masks = None 

        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)

        # real_img_area = [x["new_size"] for x in batched_inputs]
        
        features = self.backbone(images.tensor)

        # losses
        if "instances" in batched_inputs[0]:
            targets = self.prepare_targets(batched_inputs, images, task=task)
        else:
            targets = None
        
        # print("targets : ", targets) 
        outputs, mask_dict = self.seg_hoi_head(features, targets=targets, attn_mask = attn_masks, task=task)
        losses = self.criterion(outputs, targets, mask_dict, task=task)

        for k in list(losses.keys()):
            if k in self.criterion.weight_dict:
                if losses[k] is None: 
                    losses.pop(k)
                    continue
                losses[k] *= self.criterion.weight_dict[k]
            else:
                # remove this loss if not specified in `weight_dict`
                losses.pop(k)
        del outputs
        return losses

    def prepare_targets(self, batched_inputs, images, task='seg'):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []

        if 'hoi' in task:
            for idx, batch_per_image in enumerate(batched_inputs):
                targets = batch_per_image["hoi_instances"]
                new_target = {}
                for key, value in targets.items():
                    if key == "file_name":
                        new_target[key] = value
                        continue
                    if "boxes" in key:
                        gt_boxes = value.to(self.device)
                        # 수정 (1/15)
                        # ratio = torch.tensor([w_pad,h_pad,w_pad,h_pad]).to(gt_boxes.device)[None,:]
                        # gt_boxes = gt_boxes / ratio
                        # xc,yc,w,h = (gt_boxes[:,0] + gt_boxes[:,2])/2, (gt_boxes[:,1] + gt_boxes[:,3])/2, gt_boxes[:,2] - gt_boxes[:,0], gt_boxes[:,3] - gt_boxes[:,1]
                        # gt_boxes = torch.stack([xc,yc,w,h]).permute(1,0)
                        new_target[key] = gt_boxes
                    if "labels" in key:
                        gt_labels = value.to(self.device)
                        new_target[key] = gt_labels
                
                new_target["real_img_area"] = batch_per_image['new_size']
                new_targets.append(new_target)
                
        elif task == 'seg':
            ## Prepare_targets_detr 함수와 동일 
            for batch_per_image in batched_inputs:
                # pad gt
                targets_per_image = batch_per_image["instances"].to(self.device)
                h, w = targets_per_image.image_size
                image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)
                
                if task != 'det':
                    gt_masks = targets_per_image.gt_masks
                    padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
                    padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
                else:
                    padded_masks = None
                new_targets.append(
                    {
                        "obj_labels": targets_per_image.gt_classes,
                        "obj_masks": padded_masks,
                        "obj_boxes": box_ops.box_xyxy_to_cxcywh(targets_per_image.gt_boxes.tensor)/image_size_xyxy
                    }
                )
        elif task == 'od':
            ## Prepare_targets_detr 함수와 동일 
            for batch_per_image in batched_inputs:
                # pad gt
                targets_per_image = batch_per_image["instances"].to(self.device)

                padded_masks = None
                new_targets.append(
                    {
                        "obj_labels": targets_per_image.gt_classes,
                        "obj_masks": padded_masks,
                        "obj_boxes": targets_per_image.gt_boxes.tensor
                    }
                )
        return new_targets
    
    def evaluate_seg(self, batched_inputs, task):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)

        features = self.backbone(images.tensor)
        outputs, _ = self.seg_hoi_head(features)

        mask_cls_results = outputs["pred_obj_logits"]
        mask_box_results = outputs["pred_obj_boxes"]

        if 'seg' in task:
            if task == 'seg':
                self.semantic_on = self.panoptic_on = self.sem_seg_postprocess_before_inference = self.instance_on = True
            if task == 'inst_seg':
                self.semantic_on = self.panoptic_on = False
                self.instance_on = True
                self.sem_seg_postprocess_before_inference = True
            if task == 'sem_pan_seg':
                self.semantic_on = self.panoptic_on = True
                self.instance_on = False
                self.sem_seg_postprocess_before_inference = True
            if task == 'inst_pan_seg':
                self.instance_on = self.panoptic_on = True
                self.semantic_on = False
                self.sem_seg_postprocess_before_inference = True
            if task == 'sem_seg':
                self.instance_on = self.panoptic_on = False
                self.semantic_on = True
                self.sem_seg_postprocess_before_inference = True
            mask_pred_results = outputs["pred_obj_masks"]
            mask_pred_results = F.interpolate(
                mask_pred_results,
                size=(images.tensor.shape[-2], images.tensor.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )
        else:
            self.semantic_on = self.panoptic_on = self.sem_seg_postprocess_before_inference = False
            self.instance_on = True
            mask_pred_results = torch.zeros(mask_box_results.shape[0], mask_box_results.shape[1],2, 2).to(mask_box_results)

        del outputs

        processed_results = []
        for mask_cls_result, mask_pred_result, mask_box_result, input_per_image, image_size in zip(
            mask_cls_results, mask_pred_results, mask_box_results, batched_inputs, images.image_sizes
        ):
            height = input_per_image.get("height", image_size[0])
            width = input_per_image.get("width", image_size[1])
            processed_results.append({})
            new_size = (images.tensor.shape[-2], images.tensor.shape[-1])  # padded size (divisible to 32)

            if self.sem_seg_postprocess_before_inference:
                mask_pred_result = retry_if_cuda_oom(sem_seg_postprocess)(
                    mask_pred_result, image_size, height, width
                )
                mask_cls_result = mask_cls_result.to(mask_pred_result)

            # semantic segmentation inference
            if self.semantic_on:
                r = retry_if_cuda_oom(self.semantic_inference)(mask_cls_result, mask_pred_result)
                if not self.sem_seg_postprocess_before_inference:
                    r = retry_if_cuda_oom(sem_seg_postprocess)(r, image_size, height, width)
                processed_results[-1]["sem_seg"] = r

            # panoptic segmentation inference
            if self.panoptic_on:
                panoptic_r = retry_if_cuda_oom(self.panoptic_inference)(mask_cls_result, mask_pred_result)
                processed_results[-1]["panoptic_seg"] = panoptic_r
            
            # instance segmentation inference
            if self.instance_on:
                mask_box_result = mask_box_result.to(mask_pred_result)
                height = new_size[0]/image_size[0]*height
                width = new_size[1]/image_size[1]*width
                mask_box_result = self.box_postprocess(mask_box_result, height, width)
                instance_r = retry_if_cuda_oom(self.instance_inference)(mask_cls_result, mask_pred_result, mask_box_result)
                processed_results[-1]["instances"] = instance_r

        del mask_pred_results
        return processed_results

    def semantic_inference(self, mask_cls, mask_pred):
        # if use cross-entropy loss in training, evaluate with softmax
        if self.semantic_ce_loss:
            mask_cls = F.softmax(mask_cls, dim=-1)[..., :-1]
            mask_pred = mask_pred.sigmoid()
            semseg = torch.einsum("qc,qhw->chw", mask_cls, mask_pred)
            return semseg
        # if use focal loss in training, evaluate with sigmoid. As sigmoid is mainly for detection and not sharp
        # enough for semantic and panoptic segmentation, we additionally use use softmax with a temperature to
        # make the score sharper.
        else:
            T = self.pano_temp
            mask_cls = mask_cls[:, :self.seg_hoi_head.num_classes]
            mask_cls = mask_cls.sigmoid()
            if self.transform_eval:
                mask_cls = mask_cls[:, :self.seg_hoi_head.num_classes]
                mask_cls = F.softmax(mask_cls / T, dim=-1)  # already sigmoid
            mask_pred = mask_pred.sigmoid()
            semseg = torch.einsum("qc,qhw->chw", mask_cls, mask_pred)
            return semseg

    def panoptic_inference(self, mask_cls, mask_pred):
        # As we use focal loss in training, evaluate with sigmoid. As sigmoid is mainly for detection and not sharp
        # enough for semantic and panoptic segmentation, we additionally use use softmax with a temperature to
        # make the score sharper.
        prob = 0.5
        T = self.pano_temp
        mask_cls = mask_cls[:, :self.seg_hoi_head.num_classes]
        scores, labels = mask_cls.sigmoid().max(-1)
        mask_pred = mask_pred.sigmoid()
        keep = labels.ne(self.seg_hoi_head.num_classes) & (scores > self.object_mask_threshold)
        # added process
        if self.transform_eval:
            mask_cls = mask_cls[:, :self.seg_hoi_head.num_classes]
            scores, labels = F.softmax(mask_cls.sigmoid() / T, dim=-1).max(-1)
        cur_scores = scores[keep]
        cur_classes = labels[keep]
        cur_masks = mask_pred[keep]
        cur_prob_masks = cur_scores.view(-1, 1, 1) * cur_masks

        h, w = cur_masks.shape[-2:]
        panoptic_seg = torch.zeros((h, w), dtype=torch.int32, device=cur_masks.device)
        segments_info = []

        current_segment_id = 0

        if cur_masks.shape[0] == 0:
            # We didn't detect any mask :(
            return panoptic_seg, segments_info
        else:
            # take argmax
            cur_mask_ids = cur_prob_masks.argmax(0)
            stuff_memory_list = {}
            for k in range(cur_classes.shape[0]):
                pred_class = cur_classes[k].item()
                isthing = pred_class in self.metadata.thing_dataset_id_to_contiguous_id.values()
                mask_area = (cur_mask_ids == k).sum().item()
                original_area = (cur_masks[k] >= prob).sum().item()
                mask = (cur_mask_ids == k) & (cur_masks[k] >= prob)

                if mask_area > 0 and original_area > 0 and mask.sum().item() > 0:
                    if mask_area / original_area < self.overlap_threshold:
                        continue

                    # merge stuff regions
                    if not isthing:
                        if int(pred_class) in stuff_memory_list.keys():
                            panoptic_seg[mask] = stuff_memory_list[int(pred_class)]
                            continue
                        else:
                            stuff_memory_list[int(pred_class)] = current_segment_id + 1

                    current_segment_id += 1
                    panoptic_seg[mask] = current_segment_id

                    segments_info.append(
                        {
                            "id": current_segment_id,
                            "isthing": bool(isthing),
                            "category_id": int(pred_class),
                        }
                    )
            return panoptic_seg, segments_info

    def instance_inference(self, mask_cls, mask_pred, mask_box_result):
        # mask_pred is already processed to have the same shape as original input
        image_size = mask_pred.shape[-2:]
        
        scores = mask_cls.sigmoid()  # [300, 80]
        scores = scores[:, :self.seg_hoi_head.num_classes]

        labels = torch.arange(self.seg_hoi_head.num_classes, device=self.device).unsqueeze(0).repeat(self.num_queries, 1).flatten(0, 1)
        scores_per_image, topk_indices = scores.flatten(0, 1).topk(self.test_topk_per_image, sorted=False)  # select 100
        labels_per_image = labels[topk_indices]
        topk_indices = topk_indices // self.seg_hoi_head.num_classes
        mask_pred = mask_pred[topk_indices]

        # if this is panoptic segmentation, we only keep the "thing" classes
        if self.panoptic_on:
            keep = torch.zeros_like(scores_per_image).bool()
            for i, lab in enumerate(labels_per_image):
                keep[i] = lab in self.metadata.thing_dataset_id_to_contiguous_id.values()
            scores_per_image = scores_per_image[keep]
            labels_per_image = labels_per_image[keep]
            mask_pred = mask_pred[keep]
        result = Instances(image_size)
        # mask (before sigmoid)
        result.pred_masks = (mask_pred > 0).float()
        # half mask box half pred box
        mask_box_result = mask_box_result[topk_indices]
        if self.panoptic_on:
            mask_box_result = mask_box_result[keep]
        result.pred_boxes = Boxes(mask_box_result)
        # Uncomment the following to get boxes from masks (this is slow)
        # result.pred_boxes = BitMasks(mask_pred > 0).get_bounding_boxes()

        # calculate average mask prob
        mask_scores_per_image = (mask_pred.sigmoid().flatten(1) * result.pred_masks.flatten(1)).sum(1) / (result.pred_masks.flatten(1).sum(1) + 1e-6)
        if self.focus_on_box:
            mask_scores_per_image = 1.0
        result.scores = scores_per_image * mask_scores_per_image
        result.pred_classes = labels_per_image
        return result

    def evaluate_hoi(self, batched_inputs, only_inference=False, thr=0.5, task='hoi', for_flops = False):
        images = [x["image"].to(self.device) for x in batched_inputs]
        
        # attn_masks = torch.stack([(img[0] == 128) & (img[1] == 128) & (img[2] == 128) \
        #                 for img in images], dim=0).float()
        attn_masks = None 
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)
        orig_target_sizes = torch.stack([t["orig_size"] for t in batched_inputs], dim=0)
        new_target_sizes = torch.stack([t["new_size"] if t.get("new_size",None) != None else torch.tensor([0,0], device=t['image'].device) for t in  batched_inputs])
                
        features = self.backbone(images.tensor)
        outputs, _ = self.seg_hoi_head(features, attn_mask = attn_masks, task=task)
        
        if for_flops:        
            return outputs
        ##########################################
        # out_obj_logits = outputs['pred_obj_logits']
        # out_verb_logits = outputs['pred_verb_logits']
        # out_sub_boxes = outputs['pred_sub_boxes']
        # out_obj_boxes = outputs['pred_obj_boxes']

        # self.semantic_on = self.panoptic_on = False
        # self.instance_on = True
        # self.sem_seg_postprocess_before_inference = True
        # out_pred_masks = outputs['pred_obj_masks']
        # out_pred_masks = F.interpolate(
        #     out_pred_masks,
        #     size=(images.tensor.shape[-2], images.tensor.shape[-1]),
        #     mode="bilinear",
        #     align_corners=False,
        # )

        # del outputs

        # processed_results = []
        # for out_obj_logit, out_pred_mask, out_obj_box, out_sub_box, out_verb_logit, input_per_image, image_size in zip(
        #     out_obj_logits, out_pred_masks, out_obj_boxes, out_sub_boxes, out_verb_logits, batched_inputs, images.image_sizes
        # ):
        #     height = input_per_image.get("height", image_size[0])
        #     width = input_per_image.get("width", image_size[1])

        #     processed_results.append({})
        #     new_size = (images.tensor.shape[-2], images.tensor.shape[-1])  # padded size (divisible to 32)
            
        #     if self.sem_seg_postprocess_before_inference:
        #         out_pred_mask = retry_if_cuda_oom(sem_seg_postprocess)(
        #             out_pred_mask, image_size, height, width
        #         )
        #         out_obj_logit = out_obj_logit.to(out_pred_mask)

        #     out_obj_box = out_obj_box.to(out_pred_mask)
        #     height = new_size[0]/image_size[0]*height
        #     width = new_size[1]/image_size[1]*width
        #     out_obj_box = self.box_postprocess(out_obj_box, height, width)

        #     out_sub_box = out_sub_box.to(out_pred_mask)
        #     height = new_size[0]/image_size[0]*height
        #     width = new_size[1]/image_size[1]*width
        #     out_sub_box = self.box_postprocess(out_sub_box, height, width)

        #     instance_r, hoi_r = retry_if_cuda_oom(self.hoi_inference)(
        #         out_obj_logit, 
        #         out_pred_mask, 
        #         out_obj_box, 
        #         out_sub_box,
        #         out_verb_logit
        #         )
            
        #     processed_results[-1]["instances"] = instance_r
        #     processed_results[-1]["hoi"] = hoi_r

        #     processed_results[-1]["filtered_hoi"] = self.get_filtered_hoi(hoi_r, thr)
        ##########################################

        if only_inference:
            # for visualization
            processed_results = self.hoi_only_inference(outputs, orig_target_sizes, thr, task)
        else:
            # for evaluation
            processed_results = self.hoi_postprocessors(outputs, orig_target_sizes, new_target_sizes)


        return processed_results

    @staticmethod
    def get_filtered_hoi(hoi_result, thr=0.1):
        result_filtered = []
        for h in hoi_result['hoi_prediction']:
            score = np.max(h['score'])
            if score > thr:
                obj_id =  h['object_id']
                sub_id =  h['subject_id']

                index = np.argmax(h['score'])
                filtered_dict = {'category_id': h['category_id'][index],
                                    'object_id': obj_id,
                                    'score': score,
                                    'object_bbox' : hoi_result['predictions'][obj_id],
                                    'subject_id' : hoi_result['predictions'][sub_id],
                                    }
                result_filtered.append(filtered_dict)
        return result_filtered
    
    @torch.inference_mode()
    def hoi_only_inference(self, outputs, orig_target_sizes, thr=0.5, task='hoi'):
        out_obj_logits = outputs['pred_obj_logits']
        out_verb_logits = outputs['pred_verb_logits']
        out_sub_boxes = outputs['pred_sub_boxes']
        out_obj_boxes = outputs['pred_obj_boxes']

        if 'self_sup' in task:
            if self.do_union_mask:
                out_hoi_union_masks = outputs['pred_obj_masks'].to('cpu').numpy()
                print("hi union")
            else:
                out_hoi_union_masks = np.zeros([out_obj_logits.size(0), out_obj_logits.size(1), self.input_img_size//4, self.input_img_size//4])
            
            if self.do_intersection_mask:
                out_hoi_intersection_masks = outputs['pred_intersection_masks'].to('cpu').numpy()  # (1, 300, H/4, W/4)
            else:
                out_hoi_intersection_masks = np.zeros([out_obj_logits.size(0), out_obj_logits.size(1), self.input_img_size//4, self.input_img_size//4])
                print("not hi intersection")
            print("Hello hoi masks", out_hoi_union_masks.shape, out_hoi_intersection_masks.shape)
            
        obj_prob = F.softmax(out_obj_logits, -1) # (1, 300, 82)
        obj_scores, obj_labels = obj_prob[..., :-1].max(-1) # (1, 300)
        verb_scores = out_verb_logits.sigmoid() # (1, 300, 29)

        img_h, img_w = orig_target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(verb_scores.device)

        sub_boxes = box_cxcywh_to_xyxy(out_sub_boxes)
        sub_boxes = sub_boxes * scale_fct[:, None, :]
        obj_boxes = box_cxcywh_to_xyxy(out_obj_boxes)
        obj_boxes = obj_boxes * scale_fct[:, None, :]

        results = []
        for os, ol, vs, sb, ob, um, im in zip(obj_scores, obj_labels, verb_scores, sub_boxes, obj_boxes,\
                                            out_hoi_union_masks, out_hoi_intersection_masks):
            sl = torch.full_like(ol, 0)
            l = torch.cat((sl, ol))
            b = torch.cat((sb, ob))
            bboxes = [{'bbox': bbox, 'category_id': label} for bbox, label in zip(b.to('cpu').numpy(), l.to('cpu').numpy())]
            hoi_scores = vs * (os.unsqueeze(1))**(0.5)
            verb_labels = torch.arange(hoi_scores.shape[1]).view(1, -1).expand(hoi_scores.shape[0], -1)
            
            ids = torch.arange(b.shape[0])
            if 'self_sup' in task:
                hois = [{'subject_id': subject_id, 'object_id': object_id, 'category_id': category_id, 'score': score, \
                            'hoi_union_mask' : union_mask, 'hoi_intersection_mask' : intersection_mask} for
                        subject_id, object_id, category_id, score, union_mask, intersection_mask in zip(ids[:ids.shape[0] // 2].to('cpu').numpy(),
                                                                        ids[ids.shape[0] // 2:].to('cpu').numpy(),
                                                                        verb_labels.to('cpu').numpy(), hoi_scores.to('cpu').numpy(),
                                                                        um, im
                                                                        )]
            else:
                hois = [{'subject_id': subject_id, 'object_id': object_id, 'category_id': category_id, 'score': score} for
                        subject_id, object_id, category_id, score in zip(ids[:ids.shape[0] // 2].to('cpu').numpy(),
                                                                        ids[ids.shape[0] // 2:].to('cpu').numpy(),
                                                                        verb_labels.to('cpu').numpy(), hoi_scores.to('cpu').numpy())]
                
            current_result = {'predictions': bboxes, 'hoi_prediction': hois}
            results.append(current_result)

        results_filtered = []
        for i in range(len(results)):
            result_filtered = []
            result = results[i]
            for h in result['hoi_prediction']:
                score = np.max(h['score'])
                if score > thr:
                    obj_id =  h['object_id']
                    sub_id =  h['subject_id']

                    index = np.argmax(h['score'])
                    filtered_dict = {'category_id': h['category_id'][index],
                                     'object_id': obj_id,
                                     'score': score,
                                     'object_bbox' : result['predictions'][obj_id],
                                     'subject_id' : result['predictions'][sub_id],
                                     }
                    
                    if 'self_sup' in task:
                        # print("h['hoi_union_mask'] shape ", h['hoi_union_mask'].shape)
                        
                        # union_mask = np.resize(h['hoi_union_mask'], [img_h, img_w])
                        # union_mask = cv2.resize(h['hoi_union_mask'], (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                        # print("union shape ", union_mask.shape)

                        # intersection_mask = np.resize(h['hoi_intersection_mask'], [img_h, img_w])
                        filtered_dict['hoi_union_mask'] = h['hoi_union_mask']
                        filtered_dict['hoi_intersection_mask'] = h['hoi_intersection_mask']
                        
                    result_filtered.append(filtered_dict)
            results_filtered.append(result_filtered)
        return results_filtered

    def hoi_inference(self, out_obj_logit, out_pred_mask, out_obj_box, out_sub_box, out_verb_logit):
        image_size = out_pred_mask.shape[-2:]

        scores = out_obj_logit.sigmoid()  # [300, 80]
        verb_scores = out_verb_logit.sigmoid()
        inst_scores = scores[:, :self.seg_hoi_head.num_hoi_classes]
        inst_labels = torch.arange(self.seg_hoi_head.num_hoi_classes, device=self.device).unsqueeze(0).repeat(self.num_queries, 1).flatten(0, 1)
        inst_scores_per_image, inst_topk_indices = inst_scores.flatten(0, 1).topk(self.test_topk_per_image, sorted=False)
        
        labels_per_image = inst_labels[inst_topk_indices]
        inst_topk_indices = inst_topk_indices // self.seg_hoi_head.num_hoi_classes
        out_pred_mask = out_pred_mask[inst_topk_indices]
        inst_result = Instances(image_size)

        # mask
        inst_result.pred_masks = (out_pred_mask > 0).float()

        # object bbox
        inst_obj_box = out_obj_box[inst_topk_indices]
        inst_sub_box = out_sub_box[inst_topk_indices]

        inst_result.pred_boxes = Boxes(inst_obj_box)
        inst_result.pred_sub_boxes = Boxes(inst_sub_box)

        # object score
        mask_scores_per_image = (out_pred_mask.sigmoid().flatten(1) * inst_result.pred_masks.flatten(1)).sum(1) / (inst_result.pred_masks.flatten(1).sum(1) + 1e-6)
        obj_class_scores = inst_scores_per_image * mask_scores_per_image
        
        inst_result.scores = obj_class_scores
        inst_result.pred_classes = labels_per_image

        #TODO

        # hoi
        scores_per_image, topk_indices = scores[..., :-1].max(-1) 
        sl = torch.full_like(topk_indices, 0)
        l = torch.cat((sl, topk_indices))
        b = torch.cat((out_sub_box, out_obj_box))
        bboxes = [{'bbox': bbox, 'category_id': label} for bbox, label in zip(b.to('cpu').numpy(), l.to('cpu').numpy())]
        
        hoi_scores = scores_per_image.unsqueeze(1) * verb_scores
        verb_labels = torch.arange(hoi_scores.shape[1]).view(1, -1).expand(hoi_scores.shape[0], -1)
        ids = torch.arange(b.shape[0])
        hois = [{'subject_id': subject_id, 'object_id': object_id, 'category_id': category_id, 'score': score} for
                subject_id, object_id, category_id, score in zip(ids[:ids.shape[0] // 2].to('cpu').numpy(),
                                                                ids[ids.shape[0] // 2:].to('cpu').numpy(),
                                                                verb_labels.to('cpu').numpy(), hoi_scores.to('cpu').numpy())]
        hoi_result = {'predictions': bboxes, 'hoi_prediction': hois}
        return inst_result, hoi_result
    
    def box_postprocess(self, out_bbox, img_h, img_w):
        # postprocess box height and width
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        scale_fct = torch.tensor([img_w, img_h, img_w, img_h])
        scale_fct = scale_fct.to(out_bbox)
        boxes = boxes * scale_fct
        return boxes
    
@register_model
def get_seg2hoi_model(cfg):
    return Seg2HOI(cfg)