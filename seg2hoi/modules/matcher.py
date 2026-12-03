# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DINO https://github.com/IDEA-Research/DINO by Feng Li and Hao Zhang.

"""
Modules to compute the matching cost and solve the corresponding LSAP.
"""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.cuda.amp import autocast

from detectron2.projects.point_rend.point_features import point_sample
from seg2hoi.utils.box_ops import generalized_box_iou, box_cxcywh_to_xyxy
from datasets.utils.vcoco_utils import get_coco_verb_ID_to_name
import numpy as np
from detectron2.structures import BitMasks

def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


batch_dice_loss_jit = torch.jit.script(batch_dice_loss)  # type: torch.jit.ScriptModule


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
    neg = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction="none")

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum("nc,mc->nm", neg, (1 - targets))

    return loss / hw


batch_sigmoid_ce_loss_jit = torch.jit.script(batch_sigmoid_ce_loss)  # type: torch.jit.ScriptModule


class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(
        self,
        cost_class: float = 1,
        cost_mask: float = 1,
        cost_dice: float = 1,
        num_points: int = 0,
        cost_box: float = 0,
        cost_sub_box: float = 0,
        cost_giou: float = 0,
        cost_intersection_ratio: float = 0.5,
        panoptic_on: bool = False,
        cost_verb_class: float = 0,
        seg_num_classes=80,
        do_qk_attn_loss=False,
        hungarian_matching_version=1,
        query_criterion:str='obj',
        do_intersection_mask_loss:bool=False,
        do_intersection_mask_v2:bool=True,
        do_vcoco:bool = False,
        do_hico:bool = False, 
        do_bidirectional_matching:bool = False, 
        do_sub_cls_loss:bool = False, 
        do_feature_cat:bool = False, 
        hoi_interaction_align:bool = False, 
        human_idx:int = 0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_box = cost_box
        self.cost_giou = cost_giou
        self.cost_sub_box = cost_sub_box
        self.cost_intersection_ratio = cost_intersection_ratio
        # seg
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.panoptic_on = panoptic_on

        # hoi
        self.cost_verb_class = cost_verb_class

        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "all costs cant be 0"

        self.num_points = num_points
        self.seg_num_classes = seg_num_classes

        self.do_qk_attn_loss = do_qk_attn_loss
        self.hungarian_matching_version = hungarian_matching_version
        self.query_criterion = query_criterion
        self.do_intersection_mask_loss = do_intersection_mask_loss
        self.do_intersection_mask_v2 = do_intersection_mask_v2
        
        self.do_vcoco = do_vcoco
        self.do_hico = do_hico 
        self.do_bidirectional_matching = do_bidirectional_matching
        self.do_sub_cls_loss = do_sub_cls_loss
        self.do_feature_cat = do_feature_cat
        self.hoi_interaction_align = hoi_interaction_align
        self.human_idx = human_idx
    @torch.no_grad()
    def memory_efficient_forward(self, outputs, targets, task="seg"):
        """More memory-friendly matching. Change cost to compute only certain loss in matching"""
        # Iterate through batch size        
        bs, num_queries = outputs["pred_obj_logits"].shape[:2]
        if bs == 0 or len(targets) == 0:
            return None
        
        if task == "seg":
            indices = []
            for b in range(bs):
                out_obj_bbox = outputs["pred_obj_boxes"][b]
                tgt_obj_bbox = targets[b]["obj_boxes"]

                cost_bbox = torch.cdist(out_obj_bbox, tgt_obj_bbox, p=1)
                cost_giou = -generalized_box_iou(
                    box_cxcywh_to_xyxy(out_obj_bbox), box_cxcywh_to_xyxy(tgt_obj_bbox)
                )

                out_mask = outputs["pred_obj_masks"][b]  # [num_queries, H_pred, W_pred]
                # gt masks are already padded when preparing target
                tgt_mask = targets[b]["obj_masks"].to(out_mask)

                out_prob = outputs["pred_obj_logits"][b].sigmoid()
                out_prob = out_prob[:, :self.seg_num_classes]
                tgt_ids = targets[b]["obj_labels"]
                # [num_queries, num_classes]
                # focal loss
                alpha = 0.25
                gamma = 2.0
                neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
                pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
                cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

                out_mask = out_mask[:, None]
                tgt_mask = tgt_mask[:, None]
                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(
                    1, self.num_points, 2, device=out_mask.device, dtype=tgt_mask.dtype
                )
                # get gt labels
                tgt_mask = point_sample(
                    tgt_mask,
                    point_coords.repeat(tgt_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                out_mask = point_sample(
                    out_mask,
                    point_coords.repeat(out_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                with autocast(enabled=False):
                    out_mask = out_mask.float()
                    tgt_mask = tgt_mask.float()
                    # If there's no annotations
                    if out_mask.shape[0] == 0 or tgt_mask.shape[0] == 0:
                        # Compute the focal loss between masks
                        cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
                        # Compute the dice loss betwen masks
                        cost_dice = batch_dice_loss(out_mask, tgt_mask)
                    else:
                        cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)
                        cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)

                cost_verb_class = torch.tensor(0).to(out_obj_bbox)

                # Final cost matrix
                if self.panoptic_on:
                    isthing = tgt_ids < 80
                    cost_bbox[:, ~isthing] = cost_bbox[:, isthing].mean()
                    cost_giou[:, ~isthing] = cost_giou[:, isthing].mean()
                    cost_bbox[cost_bbox.isnan()] = 0.0
                    cost_giou[cost_giou.isnan()] = 0.0

                C = (
                    self.cost_mask * cost_mask
                    + self.cost_class * cost_class
                    + self.cost_dice * cost_dice
                    + self.cost_box * cost_bbox
                    + self.cost_giou * cost_giou
                )

                C = C.reshape(num_queries, -1).cpu()
                indices.append(linear_sum_assignment(C))

        if task == "od":
            indices = []
            for b in range(bs):
                out_obj_bbox = outputs["pred_obj_boxes"][b]
                tgt_obj_bbox = targets[b]["obj_boxes"]

                cost_bbox = torch.cdist(out_obj_bbox, tgt_obj_bbox, p=1)
                cost_giou = -generalized_box_iou(
                    box_cxcywh_to_xyxy(out_obj_bbox), box_cxcywh_to_xyxy(tgt_obj_bbox)
                )

                out_prob = outputs["pred_obj_logits"][b].sigmoid()
                out_prob = out_prob[:, :self.seg_num_classes]
                tgt_ids = targets[b]["obj_labels"]
                # [num_queries, num_classes]
                # focal loss
                alpha = 0.25
                gamma = 2.0
                neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-(1 - out_prob + 1e-8).log())
                pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
                cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

                # Final cost matrix
                if self.panoptic_on:
                    isthing = tgt_ids < 80
                    cost_bbox[:, ~isthing] = cost_bbox[:, isthing].mean()
                    cost_giou[:, ~isthing] = cost_giou[:, isthing].mean()
                    cost_bbox[cost_bbox.isnan()] = 0.0
                    cost_giou[cost_giou.isnan()] = 0.0

                C = (
                    self.cost_class * cost_class
                    + self.cost_box * cost_bbox
                    + self.cost_giou * cost_giou
                )

                C = C.reshape(num_queries, -1).cpu()
                indices.append(linear_sum_assignment(C))

        elif task == "hoi" and self.query_criterion == 'obj':
            out_obj_prob = outputs["pred_obj_logits"].flatten(0, 1).softmax(-1)
            out_verb_prob = outputs["pred_verb_logits"].flatten(0, 1).sigmoid()
            out_sub_bbox = outputs["pred_sub_boxes"].flatten(0, 1)
            out_obj_bbox = outputs["pred_obj_boxes"].flatten(0, 1)

            tgt_obj_labels = torch.cat([v["obj_labels"] for v in targets])
            tgt_verb_labels = torch.cat([v["verb_labels"] for v in targets])
            tgt_sub_boxes = torch.cat([v["sub_boxes"] for v in targets])
            tgt_obj_boxes = torch.cat([v["obj_boxes"] for v in targets])

            verb_names = []
            tgt_verb_test = tgt_verb_labels.cpu()
            for verb_label in tgt_verb_test:
                verb_name = get_coco_verb_ID_to_name(np.where(verb_label.numpy() == 1)[0][-1])
                verb_names.append(verb_name)
            cost_obj_class = -out_obj_prob[:, tgt_obj_labels]

            tgt_verb_labels_permute = tgt_verb_labels.permute(1, 0)
            cost_verb_class = (
                -(
                    out_verb_prob.matmul(tgt_verb_labels_permute)
                    / (tgt_verb_labels_permute.sum(dim=0, keepdim=True) + 1e-4)
                    + (1 - out_verb_prob).matmul(1 - tgt_verb_labels_permute)
                    / ((1 - tgt_verb_labels_permute).sum(dim=0, keepdim=True) + 1e-4)
                )
                / 2
            )

            cost_sub_bbox = torch.cdist(out_sub_bbox, tgt_sub_boxes, p=1)
            cost_obj_bbox = torch.cdist(out_obj_bbox, tgt_obj_boxes, p=1) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
            if cost_sub_bbox.shape[1] == 0:
                cost_bbox = cost_sub_bbox
            else:
                cost_bbox = torch.stack((cost_sub_bbox, cost_obj_bbox)).max(dim=0)[0]
                
            cost_sub_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_sub_bbox), box_cxcywh_to_xyxy(tgt_sub_boxes), out_sub_bbox=out_sub_bbox
            )

            cost_obj_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_obj_bbox), box_cxcywh_to_xyxy(tgt_obj_boxes)
            ) + cost_sub_giou * (tgt_obj_boxes == 0).all(dim=1).unsqueeze(0)
            if cost_sub_giou.shape[1] == 0:
                cost_giou = cost_sub_giou
            else:
                cost_giou = torch.stack((cost_sub_giou, cost_obj_giou)).max(dim=0)[0]

            C = (
                self.cost_class * cost_obj_class
                + self.cost_verb_class * cost_verb_class
                + self.cost_box * cost_bbox
                + self.cost_giou * cost_giou
            )

            C = C.view(bs, num_queries, -1).cpu()

            sizes = [len(v["obj_labels"]) for v in targets]
            indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]

        elif task == "hoi_self_sup" and self.query_criterion == 'obj' and self.hoi_interaction_align:
            indices = [] 
            indices_for_sub = [] 
            
            for b in range(bs):
                out_obj_prob = outputs["pred_obj_logits"][b].softmax(-1)
                # out_sub_prob = outputs["pred_sub_logits"][b].softmax(-1)
                out_sub_prob = outputs["pred_sub_logits"][b].sigmoid()
                out_verb_prob = outputs["pred_verb_logits"][b].sigmoid()
                out_sub_bbox = outputs["pred_sub_boxes"][b]
                out_obj_bbox = outputs["pred_obj_boxes"][b]
                out_mask = outputs["pred_obj_masks"][b]  # [num_queries, H_pred, W_pred]
                output_attn_weights = outputs["pred_qk_weights"][b]
                
                tgt_obj_labels = targets[b]["obj_labels"]
                tgt_verb_labels = targets[b]["verb_labels"]
                tgt_sub_boxes = targets[b]["sub_boxes"]
                tgt_obj_boxes = targets[b]["obj_boxes"]

                # first of all, make self-supervised interaction Mask 
                mask_dino_prob = outputs['self_sup_buffer'][b]["mask_dino_obj_logit"]
                mask_dino_boxes = outputs['self_sup_buffer'][b]["mask_dino_obj_boxes"]
                mask_dino_masks = outputs['self_sup_buffer'][b]["mask_dino_obj_masks"]
                seg2hoi_human_batch_idx = outputs['self_sup_buffer'][b]["seg2hoi_human_batch_idx"]
                seg2hoi_human_features_mask = outputs['self_sup_buffer'][b]["seg2hoi_human_features_mask"]
                
                tgt_mask = torch.zeros((tgt_sub_boxes.size(0),mask_dino_masks.size(1), mask_dino_masks.size(2))).to(mask_dino_masks)
                tgt_intersection_mask = torch.zeros((tgt_sub_boxes.size(0),mask_dino_masks.size(1), mask_dino_masks.size(2))).to(mask_dino_masks)

                if self.do_qk_attn_loss:
                    tgt_qk_weight = torch.zeros((output_attn_weights.size(0), output_attn_weights.size(1))).to(mask_dino_masks)
                if self.do_intersection_mask_loss:
                    out_intersection_mask = outputs["pred_intersection_masks"][b]
                # if self.do_sub_cls_loss:
                #     out_sub_cls = outputs["pred_sub_cls"][b]
                #     tgt_sub_cls = torch.zeros((tgt_sub_boxes.size(0), out_sub_cls.size(1))).to(mask_dino_masks)
                #     # print("out_sub_cls preds : ", out_sub_cls.requires_grad)

                if self.hungarian_matching_version ==1:
                    xyxy_bbox = box_cxcywh_to_xyxy(out_obj_bbox)
                    tgt_sub_bbox = box_cxcywh_to_xyxy(tgt_sub_boxes)
                    tgt_obj_bbox = box_cxcywh_to_xyxy(tgt_obj_boxes)
                    cost_bbox = torch.cdist(out_obj_bbox, tgt_obj_boxes, p=1) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)

                    try:
                        # what happen nan value in sub_bbox ? 
                        cost_sub_giou = -generalized_box_iou(
                            box_cxcywh_to_xyxy(out_sub_bbox), tgt_sub_bbox, out_sub_bbox=out_sub_bbox
                        )
                        
                        cost_sub_bbox = torch.cdist(out_sub_bbox, tgt_sub_boxes, p=1)
                        # what happen nan value in sub_bbox ? 
                        do_sub_bbox_pass = False
                        targets[b]['sub_bbox_pass'] = torch.tensor([0]).to(cost_sub_bbox.device)    
                        
                        cost_giou = -generalized_box_iou(
                        xyxy_bbox, tgt_obj_bbox
                        ) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                    except:
                        print("cost_sub_giou Nan !!")
                        cost_sub_giou = torch.zeros_like(cost_bbox).to(cost_bbox.device)
                        cost_sub_bbox = torch.zeros_like(cost_bbox).to(cost_bbox.device)
                        do_sub_bbox_pass = True 
                        targets[b]['sub_bbox_pass'] = torch.tensor([0]).to(cost_sub_bbox.device)    

                        cost_giou = torch.zeros_like(cost_bbox).to(cost_sub_bbox.device)
                        
                    cost_obj_class = -out_obj_prob[:, tgt_obj_labels] * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                    cost_sub_class = -out_sub_prob[:, self.human_idx] 
                    cost_sub_class = cost_sub_class.unsqueeze(-1)
                    
                    tgt_verb_labels_permute = tgt_verb_labels.permute(1, 0)
                    cost_verb_class = torch.tensor(0).to(out_obj_bbox)
                    cost_verb_class = (
                        -(
                            out_verb_prob.matmul(tgt_verb_labels_permute)
                            / (tgt_verb_labels_permute.sum(dim=0, keepdim=True) + 1e-4)
                            + (1 - out_verb_prob).matmul(1 - tgt_verb_labels_permute)
                            / (2 * (1 - tgt_verb_labels_permute).sum(dim=0, keepdim=True) + 1e-4)
                        )
                        / 2
                    )
                    
                    cost_sub_bbox_for_self_sup = torch.cdist(out_obj_bbox, tgt_sub_boxes, p=1)
                    try:
                        cost_sub_giou_for_self_sup = -generalized_box_iou(
                           box_cxcywh_to_xyxy(out_obj_bbox) , tgt_sub_bbox, out_sub_bbox=out_obj_bbox
                        )
                    except:
                        cost_sub_giou_for_self_sup = torch.zeros_like(cost_sub_bbox_for_self_sup).to(cost_sub_bbox_for_self_sup.device)
                        
                    # self-supervised target_label
                    psudo_label_table = torch.zeros(seg2hoi_human_batch_idx.shape, dtype=torch.long).to(seg2hoi_human_batch_idx) + 0.01
                    for u, label in enumerate(tgt_obj_labels):
                        # sub_mask 더해주는 부분
                        sub_top_idx = seg2hoi_human_batch_idx
                        
                        sub_cost = (cost_sub_bbox_for_self_sup[sub_top_idx] + 5 * cost_sub_giou_for_self_sup[sub_top_idx])[:, u] 
                        if sub_cost.min() > 1:
                            sub_arg_min = None 
                            # print("sub_cost.min()", sub_cost.min(), sub_cost.max())
                        else:
                            sub_max_idx = sub_top_idx[torch.argmin(sub_cost)]
                            selected_mask = mask_dino_masks[sub_max_idx] > 0

                            cost_bbox_qk = torch.cdist(out_obj_bbox[sub_max_idx].view(1,-1), out_obj_bbox[seg2hoi_human_batch_idx], p=1) + psudo_label_table
                            tgt_mask[u] += selected_mask
                            
                            if self.do_intersection_mask_loss:
                                # get_sub_bbox_from masks 
                                sub_bbox_from_mask = BitMasks(selected_mask.unsqueeze(0)).get_bounding_boxes().tensor.to(torch.int).numpy()[0]

                                # print("tgt_mask shape ", selected_mask.shape, sub_bbox_from_mask,  tgt_mask[u].shape, 256 * xyxy_bbox[sub_max_idx], 256 * tgt_sub_bbox[u])
                                # qk_attn_weight  self-supervised label 생성. 
                            sub_arg_min = cost_bbox_qk.argmin()
                            
                        obj_max_idx = None 
                        # obj_mask 더해주는 부분
                        if label == 80:
                            pass 
                        else:
                            top_5_value, top_5_obj_idx = torch.topk(mask_dino_prob[:, label], 5)
                            obj_cost = ((cost_bbox[top_5_obj_idx] + 5 * cost_giou[top_5_obj_idx]))[:,u]

                            if obj_cost.min() > 2.0:
                                # 특정 cost 보다 더 작으면 무시. 
                                # print("obj cost.min()", obj_cost.min(), obj_cost.max())
                                pass 
                            else:
                                # print("get obj mask ")

                                obj_max_idx = top_5_obj_idx[torch.argmin(obj_cost + top_5_value  * 0.05)] # obj_class를 얼마나 반영할지 
                                selected_obj_mask = mask_dino_masks[obj_max_idx] > 0

                                tgt_mask[u] += selected_obj_mask
                                # print("self.do_intersection_mask_v2", self.do_intersection_mask_v2)
                                if self.do_intersection_mask_loss:
                                    # obj_bbox_from_mask = BitMasks(selected_obj_mask.unsqueeze(0)).get_bounding_boxes().tensor.to(torch.int).numpy()[0]
                                    obj_bbox_from_mask = (256 * tgt_obj_bbox[u]).int()
                                    # print("obj_bbox_from_mask shape ", selected_obj_mask.shape, obj_bbox_from_mask,  tgt_mask[u].shape, 256 * xyxy_bbox[obj_max_idx], (256 * tgt_obj_bbox[u]).int())

                                    if sub_arg_min != None:
                                        intersec_bbox = [max(sub_bbox_from_mask[i], obj_bbox_from_mask[i]) if i<2 else min(sub_bbox_from_mask[i], obj_bbox_from_mask[i]) for i in range(len(sub_bbox_from_mask))]
                                        # print("Need to get intersection region", intersec_bbox)
                                        # print(tgt_intersection_mask[u][intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]].shape)
                                        
                                        # tgt_intersection_mask[u][intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]] = \
                                        #     selected_obj_mask[intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]] + \
                                        #         selected_mask[intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]]
                                        box_h_min = max(0, intersec_bbox[1] -3)
                                        box_h_max = min(255, intersec_bbox[3] + 3)
                                        box_w_min = max(0, intersec_bbox[0] -3)
                                        box_w_max = min(255, intersec_bbox[2] + 3)
                                        tgt_intersection_mask[u][box_h_min: box_h_max, box_w_min: box_w_max] = \
                                            selected_obj_mask[box_h_min: box_h_max, box_w_min: box_w_max] + \
                                                selected_mask[box_h_min: box_h_max, box_w_min: box_w_max]
                                        
                                        
                                        if self.do_intersection_mask_v2:
                                            # print("intersection mask v2  !!!")
                                            if torch.sum(tgt_intersection_mask[u]) == 0:
                                                # print("Do intersection v2 ")

                                                obj_center = [(obj_bbox_from_mask[i] + obj_bbox_from_mask[i+2])/2 for i in range(len(sub_bbox_from_mask[:2]))] 
                                                sub_center = [(sub_bbox_from_mask[i] + sub_bbox_from_mask[i+2])/2 for i in range(len(sub_bbox_from_mask[:2]))] 
                                                center_point = [(obj_center[i] + sub_center[i])/2  for i in range(len(sub_bbox_from_mask[:2]))]
                                                
                                                box_lst = [obj_bbox_from_mask, sub_bbox_from_mask]
                                                mask_lst = [selected_obj_mask, selected_mask]
                                                for _, box in enumerate([obj_center, sub_center]): # box -> x,y 기준   # image -> h,w 기준 
                                                    related_point = [(box[i] - center_point[i]) for i in range(len(sub_bbox_from_mask[:2]))]

                                                    if abs(related_point[0]) < abs(related_point[1]):
                                                        # print("Need consider H", related_point[1])
                                                        if related_point[1] > 0:                                                        
                                                            tgt_intersection_mask[u][box_lst[_][1]:int(box[1]), box_lst[_][0]:box_lst[_][2]] = \
                                                                mask_lst[_][box_lst[_][1]:int(box[1]), box_lst[_][0]:box_lst[_][2]] 
                                                        else:                                                        
                                                            tgt_intersection_mask[u][int(box[1]):box_lst[_][3], box_lst[_][0]:box_lst[_][2]] = \
                                                                mask_lst[_][int(box[1]):box_lst[_][3], box_lst[_][0]:box_lst[_][2]] 
                                                    else:
                                                        # print("Need consider W", related_point[0])
                                                        if related_point[0] > 0:
                                                            tgt_intersection_mask[u][box_lst[_][1]:box_lst[_][3], box_lst[_][0]:int(box[0])] = \
                                                                mask_lst[_][box_lst[_][1]:box_lst[_][3], box_lst[_][0]:int(box[0])]
                                                        else:
                                                            tgt_intersection_mask[u][box_lst[_][1]:box_lst[_][3], int(box[0]):box_lst[_][2]] = \
                                                                mask_lst[_][box_lst[_][1]:box_lst[_][3], int(box[0]):box_lst[_][2]]
                                                
                                                # print("intersection mask sum : ", torch.sum(tgt_intersection_mask[u]))
                                                # print("obj_bbox_from mask : ", obj_bbox_from_mask, "sub_bbox_from_mask : ",  sub_bbox_from_mask)
                            # confirm results
                            # print(tgt_sub_boxes[sub_idx], "vs", out_sub_bbox[sub_max_idx])
                        # if obj_max_idx == None:           
                        #     pass 
                        # elif label == 80:
                        if sub_arg_min != None and self.do_qk_attn_loss:
                            if label == 80 or obj_max_idx == None:
                                tgt_qk_weight[sub_top_idx[sub_arg_min], sub_arg_min] = 1
                            else:
                                tgt_qk_weight[obj_max_idx, sub_arg_min] = 1
                        
                        psudo_label_table[sub_arg_min] = psudo_label_table[sub_arg_min] + 0.05

                targets[b]['obj_masks'] = tgt_mask.clip(0,1).detach()
                if self.do_qk_attn_loss:
                    targets[b]['self_sup_qk_weight'] = tgt_qk_weight.detach()
                    targets[b]['self_sup_qk_mask'] = seg2hoi_human_features_mask.detach()
                if self.do_intersection_mask_loss:
                    targets[b]['intersection_masks'] = tgt_intersection_mask.clip(0,1).detach()
                
                tgt_mask = targets[b]['obj_masks']
                
                out_mask = out_mask[:, None]
                tgt_mask = tgt_mask[:, None]
                
                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(
                    1, self.num_points, 2, device=out_mask.device, dtype=tgt_mask.dtype
                )
                # get gt labels
                tgt_mask = point_sample(
                    tgt_mask,
                    point_coords.repeat(tgt_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                out_mask = point_sample(
                    out_mask,
                    point_coords.repeat(out_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                with autocast(enabled=False):
                    out_mask = out_mask.float()
                    tgt_mask = tgt_mask.float()
                    # If there's no annotations
                    if out_mask.shape[0] == 0 or tgt_mask.shape[0] == 0:
                        # Compute the focal loss between masks
                        cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
                        # Compute the dice loss betwen masks
                        cost_dice = batch_dice_loss(out_mask, tgt_mask)
                    else:
                        cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)
                        cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)
                        
                # if self.do_intersection_mask_loss:
                #     tgt_intersectoin_mask = targets[b]['intersection_masks']
                
                #     out_mask = out_intersection_mask[:, None]
                #     tgt_mask = tgt_intersectoin_mask[:, None]
                    
                #     # all masks share the same set of points for efficient matching!
                #     point_coords = torch.rand(
                #         1, self.num_points, 2, device=out_mask.device, dtype=tgt_mask.dtype
                #     )
                #     # get gt labels
                #     tgt_mask = point_sample(
                #         tgt_mask,
                #         point_coords.repeat(tgt_mask.shape[0], 1, 1),
                #         align_corners=False,
                #     ).squeeze(1)

                #     out_mask = point_sample(
                #         out_mask,
                #         point_coords.repeat(out_mask.shape[0], 1, 1),
                #         align_corners=False,
                #     ).squeeze(1)

                #     with autocast(enabled=False):
                #         out_mask = out_mask.float()
                #         tgt_mask = tgt_mask.float()
                #         # If there's no annotations
                #         if out_mask.shape[0] == 0 or tgt_mask.shape[0] == 0:
                #             # Compute the focal loss between masks
                #             cost_intersection_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
                #             # Compute the dice loss betwen masks
                #             cost_intersection_dice = batch_dice_loss(out_mask, tgt_mask)
                #         else:
                #             cost_intersection_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)
                #             cost_intersection_dice = batch_dice_loss_jit(out_mask, tgt_mask)
                # else:
                #     cost_intersection_dice = torch.zeros_like(cost_dice) 
                #     cost_intersection_mask = torch.zeros_like(cost_mask)
                # FOR HICO
                # print(cost_obj_class.shape, cost_bbox.shape, cost_giou.shape, cost_sub_bbox.shape,  cost_sub_giou.shape ,cost_mask.shape)
                if self.do_vcoco:
                    C = (
                        self.cost_class * cost_obj_class
                        # + self.cost_class/1.5 * cost_sub_class
                        # + self.cost_class * cost_sub_class
                        + self.cost_verb_class * cost_verb_class
                        + self.cost_box * cost_bbox
                        + self.cost_sub_box * cost_sub_bbox
                        + self.cost_giou * cost_giou
                        + self.cost_sub_box * cost_sub_giou
                        + self.cost_dice * cost_dice
                        + self.cost_mask * cost_mask
                        # + self.cost_dice * self.cost_intersection_ratio * cost_intersection_dice
                        # + self.cost_mask * self.cost_intersection_ratio * cost_intersection_mask
                    )

                if self.do_hico:
                    # if do_sub_bbox_pass:
                    #     C = (
                    #         self.cost_class * cost_obj_class
                    #         # + self.cost_class/1.5 * cost_sub_class
                    #         # + self.cost_class * cost_sub_class
                    #         + self.cost_verb_class * cost_verb_class
                    #         # + self.cost_box * cost_bbox
                    #         # + self.cost_sub_box * cost_sub_bbox
                    #         # + self.cost_giou * cost_giou
                    #         # + self.cost_sub_box * cost_sub_giou
                    #         + self.cost_dice * cost_dice
                    #         + self.cost_mask * cost_mask
                    #     )
                        
                    # else:
                    C = (
                        self.cost_class * cost_obj_class
                        # + self.cost_class/1.5 * cost_sub_class
                        # + self.cost_class * cost_sub_class
                        + self.cost_verb_class * cost_verb_class
                        + self.cost_box * cost_bbox
                        + self.cost_sub_box * cost_sub_bbox
                        + self.cost_giou * cost_giou
                        + self.cost_sub_box * cost_sub_giou
                        + self.cost_dice * cost_dice
                        + self.cost_mask * cost_mask
                        # + self.cost_dice * self.cost_intersection_ratio * cost_intersection_dice
                        # + self.cost_mask * self.cost_intersection_ratio * cost_intersection_mask
                    )

                C = torch.where(torch.isnan(C), 100.0, C)

                C = C.reshape(C.size(0), -1).cpu()
                indices.append(linear_sum_assignment(C))

            indices = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                for i, j in indices
            ]
            # print("Hello ! hoi_interaction_align ") 
            # print(indices)
            return indices

            
        elif task == "hoi_self_sup" and  self.query_criterion == 'obj' and not self.hoi_interaction_align:
            indices = [] 
            indices_for_sub = [] 

            for b in range(bs):
                out_obj_prob = outputs["pred_obj_logits"][b].softmax(-1)
                out_verb_prob = outputs["pred_verb_logits"][b].sigmoid()
                out_sub_bbox = outputs["pred_sub_boxes"][b]
                out_obj_bbox = outputs["pred_obj_boxes"][b]
                out_mask = outputs["pred_obj_masks"][b]  # [num_queries, H_pred, W_pred]
                output_attn_weights = outputs["pred_qk_weights"][b]
                
                tgt_obj_labels = targets[b]["obj_labels"]
                tgt_verb_labels = targets[b]["verb_labels"]
                tgt_sub_boxes = targets[b]["sub_boxes"]
                tgt_obj_boxes = targets[b]["obj_boxes"]

                # first of all, make self-supervised interaction Mask 
                mask_dino_prob = outputs['self_sup_buffer'][b]["mask_dino_obj_logit"]
                mask_dino_boxes = outputs['self_sup_buffer'][b]["mask_dino_obj_boxes"]
                mask_dino_masks = outputs['self_sup_buffer'][b]["mask_dino_obj_masks"]
                seg2hoi_human_batch_idx = outputs['self_sup_buffer'][b]["seg2hoi_human_batch_idx"]
                seg2hoi_human_features_mask = outputs['self_sup_buffer'][b]["seg2hoi_human_features_mask"]
                seg2hoi_human_features_mask = torch.where(seg2hoi_human_features_mask == False, 1, 0)
                # print(seg2hoi_human_features_mask)
                # Make zeros tensor
                tgt_mask = torch.zeros((tgt_sub_boxes.size(0),mask_dino_masks.size(1), mask_dino_masks.size(2))).to(mask_dino_masks)
                tgt_intersection_mask = torch.zeros((tgt_sub_boxes.size(0),mask_dino_masks.size(1), mask_dino_masks.size(2))).to(mask_dino_masks)

                if self.do_qk_attn_loss:
                    tgt_qk_weight = torch.zeros((output_attn_weights.size(0), output_attn_weights.size(1))).to(mask_dino_masks)

                # if self.do_sub_cls_loss:
                #     out_sub_cls = outputs["pred_sub_cls"][b]
                #     tgt_sub_cls = torch.zeros((tgt_sub_boxes.size(0), out_sub_cls.size(1))).to(mask_dino_masks)
                #     # print("out_sub_cls preds : ", out_sub_cls.requires_grad)

                if self.hungarian_matching_version ==1:
                    # print("matching v1")
                    xyxy_bbox = box_cxcywh_to_xyxy(out_obj_bbox)
                    tgt_sub_bbox = box_cxcywh_to_xyxy(tgt_sub_boxes)
                    tgt_obj_bbox = box_cxcywh_to_xyxy(tgt_obj_boxes)
                    cost_bbox = torch.cdist(out_obj_bbox, tgt_obj_boxes, p=1) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)

                    try:
                        # what happen nan value in sub_bbox ? 
                        cost_sub_giou = -generalized_box_iou(
                            box_cxcywh_to_xyxy(out_sub_bbox), tgt_sub_bbox, out_sub_bbox=out_sub_bbox
                        )
                        cost_sub_bbox = torch.cdist(out_sub_bbox, tgt_sub_boxes, p=1)
                        # what happen nan value in sub_bbox ? 
                        do_sub_bbox_pass = False
                        targets[b]['sub_bbox_pass'] = torch.tensor([0]).to(cost_sub_bbox.device)    
                        
                        cost_giou = -generalized_box_iou(
                        xyxy_bbox, tgt_obj_bbox
                        ) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                    except:
                        print("cost_sub_giou Nan !!")
                        cost_sub_giou = torch.zeros_like(cost_bbox).to(cost_giou.device)
                        cost_sub_bbox = torch.zeros_like(cost_bbox).to(cost_bbox.device)
                        do_sub_bbox_pass = True 
                        targets[b]['sub_bbox_pass'] = torch.tensor([0]).to(cost_sub_bbox.device)    

                        cost_giou = torch.zeros_like(cost_bbox).to(cost_giou.device)
                        
                    cost_obj_class = -out_obj_prob[:, tgt_obj_labels]
                    
                    tgt_verb_labels_permute = tgt_verb_labels.permute(1, 0)
                    cost_verb_class = torch.tensor(0).to(out_obj_bbox)
                    cost_verb_class = (
                        -(
                            out_verb_prob.matmul(tgt_verb_labels_permute)
                            / (tgt_verb_labels_permute.sum(dim=0, keepdim=True) + 1e-4)
                            + (1 - out_verb_prob).matmul(1 - tgt_verb_labels_permute)
                            / ((1 - tgt_verb_labels_permute).sum(dim=0, keepdim=True) + 1e-4)
                        )
                        / 2
                    )

                    cost_sub_bbox = torch.cdist(out_obj_bbox, tgt_sub_boxes, p=1)
                    cost_sub_giou = -generalized_box_iou(
                           box_cxcywh_to_xyxy(out_obj_bbox) , tgt_sub_bbox, out_sub_bbox=out_obj_bbox
                    )
                    # self-supervised target_label
                    psudo_label_table = torch.zeros(seg2hoi_human_batch_idx.shape, dtype=torch.long).to(seg2hoi_human_batch_idx) + 0.01
                    for u, label in enumerate(tgt_obj_labels):
                        # sub_mask 더해주는 부분
                        sub_top_idx = seg2hoi_human_batch_idx
                        
                        sub_cost = (cost_sub_bbox[sub_top_idx] - 5 * cost_sub_giou[sub_top_idx])[:, u] 
                        if sub_cost.max() < -1:
                            sub_arg_min = None 
                        else:
                            sub_max_idx = sub_top_idx[torch.argmax(sub_cost)]
                            selected_mask = mask_dino_masks[sub_max_idx] > 0

                            cost_bbox_qk = torch.cdist(out_obj_bbox[sub_max_idx].view(1,-1), out_obj_bbox[seg2hoi_human_batch_idx], p=1) + psudo_label_table
                            tgt_mask[u] += selected_mask
                            
                            if self.do_intersection_mask_loss:
                                # get_sub_bbox_from masks 
                                sub_bbox_from_mask = BitMasks(selected_mask.unsqueeze(0)).get_bounding_boxes().tensor.to(torch.int).numpy()[0]

                                # print("tgt_mask shape ", selected_mask.shape, sub_bbox_from_mask,  tgt_mask[u].shape, 256 * xyxy_bbox[sub_max_idx], 256 * tgt_sub_bbox[u])
                                # qk_attn_weight  self-supervised label 생성. 
                            sub_arg_min = cost_bbox_qk.argmin()
                            
                        obj_max_idx = None 
                        # obj_mask 더해주는 부분
                        if label == 80:
                            pass 
                        else:
                            top_5_value, top_5_obj_idx = torch.topk(mask_dino_prob[:, label], 5)
                            obj_cost = ((cost_bbox[top_5_obj_idx] - 5 * cost_giou[top_5_obj_idx]))[:,u]

                            if obj_cost.max() < -2.5:
                                # 특정 cost 보다 더 작으면 무시. 
                                pass 
                            else:
                                obj_max_idx = top_5_obj_idx[torch.argmax(obj_cost + top_5_value  * 0.05)] # obj_class를 얼마나 반영할지 
                                selected_obj_mask = mask_dino_masks[obj_max_idx] > 0

                                tgt_mask[u] += selected_obj_mask

                                if self.do_intersection_mask_loss:
                                    # obj_bbox_from_mask = BitMasks(selected_obj_mask.unsqueeze(0)).get_bounding_boxes().tensor.to(torch.int).numpy()[0]
                                    obj_bbox_from_mask = (256 * tgt_obj_bbox[u]).int()
                                    # print("obj_bbox_from_mask shape ", selected_obj_mask.shape, obj_bbox_from_mask,  tgt_mask[u].shape, 256 * xyxy_bbox[obj_max_idx], (256 * tgt_obj_bbox[u]).int())

                                    if sub_arg_min != None:
                                        intersec_bbox = [max(sub_bbox_from_mask[i], obj_bbox_from_mask[i]) if i<2 else min(sub_bbox_from_mask[i], obj_bbox_from_mask[i]) for i in range(len(sub_bbox_from_mask))]
                                        # print("Need to get intersection region", intersec_bbox)
                                        # print(tgt_intersection_mask[u][intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]].shape)
                                        
                                        # tgt_intersection_mask[u][intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]] = \
                                        #     selected_obj_mask[intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]] + \
                                        #         selected_mask[intersec_bbox[1]:intersec_bbox[3], intersec_bbox[0]:intersec_bbox[2]]
                                        box_h_min = max(0, intersec_bbox[1] -3)
                                        box_h_max = min(255, intersec_bbox[3] + 3)
                                        box_w_min = max(0, intersec_bbox[0] -3)
                                        box_w_max = min(255, intersec_bbox[2] + 3)
                                        tgt_intersection_mask[u][box_h_min: box_h_max, box_w_min: box_w_max] = \
                                            selected_obj_mask[box_h_min: box_h_max, box_w_min: box_w_max] + \
                                                selected_mask[box_h_min: box_h_max, box_w_min: box_w_max]
                                        
                                        
                                        if self.do_intersection_mask_v2:
                                            if torch.sum(tgt_intersection_mask[u]) == 0:
                                                # print("Do intersection v2 ")

                                                obj_center = [(obj_bbox_from_mask[i] + obj_bbox_from_mask[i+2])/2 for i in range(len(sub_bbox_from_mask[:2]))] 
                                                sub_center = [(sub_bbox_from_mask[i] + sub_bbox_from_mask[i+2])/2 for i in range(len(sub_bbox_from_mask[:2]))] 
                                                center_point = [(obj_center[i] + sub_center[i])/2  for i in range(len(sub_bbox_from_mask[:2]))]
                                                
                                                box_lst = [obj_bbox_from_mask, sub_bbox_from_mask]
                                                mask_lst = [selected_obj_mask, selected_mask]
                                                for _, box in enumerate([obj_center, sub_center]): # box -> x,y 기준   # image -> h,w 기준 
                                                    related_point = [(box[i] - center_point[i]) for i in range(len(sub_bbox_from_mask[:2]))]

                                                    if abs(related_point[0]) < abs(related_point[1]):
                                                        # print("Need consider H", related_point[1])
                                                        if related_point[1] > 0:                                                        
                                                            tgt_intersection_mask[u][box_lst[_][1]:int(box[1]), box_lst[_][0]:box_lst[_][2]] = \
                                                                mask_lst[_][box_lst[_][1]:int(box[1]), box_lst[_][0]:box_lst[_][2]] 
                                                        else:                                                        
                                                            tgt_intersection_mask[u][int(box[1]):box_lst[_][3], box_lst[_][0]:box_lst[_][2]] = \
                                                                mask_lst[_][int(box[1]):box_lst[_][3], box_lst[_][0]:box_lst[_][2]] 
                                                    else:
                                                        # print("Need consider W", related_point[0])
                                                        if related_point[0] > 0:
                                                            tgt_intersection_mask[u][box_lst[_][1]:box_lst[_][3], box_lst[_][0]:int(box[0])] = \
                                                                mask_lst[_][box_lst[_][1]:box_lst[_][3], box_lst[_][0]:int(box[0])]
                                                        else:
                                                            tgt_intersection_mask[u][box_lst[_][1]:box_lst[_][3], int(box[0]):box_lst[_][2]] = \
                                                                mask_lst[_][box_lst[_][1]:box_lst[_][3], int(box[0]):box_lst[_][2]]
                                                
                                                # print("intersection mask sum : ", torch.sum(tgt_intersection_mask[u]))
                                                # print("obj_bbox_from mask : ", obj_bbox_from_mask, "sub_bbox_from_mask : ",  sub_bbox_from_mask)
                            # confirm results
                            # print(tgt_sub_boxes[sub_idx], "vs", out_sub_bbox[sub_max_idx])
                        # if obj_max_idx == None:           
                        #     pass 
                        # elif label == 80:
                        if sub_arg_min != None and self.do_qk_attn_loss:
                            if label == 80 or obj_max_idx == None:
                                tgt_qk_weight[sub_top_idx[sub_arg_min], sub_arg_min] = 1
                            else:
                                tgt_qk_weight[obj_max_idx, sub_arg_min] = 1
                        
                        psudo_label_table[sub_arg_min] = psudo_label_table[sub_arg_min] + 0.05
                
                # matching v2 
                elif self.hungarian_matching_version == 2:
                    # print("matching v2")
                    cost_bbox = torch.cdist(out_obj_bbox, tgt_obj_boxes, p=1) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                    cost_giou = -generalized_box_iou(
                        box_cxcywh_to_xyxy(out_obj_bbox), box_cxcywh_to_xyxy(tgt_obj_boxes)
                    ) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                    
                    cost_sub_bbox_for_cost = torch.cdist(out_sub_bbox, tgt_sub_boxes, p=1)
                    cost_sub_giou_for_cost = -generalized_box_iou(
                        box_cxcywh_to_xyxy(out_sub_bbox), box_cxcywh_to_xyxy(tgt_sub_boxes), out_sub_bbox=out_sub_bbox
                    )

                    cost_obj_class = -out_obj_prob[:, tgt_obj_labels]
                    
                    tgt_verb_labels_permute = tgt_verb_labels.permute(1, 0)
                    cost_verb_class = torch.tensor(0).to(out_obj_bbox)
                    cost_verb_class = (
                        -(
                            out_verb_prob.matmul(tgt_verb_labels_permute)
                            / (tgt_verb_labels_permute.sum(dim=0, keepdim=True) + 1e-4)
                            + (1 - out_verb_prob).matmul(1 - tgt_verb_labels_permute)
                            / ((1 - tgt_verb_labels_permute).sum(dim=0, keepdim=True) + 1e-4)
                        )
                        / 2
                    )
            
                    # self-supervised target_label
                    psudo_label_table = torch.zeros(seg2hoi_human_batch_idx.shape, dtype=torch.long).to(seg2hoi_human_batch_idx) + 0.01
                    for u, label in enumerate(tgt_obj_labels):
                        # sub_mask 더해주는 부분
                        sub_top_idx = seg2hoi_human_batch_idx
                        
                        cost_sub_bbox = torch.cdist(out_obj_bbox, tgt_sub_boxes, p=1)
                        cost_sub_giou = -generalized_box_iou(
                            box_cxcywh_to_xyxy(out_obj_bbox), box_cxcywh_to_xyxy(tgt_sub_boxes), out_sub_bbox=out_obj_bbox
                        )
                        
                        sub_cost = (cost_sub_bbox[sub_top_idx] - 5 * cost_sub_giou[sub_top_idx])[:, u] 
                        if sub_cost.max() < -1:
                            sub_arg_min = None 
                        else:
                            sub_max_idx = sub_top_idx[torch.argmax(sub_cost)]
                            selected_mask = mask_dino_masks[sub_max_idx] > 0

                            cost_bbox_qk = torch.cdist(mask_dino_boxes[sub_max_idx].view(1,-1), mask_dino_boxes[seg2hoi_human_batch_idx], p=1) + psudo_label_table
                            tgt_mask[u] += selected_mask

                            # qk_attn_weight  self-supervised label 생성. 
                            sub_arg_min = cost_bbox_qk.argmin()
                            
                        obj_max_idx = None 
                        # obj_mask 더해주는 부분
                        if label == 80:
                            pass 
                        else:
                            top_5_value, top_5_obj_idx = torch.topk(mask_dino_prob[:, label], 5)
                            obj_cost = ((2*cost_bbox[top_5_obj_idx] - 10 * cost_giou[top_5_obj_idx]))[:,u]

                            if obj_cost.max() < -4:
                                # 특정 cost 보다 더 작으면 무시. 
                                pass 
                            else:
                                obj_max_idx = top_5_obj_idx[torch.argmax(obj_cost + top_5_value  * 0.05)] # obj_class를 얼마나 반영할지 
                                selected_obj_mask = mask_dino_masks[obj_max_idx] > 0

                                tgt_mask[u] += selected_obj_mask
                    
                        if sub_arg_min != None and self.do_qk_attn_loss:
                            if label == 80 or obj_max_idx == None:
                                tgt_qk_weight[sub_top_idx[sub_arg_min], sub_arg_min] = 1
                            else:
                                tgt_qk_weight[obj_max_idx, sub_arg_min] = 1
                                
                        psudo_label_table[sub_arg_min] = psudo_label_table[sub_arg_min] + 0.05

                # gradient 안흐르도록 끊음. 
                # tgt_self_sup_interaction_mask.append(tgt_mask.clip(0,1).detach())
                # tgt_self_sup_qk_attn_weight.append(tgt_qk_weight.detach())

                targets[b]['obj_masks'] = tgt_mask.clip(0,1).detach()
                if self.do_qk_attn_loss:
                    targets[b]['self_sup_qk_weight'] = tgt_qk_weight.detach()
                    targets[b]['self_sup_qk_mask'] = seg2hoi_human_features_mask.detach()
                if self.do_intersection_mask_loss:
                    targets[b]['intersection_masks'] = tgt_intersection_mask.clip(0,1).detach()
                
                tgt_mask = targets[b]['obj_masks']

                out_mask = out_mask[:, None]
                tgt_mask = tgt_mask[:, None]
                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(
                    1, self.num_points, 2, device=out_mask.device, dtype=tgt_mask.dtype
                )
                # get gt labels
                tgt_mask = point_sample(
                    tgt_mask,
                    point_coords.repeat(tgt_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                out_mask = point_sample(
                    out_mask,
                    point_coords.repeat(out_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                with autocast(enabled=False):
                    out_mask = out_mask.float()
                    tgt_mask = tgt_mask.float()
                    # If there's no annotations
                    if out_mask.shape[0] == 0 or tgt_mask.shape[0] == 0:
                        # Compute the focal loss between masks
                        cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
                        # Compute the dice loss betwen masks
                        cost_dice = batch_dice_loss(out_mask, tgt_mask)
                    else:
                        cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)
                        cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)


                if self.hungarian_matching_version == 1:
                    # FOR HICO
                    # print(cost_obj_class.shape, cost_bbox.shape, cost_giou.shape, cost_sub_bbox.shape,  cost_sub_giou.shape ,cost_mask.shape)
                    if self.do_vcoco:
                        C = (
                            self.cost_class * cost_obj_class
                            + self.cost_verb_class * cost_verb_class
                            + self.cost_box * cost_bbox
                            + self.cost_box / 2.0 * cost_sub_bbox
                            + self.cost_giou * cost_giou
                            + self.cost_giou / 2.0 * cost_sub_giou
                            + self.cost_dice * cost_dice
                            + self.cost_mask * cost_mask
                        )

                    if self.do_hico:
                        C = (
                            self.cost_class * cost_obj_class
                            + self.cost_verb_class * cost_verb_class
                            + self.cost_box * cost_bbox
                            + self.cost_giou * cost_giou
                            + self.cost_dice * cost_dice
                            + self.cost_mask * cost_mask
                        )
                        
                elif self.hungarian_matching_version == 2:
                    C = (
                        self.cost_class * cost_obj_class
                        + self.cost_verb_class * cost_verb_class
                        + self.cost_box * cost_sub_bbox_for_cost
                        + self.cost_giou * cost_sub_giou_for_cost
                        + self.cost_dice * cost_dice
                        + self.cost_mask * cost_mask
                    )

                # hungarian matching 
                # C = C.reshape(C.size(0), -1).cpu()
                # if not do_sub_bbox_pass:
                #     indices.append(linear_sum_assignment(C))
                # else:
                #     indices.append([torch.tensor([0]), torch.tensor([0])])
                
                if self.do_bidirectional_matching:
                    # print("do bidirectional matching ")
                    cost_sub_giou_for_bidirectional = -generalized_box_iou(
                        box_cxcywh_to_xyxy(out_obj_bbox), tgt_sub_bbox, out_sub_bbox=out_obj_bbox
                    )
                    cost_sub_bbox_for_bidirectional = torch.cdist(out_obj_bbox, tgt_sub_boxes, p=1)
                        
                    if not do_sub_bbox_pass:
                        cost_obj_giou_for_bidirectional = -generalized_box_iou(
                            box_cxcywh_to_xyxy(out_sub_bbox), tgt_obj_bbox, out_sub_bbox=out_sub_bbox
                        ) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                        cost_obj_bbox_for_bidirectional = torch.cdist(out_sub_bbox, tgt_obj_bbox, p=1) * (tgt_obj_boxes != 0).any(dim=1).unsqueeze(0)
                        
                        # print("bidrectional cost_obj_bbox :", cost_obj_bbox_for_bidirectional  )
                    C_bid = (
                        self.cost_class * cost_obj_class
                        + self.cost_verb_class * cost_verb_class
                        + self.cost_box  * cost_sub_bbox_for_bidirectional
                        + self.cost_giou * cost_sub_giou_for_bidirectional
                        + self.cost_box * cost_obj_bbox_for_bidirectional
                        + self.cost_giou * cost_obj_giou_for_bidirectional
                        + self.cost_dice * cost_dice
                        + self.cost_mask * cost_mask
                    )

                    # hungarian matching 
                    C = torch.cat([C,C_bid])
                # hungarian matching 
                C = C.reshape(C.size(0), -1).cpu()
                if not do_sub_bbox_pass:
                    indices.append(linear_sum_assignment(C))
                else:
                    indices.append([torch.tensor([0]), torch.tensor([0])])
                
                # c_size = cost_obj_class.size(0)
                # for idx1, i in enumerate(indices):
                #     # print(i[0])
                #     for idx2, j in enumerate(i[0]):
                #         # print(j)
                #         if j >= c_size:
                #             indices[idx1][0][idx2] -= c_size
                    
        if self.do_bidirectional_matching:

            indices_for_obj  = [[np.array([]), np.array([])] for i in range(len(indices))]
            indices_for_sub  = [[np.array([]), np.array([])] for i in range(len(indices))]

            c_size = len(cost_obj_class)
            for idx1, i in enumerate(indices):
                # print(i[0])
                for idx2, j in enumerate(i[0]):
                    # print(j)
                    if j < c_size:
                        # indices[idx1][0][idx2] -= c_size
                        # print(idx1, idx2)
                        if j >= 300:
                            indices_for_obj[idx1][0] = np.append(indices_for_obj[idx1][0], indices[idx1][0][idx2])
                            indices_for_obj[idx1][1] = np.append(indices_for_obj[idx1][1], indices[idx1][1][idx2])
                        else:
                            indices_for_obj[idx1][0] = np.append(indices_for_obj[idx1][0], indices[idx1][0][idx2])
                            indices_for_obj[idx1][1] = np.append(indices_for_obj[idx1][1], indices[idx1][1][idx2])
                    else:
                        if (j - c_size) >= 300:
                            indices_for_sub[idx1][0] = np.append(indices_for_sub[idx1][0], indices[idx1][0][idx2]-c_size)
                            indices_for_sub[idx1][1] = np.append(indices_for_sub[idx1][1], indices[idx1][1][idx2])
                        else:
                            indices_for_obj[idx1][0] = np.append(indices_for_obj[idx1][0], indices[idx1][0][idx2]-c_size)
                            indices_for_obj[idx1][1] = np.append(indices_for_obj[idx1][1], indices[idx1][1][idx2])
                        
            indices = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                for i, j in indices_for_obj
            ]

            indices_for_sub = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                for i, j in indices_for_sub
            ]
        else:
            indices = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
                for i, j in indices
            ]

        if self.do_bidirectional_matching:
            # print("Indicies : ",indices)
            # print("indices_for_sub : ",indices_for_sub)
            # print()
            return indices, indices_for_sub
        else:
            # print("Indicies : ",indices)

            return indices

    @torch.no_grad()
    def forward(self, outputs, targets, task="seg"):
        return self.memory_efficient_forward(outputs, targets, task)

    def __repr__(self, _repr_indent=4):
        head = "Matcher " + self.__class__.__name__
        body = [
            "cost_class: {}".format(self.cost_class),
            "cost_mask: {}".format(self.cost_mask),
            "cost_dice: {}".format(self.cost_dice),
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
