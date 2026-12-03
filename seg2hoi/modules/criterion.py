# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DINO https://github.com/IDEA-Research/DINO by Feng Li and Hao Zhang.
# ------------------------------------------------------------------------
"""
MaskFormer criterion.
"""
import logging

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)

from ..utils.misc import is_dist_avail_and_initialized, nested_tensor_from_tensor_list, accuracy
from seg2hoi.utils import box_ops


def sigmoid_focal_loss(inputs, targets, num_boxes, num_classes=80, alpha: float = 0.25, gamma: float = 2):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()[:,:,:num_classes]
    ce_loss = F.binary_cross_entropy_with_logits(inputs[:,:,:num_classes], targets, reduction="none")
    # ce_loss = ce_loss[:,:,:num_classes]
    
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes

    
def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_interactions: float,
    ):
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
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_interactions


dice_loss_jit = torch.jit.script(
    dice_loss
)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_interactions: float,
    ):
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
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_interactions


sigmoid_ce_loss_jit = torch.jit.script(
    sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class SetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, seg_num_classes, hoi_num_classes, matcher, weight_dict, eos_coef, losses,
                 num_points, oversample_ratio, importance_sample_ratio,dn="no",dn_losses=[], 
                 panoptic_on=False, semantic_ce_loss=False, do_obj_label_focal=False, do_self_sup_in_aux=False,
                 do_sub_cls_loss=False, do_bidirectional_matching=False, verb_focal_alpha=0.25,
                 hoi_interaction_align = False, human_idx = 0):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.seg_num_classes            = seg_num_classes
        self.hoi_num_classes            = hoi_num_classes
        self.matcher                    = matcher
        self.weight_dict                = weight_dict
        self.eos_coef                   = eos_coef
        self.losses                     = losses
        self.dn                         = dn
        self.dn_losses                  = dn_losses
        seg_empty_weight                = torch.ones(self.seg_num_classes + 1)
        seg_empty_weight[-1]            = self.eos_coef
        self.register_buffer("seg_empty_weight", seg_empty_weight)
        hoi_empty_weight = torch.ones(self.hoi_num_classes + 1)
        
        hoi_empty_weight[-2:]            = self.eos_coef
        self.register_buffer("hoi_empty_weight", hoi_empty_weight)
        # pointwise mask loss parameters
        self.num_points                 = num_points
        self.oversample_ratio           = oversample_ratio
        self.importance_sample_ratio    = importance_sample_ratio
        self.focal_alpha                = 0.25
        self.verb_focal_alpha           = verb_focal_alpha
        
        self.panoptic_on                = panoptic_on
        self.semantic_ce_loss           = semantic_ce_loss
        self.do_self_sup_in_aux         = do_self_sup_in_aux
        self.do_obj_label_focal         = do_obj_label_focal
        self.do_sub_cls_loss            = do_sub_cls_loss
        self.do_bidirectional_matching  = do_bidirectional_matching
        self.hoi_interaction_align      = hoi_interaction_align
        
        self.human_idx                  = human_idx
    def loss_labels_ce(self, outputs, targets, indices, num_masks, task, log=True, do_bidirect=False):
        """Classification loss (NLL)
        targets dicts must contain the key 'obj_labels' containing a tensor of dim [nb_target_boxes]
        """
        assert "pred_obj_logits" in outputs
        if indices is None or len(targets) == 0:
            loss_obj_ce = outputs['pred_obj_logits'].sum() * 0.0
            losses = {"loss_obj_ce": loss_obj_ce}
            return losses

        src_logits = outputs["pred_obj_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["obj_labels"][J] for t, (_, J) in zip(targets, indices)])
        if "seg" in task:
            target_classes = torch.full(src_logits.shape[:2], self.seg_num_classes, dtype=torch.int64, device=src_logits.device)
        elif "hoi" in task:
            target_classes = torch.full(src_logits.shape[:2], self.hoi_num_classes, dtype=torch.int64, device=src_logits.device)

        target_classes[idx] = target_classes_o

        loss_obj_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {"loss_obj_ce": loss_obj_ce}

        if log:
            losses['obj_class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]

        return losses

    def loss_obj_labels(self, outputs, targets, indices, num_boxes, task="seg", log=True, do_bidirect=False):
        """Classification loss (Binary focal loss)
        targets dicts must contain the key 'obj_labels' containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_obj_logits' in outputs
        if indices is None or len(targets) == 0:
            loss_obj_ce = outputs['pred_obj_logits'].sum() * 0.0
            if self.hoi_interaction_align and self.do_sub_cls_loss:
                losses = {"loss_obj_ce": loss_obj_ce,
                          'loss_sub_ce': loss_obj_ce}
            else:
                losses = {"loss_obj_ce": loss_obj_ce}
            return losses
        
        src_logits = outputs['pred_obj_logits']    
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['obj_labels'][J] for t, (_, J) in zip(targets, indices)])
        # print("indices : ", indices)
        # print("loss_obj_lavels : ", idx)
        # print("target_classes_o : ", target_classes_o)

        if "seg" in task or "od" in task:
            target_classes = torch.full(src_logits.shape[:2], self.seg_num_classes, dtype=torch.int64, device=src_logits.device)
        elif "hoi" in task:
            target_classes = torch.full(src_logits.shape[:2], self.hoi_num_classes, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        if task == "seg" or task == "od":
            # +1 뭐지 ? -> background
            target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]+1], 
                                                dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
            # target_classes_onehot = target_classes_onehot[:,:,:-1]
            target_classes_onehot = target_classes_onehot[:,:,:self.seg_num_classes]
            loss_obj_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
            losses = {'loss_obj_ce': loss_obj_ce}

        if "hoi" in task:
            # print("indices : ", indices)
            if self.do_obj_label_focal:
                # print("hello")
                target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]], 
                                dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
                target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
                target_classes_onehot = target_classes_onehot[:,:,:self.hoi_num_classes]
                loss_obj_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, num_classes=self.hoi_num_classes) # * src_logits.shape[1]   
            else:
                # print("src logits min max : ", torch.min(src_logits), torch.max(src_logits))
                loss_obj_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.hoi_empty_weight)
            
            # v6 이후 
            if self.hoi_interaction_align and self.do_sub_cls_loss:
                sub_src_logits = outputs['pred_sub_logits']
                # print(-(sub_src_logits[idx].softmax(-1)[:,0].log()))
                # sub_cls_loss = torch.mean(-(sub_src_logits[idx].softmax(-1)[:,0].log()))
                batch_size, num_elements, _ = sub_src_logits.shape
                all_indices = torch.cartesian_prod(torch.arange(batch_size), torch.arange(num_elements))
                exclude_indices_flat = torch.stack(idx, dim=1)
                # 나머지 인덱스를 계산
                mask = torch.ones(len(all_indices), dtype=torch.bool)
                mask[(all_indices[:, None] == exclude_indices_flat).all(-1).any(-1)] = False
                no_match_idx = all_indices[mask]

                sub_cls_loss = -torch.mean(((sub_src_logits[idx].sigmoid()[:,0] + 1e-4).log()))
                sub_cls_loss = sub_cls_loss + (-torch.mean(((1 - sub_src_logits[no_match_idx[:,0], no_match_idx[:,1]].sigmoid()[:,0] + 1e-4).log())))/2

                # print("sub_cls_loss", sub_cls_loss)
                # print("loss_obj_ce : ", loss_obj_ce)
                losses = {'loss_obj_ce': loss_obj_ce ,
                          'loss_sub_ce': sub_cls_loss}
            else:
                losses = {'loss_obj_ce': loss_obj_ce}

        if log:
            losses['obj_class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]

        return losses

    @torch.no_grad()
    def loss_obj_cardinality(self, outputs, targets, indices, num_interactions, task, do_bidirect=False):
        pred_logits = outputs['pred_obj_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v['obj_labels']) for v in targets], device=device)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'obj_cardinality_error': card_err}
        return losses

    def loss_obj_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_obj_boxes' in outputs
        if indices is None or len(targets) == 0:
            loss = outputs['pred_obj_boxes'].sum() * 0.0
            losses = {"loss_obj_bbox": loss, "loss_obj_giou": loss}
            return losses
        
        idx = self._get_src_permutation_idx(indices)
        src_obj_boxes = outputs['pred_obj_boxes'][idx]
        target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
        losses = {}

        losses['loss_obj_bbox'] = loss_obj_bbox.sum() / num_boxes

        loss_obj_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_obj_boxes),
            box_ops.box_cxcywh_to_xyxy(target_obj_boxes)))
        losses['loss_obj_giou'] = loss_obj_giou.sum() / num_boxes

        return losses

    def loss_sub_obj_boxes(self, outputs, targets, indices, num_interactions, task="seg", do_bidirect=False):
        if task == "seg" or task == "od":
            assert 'pred_obj_boxes' in outputs
            if indices is None or len(targets) == 0:
                loss = outputs['pred_obj_boxes'].sum() * 0.0
                losses = {"loss_obj_bbox": loss, "loss_obj_giou": loss}
                return losses
            
            idx = self._get_src_permutation_idx(indices)
            src_obj_boxes = outputs['pred_obj_boxes'][idx]
            target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            
            loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
            losses = {}
            losses['loss_obj_bbox'] = loss_obj_bbox.sum() / num_interactions
            loss_obj_giou = 1 - torch.diag(box_ops.generalized_box_iou(
                box_ops.box_cxcywh_to_xyxy(src_obj_boxes),
                box_ops.box_cxcywh_to_xyxy(target_obj_boxes)))
            losses['loss_obj_giou'] = loss_obj_giou.sum() / num_interactions

        if "hoi" in task:
            assert 'pred_sub_boxes' in outputs and 'pred_obj_boxes' in outputs
            if indices is None or len(targets) == 0:
                loss = outputs['pred_obj_boxes'].sum() * 0.0
                losses = {"loss_sub_bbox":loss, 
                          "loss_obj_bbox": loss, 
                          "loss_sub_giou":loss, 
                          "loss_obj_giou": loss}
                return losses
            
            # target_sub_bbox_pass = torch.cat([t['sub_bbox_pass'] for t, (_, i) in zip(targets, indices)], dim=0)
            # sub_bbox_pass = target_sub_bbox_pass.sum()
            # # print("Pass ? :", sub_bbox_pass)
            # if int(sub_bbox_pass):
            #     loss = outputs['pred_obj_boxes'].sum() * 0.0
            #     losses = {"loss_sub_bbox":loss, 
            #               "loss_obj_bbox": loss, 
            #               "loss_sub_giou":loss, 
            #               "loss_obj_giou": loss}
            #     return losses
            
            idx = self._get_src_permutation_idx(indices)
            if do_bidirect:
                # 변수 명은 이렇지만, human -> obj 학습하는 과정 
                # 즉, query에 따라 sub_bbox를 prediction하게 되는게 아니라, interaction_bbox가 되버리는 거임.
                # print("sub to obj ")
                src_sub_boxes = outputs['pred_obj_boxes'][idx] 
                src_obj_boxes = outputs['pred_sub_boxes'][idx]
                target_sub_boxes = torch.cat([t['sub_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
                target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
                
            else:
                # 기존 방식대로, obj -> human 학습하는 과정 
                # print(" obj to sub ")
                src_sub_boxes = outputs['pred_sub_boxes'][idx]
                src_obj_boxes = outputs['pred_obj_boxes'][idx]
                target_sub_boxes = torch.cat([t['sub_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
                target_obj_boxes = torch.cat([t['obj_boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)


            
            exist_obj_boxes = (target_obj_boxes != 0).any(dim=1)

            losses = {}
            if src_sub_boxes.shape[0] == 0:
                losses['loss_sub_bbox'] = src_sub_boxes.sum()
                losses['loss_obj_bbox'] = src_obj_boxes.sum()
                losses['loss_sub_giou'] = src_sub_boxes.sum()
                losses['loss_obj_giou'] = src_obj_boxes.sum()
            else:
                loss_sub_bbox = F.l1_loss(src_sub_boxes, target_sub_boxes, reduction='none')
                loss_obj_bbox = F.l1_loss(src_obj_boxes, target_obj_boxes, reduction='none')
                losses['loss_sub_bbox'] = loss_sub_bbox.sum() / num_interactions  if num_interactions > 0 else loss_sub_bbox.sum()
                losses['loss_obj_bbox'] = (loss_obj_bbox * exist_obj_boxes.unsqueeze(1)).sum() / (exist_obj_boxes.sum() + 1e-4)
                loss_sub_giou = 1 - torch.diag(box_ops.generalized_box_iou(box_ops.box_cxcywh_to_xyxy(src_sub_boxes),
                                                                box_ops.box_cxcywh_to_xyxy(target_sub_boxes)))
                loss_obj_giou = 1 - torch.diag(box_ops.generalized_box_iou(box_ops.box_cxcywh_to_xyxy(src_obj_boxes),
                                                                box_ops.box_cxcywh_to_xyxy(target_obj_boxes)))
                # losses['loss_sub_giou'] = loss_sub_giou.sum() / num_interactions
                losses['loss_sub_giou'] = loss_sub_giou.sum() / num_interactions if num_interactions > 0 else loss_sub_giou.sum()
                losses['loss_obj_giou'] = (loss_obj_giou * exist_obj_boxes).sum() / (exist_obj_boxes.sum() + 1e-4)
                
        return losses

    def loss_boxes_panoptic(self, outputs, targets, indices, num_boxes, do_bidirect=False):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_obj_boxes' in outputs
        if indices is None or len(targets) == 0:
            loss = outputs['pred_obj_boxes'].sum() * 0.0
            losses = {"loss_obj_bbox": loss, "loss_obj_giou": loss}
            return losses
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_obj_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_labels = torch.cat([t['labels'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        isthing=target_labels<80
        target_boxes=target_boxes[isthing]
        src_boxes=src_boxes[isthing]

        loss_obj_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        losses = {}
        losses['loss_obj_bbox'] = loss_obj_bbox.sum() / num_boxes

        loss_obj_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_obj_giou'] = loss_obj_giou.sum() / num_boxes

        return losses

    def loss_masks(self, outputs, targets, indices, num_masks, task, do_bidirect=False):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "obj_masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        # print("loss mask task : ", task )
        
        assert "pred_obj_masks" in outputs
        if indices is None or len(targets) == 0:
            print("indices : ", indices, "targets", targets)
            loss = outputs['pred_obj_masks'].sum() * 0.0
            losses = {"loss_mask": loss, "loss_dice": loss}
            return losses
        
        if outputs["pred_obj_masks"] is None or task == "hoi" or task =='od':
            # loss = torch.as_tensor(0.).to(outputs['pred_obj_logits'])
            loss = None
            losses = {"loss_mask": loss, "loss_dice": loss}
            return losses

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_obj_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["obj_masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)
        
        # -60 ~ +20 
        # print("point logits min max : ", torch.min(point_logits), torch.max(point_logits))
        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses


    def loss_intersection_masks(self, outputs, targets, indices, num_masks, task, do_bidirect=False):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "obj_masks" containing a tensor of dim [nb_target_boxes, h, w]
        """        
        assert "pred_intersection_masks" in outputs
        if indices is None or len(targets) == 0:
            loss = outputs['pred_intersection_masks'].sum() * 0.0
            losses = {"loss_intersection_mask": loss, "loss_intersection_dice": loss}
            return losses
        
        if outputs["pred_intersection_masks"] is None or task == "hoi":
            # loss = torch.as_tensor(0.).to(outputs['pred_obj_logits'])
            loss = None
            losses = {"loss_intersection_mask": loss, "loss_intersection_dice": loss}
            return losses


        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_intersection_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["intersection_masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_intersection_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_intersection_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses
    
    def loss_qk_attn_weights(self, outputs, targets,  indices, num_interactions, task, do_bidirect=False):
        if 'self_sup' in task:
            assert 'pred_qk_weights' in outputs
            assert 'self_sup_qk_weight' in targets[0]
            outputs_without_aux_ = outputs['pred_qk_weights'].view(-1,outputs['pred_qk_weights'].shape[-1])
            target_self_sup_qk_weight = torch.cat([t['self_sup_qk_weight'] for t in targets],0 ).to(outputs['pred_obj_logits'])
            target_self_sup_qk_weight_mask = torch.cat([t['self_sup_qk_mask'] for t in targets],0 ).to(outputs['pred_obj_logits'])
            
            # loss_qk_weight = torch.sum((outputs_without_aux_ - target_self_sup_qk_weight)**2)
            
            # loss_qk_weight = F.mse_loss(outputs_without_aux_, target_self_sup_qk_weight)
            
            ce_idx = torch.where((target_self_sup_qk_weight*target_self_sup_qk_weight_mask) != 0)
            loss_qk_weight = -torch.log(outputs_without_aux_[ce_idx[0], ce_idx[1]] + 1e-5) 
            loss_qk_weight = loss_qk_weight.mean()
            losses = {"loss_qk_weight" : loss_qk_weight}
            
        else:
            loss = None 
            losses = {"loss_qk_weight" : loss}
        return losses 
    
    def loss_sub_cls(self, outputs, targets, indices, num_interactions, task, do_bidirect=False):
        if 'self_sup' in task:
            assert 'pred_sub_cls' in outputs 
            assert 'sub_cls' in targets[0]
            
            idx = self._get_src_permutation_idx(indices)

            src_sub_cls = outputs['pred_sub_cls'][idx]
            src_sub_cls = torch.where(src_sub_cls > 0.5, src_sub_cls - 1e-6, src_sub_cls + 1e-6)
            
            target_sub_cls = torch.cat([t['sub_cls'][i] for t, (_, i) in zip(targets, indices)], dim=0)

            loss = F.cross_entropy(src_sub_cls, torch.argmax(target_sub_cls, dim=1))
            # loss = self._neg_loss(src_sub_cls, target_sub_cls)

            losses = {"loss_sub_cls" : loss}
        else:
            loss = None
            losses = {"loss_sub_cls" : loss}
        return losses 
        
    def loss_verb_labels(self, outputs, targets, indices, num_interactions, task, do_bidirect=False):
        assert 'pred_verb_logits' in outputs
        if indices is None or len(targets) == 0:
            loss = outputs['pred_verb_logits'].sum() * 0.0
            losses = {"loss_verb_ce": loss}
            return losses
        if outputs['pred_verb_logits'] is None:
            # loss = torch.as_tensor(0.).to(outputs['pred_obj_logits'])
            loss = None
            losses = {"loss_verb_ce": loss}
            return losses
        
        src_logits = outputs['pred_verb_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['verb_labels'][J] for t, (_, J) in zip(targets, indices)]).to(outputs['pred_obj_logits'])
        target_classes = torch.zeros_like(src_logits)

        target_classes[idx] = target_classes_o # .to(torch.float16)

        src_logits = src_logits.sigmoid() + 1e-4 # prob 
        
        # print("$$#$#$#$ src logits min max : ", torch.min(src_logits), torch.max(src_logits))
        
        # loss_verb_ce = self._neg_loss(src_logits, target_classes, weights=None, alpha=self.verb_focal_alpha, gamma = .1)
        loss_verb_ce = self._neg_loss(src_logits, target_classes, weights=None, alpha=self.verb_focal_alpha)
        losses = {'loss_verb_ce': loss_verb_ce}
        return losses

    def _neg_loss(self, pred, gt, weights=None, alpha=0.25, gamma=2):
        ''' Modified focal loss. Exactly the same as CornerNet.
          Runs faster and costs a little bit more memory
        '''
        pos_inds = gt.eq(1).float()
        neg_inds = gt.lt(1).float()

        loss = 0

        pos_loss = alpha * torch.log(pred + 1e-8) * torch.pow(1 - pred, gamma) * pos_inds
        if weights is not None:
            pos_loss = pos_loss * weights[:-1]

        neg_loss = (1 - alpha) * torch.log(1 - pred + 1e-8) * torch.pow(pred, gamma) * neg_inds

        num_pos = pos_inds.float().sum()
        pos_loss = pos_loss.sum()
        neg_loss = neg_loss.sum()
        # neg_loss = neg_loss.sum() / 2 
        # neg_loss = neg_loss.mean()

        if num_pos == 0:
            loss = loss - neg_loss
        else:
            loss = loss - (pos_loss + neg_loss) / num_pos
        return loss

    def prep_for_dn(self,mask_dict):
        output_known_lbs_bboxes = mask_dict['output_known_lbs_bboxes']

        known_indice = mask_dict['known_indice']
        scalar,pad_size=mask_dict['scalar'],mask_dict['pad_size']
        assert pad_size % scalar==0
        single_pad=pad_size//scalar

        num_tgt = known_indice.numel()
        return output_known_lbs_bboxes,num_tgt,single_pad,scalar

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_interactions, task="seg", do_bidirect = False):
        loss_map = {
            'obj_labels': self.loss_labels_ce if self.semantic_ce_loss else self.loss_obj_labels,
            'obj_masks': self.loss_masks,
            'obj_boxes': self.loss_boxes_panoptic if self.panoptic_on else self.loss_sub_obj_boxes,
            'verb_labels': self.loss_verb_labels,
            'qk_weights' : self.loss_qk_attn_weights,
            'intersection_masks': self.loss_intersection_masks,
            'sub_cls' : self.loss_sub_cls,
            'obj_cardinality': self.loss_obj_cardinality,
        }
        # if self.do_sub_cls_loss:
        #     # loss_map['obj_bo']
        #     pass 
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_interactions, task, do_bidirect= do_bidirect)

    def forward(self, outputs, targets, mask_dict=None, task="seg"):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # # Retrieve the matching between the outputs of the last layer and the targets
        # if self.dn is not "no" and mask_dict is not None:
        #     output_known_lbs_bboxes,num_tgt,single_pad,scalar = self.prep_for_dn(mask_dict)
        #     exc_idx = []
        #     for i in range(len(targets)):
        #         if len(targets[i]['obj_labels']) > 0:
        #             t = torch.arange(0, len(targets[i]['obj_labels'])).long().cuda()
        #             t = t.unsqueeze(0).repeat(scalar, 1)
        #             tgt_idx = t.flatten()
        #             output_idx = (torch.tensor(range(scalar)) * single_pad).long().cuda().unsqueeze(1) + t
        #             output_idx = output_idx.flatten()
        #         else:
        #             output_idx = tgt_idx = torch.tensor([]).long().cuda()
        #         exc_idx.append((output_idx, tgt_idx))
        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_interactions = sum(len(t['obj_labels']) for t in targets)
        num_interactions = torch.as_tensor(
            [num_interactions], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_interactions)
        num_interactions = torch.clamp(num_interactions / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        
        if self.do_bidirectional_matching:
            indices, indicies_for_sub = self.matcher(outputs_without_aux, targets, task)
        else:
            indices = self.matcher(outputs_without_aux, targets, task)
            
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_interactions, task=task))
        if self.do_bidirectional_matching:
            for loss in self.losses:
                l_dict = self.get_loss(loss, outputs, targets, indicies_for_sub, num_interactions, task=task, do_bidirect=True)
                l_dict = {k + f"_bidirec": v for k, v in l_dict.items()}
                losses.update(l_dict)

        # if self.dn != "no" and mask_dict is not None:
        #     l_dict={}
        #     for loss in self.dn_losses:
        #         l_dict.update(self.get_loss(loss, output_known_lbs_bboxes, targets, exc_idx, num_interactions*scalar))
        #     l_dict = {k + f'_dn': v for k, v in l_dict.items()}
        #     losses.update(l_dict)
        # elif self.dn != "no":
        #     l_dict = dict()
        #     l_dict['loss_bbox_dn'] = torch.as_tensor(0.).to('cuda')
        #     l_dict['loss_giou_dn'] = torch.as_tensor(0.).to('cuda')
        #     l_dict['loss_ce_dn'] = torch.as_tensor(0.).to('cuda')
        #     if self.dn == "seg":
        #         l_dict['loss_mask_dn'] = torch.as_tensor(0.).to('cuda')
        #         l_dict['loss_dice_dn'] = torch.as_tensor(0.).to('cuda')
        #     losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                
                # Self_sup manner
                if 'self_sup' in task:
                    aux_outputs['self_sup_buffer'] = outputs['self_sup_buffer']
                
                if not self.do_self_sup_in_aux:
                    task = task.split('_self_sup')[0]
                    
                if self.do_bidirectional_matching:
                    indices, indicies_for_sub = self.matcher(aux_outputs, targets, task)
                else:
                    indices = self.matcher(aux_outputs, targets, task)
                    
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_interactions, task=task)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

                if self.do_bidirectional_matching:
                    for loss in self.losses:
                        l_dict = self.get_loss(loss, aux_outputs, targets, indicies_for_sub, num_interactions, task=task, do_bidirect=True)
                        l_dict = {k + f"_{i}_bidirec": v for k, v in l_dict.items()}
                        losses.update(l_dict)

        # interm_outputs loss
        if 'interm_outputs' in outputs:
            interm_outputs = outputs['interm_outputs']
            if self.do_bidirectional_matching:
                indices, indicies_for_sub = self.matcher(interm_outputs, targets, task)
            else:
                indices = self.matcher(interm_outputs, targets, task)
                
            for loss in self.losses:
                l_dict = self.get_loss(loss, interm_outputs, targets, indices, num_interactions, task=task)
                l_dict = {k + f'_interm': v for k, v in l_dict.items()}
                losses.update(l_dict)
            
            if self.do_bidirectional_matching:
                for loss in self.losses:
                    l_dict = self.get_loss(loss, interm_outputs, targets, indicies_for_sub, num_interactions, task=task , do_bidirect=True)
                    l_dict = {k + f"_interm_bidirec": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # print("how about losses ? " ,losses)
        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "seg_num_classes: {}".format(self.seg_num_classes),
            "hoi_num_classes: {}".format(self.hoi_num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
