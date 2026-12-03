import fvcore.nn.weight_init as weight_init
import torch
import math
from torch import nn
from torch.nn import functional as F

from detectron2.layers import Conv2d
from detectron2.utils.registry import Registry
from detectron2.structures import BitMasks
from timm.models.layers import trunc_normal_

from seg2hoi.body.decoder.registry import register_decoder
from seg2hoi.body.decoder.utils.dino_decoder_v2 import TransformerDecoder, DeformableTransformerDecoderLayer
from seg2hoi.body.decoder.utils.mask2former_transformer_decoder import SelfAttentionLayer, CrossAttentionLayer, FFNLayer
from seg2hoi.body.decoder.utils.position_encoding import PositionEmbeddingSine
from seg2hoi.body.decoder.utils import MLP, gen_encoder_output_proposals, inverse_sigmoid
from seg2hoi.utils import box_ops
from seg2hoi.utils import configurable

import copy , os 
import numpy as np 

class Seg2HOIDecoderV21_1_4_renew_output_align(nn.Module):
    @configurable
    def __init__(
            self,
            in_channels,
            mask_classification=True,
            *,
            num_classes: int,
            hidden_dim: int,
            num_queries: int,
            nheads: int,
            dim_feedforward: int,
            dec_layers: int,
            dec_layers_interaction: int,
            mask_dim: int,
            enforce_input_project: bool,
            two_stage: bool,
            hoi_two_stage: bool,
            dn: str,
            hoi_dn: str,
            hoi_obj_proposal_num: int,
            hoi_sub_proposal_num: int,
            human_idx: int,
            noise_scale:float,
            dn_num:int,
            hoi_dn_num:int,
            initialize_box_type:bool,
            initial_pred:bool,
            hoi_initial_pred:bool, 
            learn_tgt: bool,
            total_num_feature_levels: int = 4,
            dropout: float = 0.0,
            activation: str = 'relu',
            nhead: int = 8,
            dec_n_points: int = 4,
            return_intermediate_dec: bool = True,
            query_dim: int = 4,
            dec_layer_share: bool = False,
            semantic_ce_loss: bool = False,
            num_obj_classes:int = 80,
            num_hoi_obj_classes:int = 81,
            num_verb_classes:int = 29,
            use_attn_mask: bool = False,
            no_obj:bool = False,
            verb_mlp:bool = False, 
            use_self_attn:bool = True, 
            multiple_human_query:bool = False, 
            num_multiple_human_query:int = 1,
            use_skip_connection_with_obj_cls:bool = False, 
            do_sub_bbox_loss:bool = True, 
            drop_rate = 0.0, 
            do_intersection_mask_loss:bool = False,
            feature_cat:bool = False, 
            backbone_name:str = 'resnet',
    ):
        """
        NOTE: this interface is experimental.
        Args:
            in_channels: channels of the input features
            mask_classification: whether to add mask classifier or not
            num_classes: number of classes
            hidden_dim: Transformer feature dimension
            num_queries: number of queries
            nheads: number of heads
            dim_feedforward: feature dimension in feedforward network
            enc_layers: number of Transformer encoder layers
            dec_layers: number of Transformer decoder layers
            pre_norm: whether to use pre-LayerNorm or not
            mask_dim: mask feature dimension
            enforce_input_project: add input project 1x1 conv even if input
                channels and hidden dim is identical
            d_model: transformer dimension
            dropout: dropout rate
            activation: activation function
            nhead: num heads in multi-head attention
            dec_n_points: number of sampling points in decoder
            return_intermediate_dec: return the intermediate results of decoder
            query_dim: 4 -> (x, y, w, h)
            dec_layer_share: whether to share each decoder layer
            semantic_ce_loss: use ce loss for semantic segmentation
        """
        super().__init__()
        assert mask_classification, "Only support mask classification model"
        self.mask_classification    = mask_classification
        self.num_feature_levels     = total_num_feature_levels
        self.initial_pred           = initial_pred
        self.hoi_initial_pred       = hoi_initial_pred

        # define Transformer decoder here
        self.dn                     = dn
        self.hoi_dn                 = hoi_dn
        self.learn_tgt              = learn_tgt
        self.noise_scale            = noise_scale
        self.dn_num                 = dn_num
        self.hoi_dn_num             = hoi_dn_num
        self.hoi_obj_proposal_num   = hoi_obj_proposal_num
        self.hoi_sub_proposal_num   = hoi_sub_proposal_num
        self.human_idx              = human_idx
        self.num_heads              = nheads
        self.num_layers             = dec_layers
        self.two_stage              =two_stage
        self.hoi_two_stage          =hoi_two_stage
        self.initialize_box_type    = initialize_box_type
        self.total_num_feature_levels   = total_num_feature_levels

        # positional encoding
        N_steps                     = hidden_dim // 2
        self.pe_layer               = PositionEmbeddingSine(N_steps, normalize=True)
        
        # output head parameter
        self.seg_num_classes                    = num_classes # V5 added 
        self.use_attn_mask                      = use_attn_mask
        self.num_classes                        = num_classes
        self.use_self_attn                      = use_self_attn
        self.do_multiple_human_query            = multiple_human_query
        self.num_multiple_human_query           = num_multiple_human_query
        self.use_skip_connection_with_obj_cls   = use_skip_connection_with_obj_cls
        self.do_sub_bbox_loss                   = do_sub_bbox_loss
        self.do_intersection_mask_loss          = do_intersection_mask_loss
        self.backbone_name                      = backbone_name
        self.feature_cat                        = feature_cat 
        
        # define Transformer decoder here
        self.num_queries            = num_queries
        self.semantic_ce_loss       = semantic_ce_loss
        if not two_stage or self.learn_tgt:
            self.query_feat         = nn.Embedding(num_queries, hidden_dim)
        if not two_stage and initialize_box_type == 'no':
            self.query_embed        = nn.Embedding(num_queries, 4)
        if two_stage:
            self.enc_output         = nn.Linear(hidden_dim, hidden_dim)
            self.enc_output_norm    = nn.LayerNorm(hidden_dim)

        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())

        # output FFNs
        assert self.mask_classification, "why not class embedding?"

        # v4 added - no_obj
        self.no_obj = no_obj 
        if self.mask_classification:
            if self.semantic_ce_loss:
                self.class_embed = nn.Linear(hidden_dim, num_obj_classes+1)
            else:
                if self.no_obj:
                    self.class_embed = nn.Linear(hidden_dim, num_obj_classes)
                else:
                    self.class_embed = nn.Linear(hidden_dim, num_obj_classes+1)

        if self.no_obj:
            self.no_obj_class_embed = nn.Linear(hidden_dim, 1)
            nn.init.constant_(self.no_obj_class_embed.weight[-1].data, 0)
            nn.init.constant_(self.no_obj_class_embed.bias[-1].data, 0)
        # v4 end 
            
        self.label_enc=nn.Embedding(num_obj_classes,hidden_dim)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

        self.decoder_norm = decoder_norm = nn.LayerNorm(hidden_dim)
        decoder_layer = DeformableTransformerDecoderLayer(hidden_dim, 
                                                          dim_feedforward,
                                                          dropout, 
                                                          activation,
                                                          self.num_feature_levels, 
                                                          nhead, 
                                                          dec_n_points)
        self.decoder = TransformerDecoder(decoder_layer, 
                                          self.num_layers, 
                                          decoder_norm,
                                          return_intermediate=return_intermediate_dec,
                                          d_model=hidden_dim, 
                                          query_dim=query_dim,
                                          num_feature_levels=self.num_feature_levels,
                                          dec_layer_share=dec_layer_share,
                                          )

        self.hidden_dim = hidden_dim
        self.transformer_self_attention_obj_layers = nn.ModuleList()
        self.transformer_self_attention_sub_layers = nn.ModuleList()
        self.transformer_cross_attention_obj_feature_layers = nn.ModuleList()
        self.transformer_cross_attention_sub_feature_layers = nn.ModuleList()
        self.transformer_cross_attention_backbone_feature_obj_layers = nn.ModuleList()
        self.transformer_cross_attention_backbone_feature_sub_layers = nn.ModuleList()
        self.transformer_ffn_obj_layers = nn.ModuleList()
        self.transformer_ffn_sub_layers = nn.ModuleList()
        self.num_layers_interaction = dec_layers_interaction
        
        drop_rate_ = np.linspace(0, drop_rate, self.num_layers_interaction)
        for _ in range(self.num_layers_interaction):
            self.transformer_self_attention_obj_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                )
            )
            self.transformer_self_attention_sub_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                )
            )
            # obj2sub feature cross attn
            self.transformer_cross_attention_obj_feature_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                    return_attn_weight=True, 
                )
            )
            
            # sub2obj feature cross attn
            self.transformer_cross_attention_sub_feature_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                    return_attn_weight=True, 
                )
            )
            
            
            # global backbone feature cross attn
            self.transformer_cross_attention_backbone_feature_obj_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                    return_attn_weight=False, 

                )
            )
            # global backbone feature cross attn
            self.transformer_cross_attention_backbone_feature_sub_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                    return_attn_weight=False, 
                )
            )
            self.transformer_ffn_obj_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                )
            )        
            self.transformer_ffn_sub_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=drop_rate_[_],
                    normalize_before=True,
                )
            )        
            
        self.inter_query_feat = nn.Embedding(num_queries, hidden_dim) # hoi decoder 용 learnable query embed layer
        self.inter_query_embed = nn.Embedding(num_queries, hidden_dim) # hoi decoder 용 learnable query embed layer

        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())

        # For classification -> MLP로 변경 해도 좋겠음 TODO 
        self.cat_verb_class_embed = nn.Linear(2*hidden_dim, hidden_dim)
        if not verb_mlp:
            self.verb_class_embed = nn.Linear(hidden_dim, num_verb_classes) # 최초
            prior_prob = 0.01
            bias_value = -math.log((1 - prior_prob) / prior_prob)
            self.verb_class_embed.bias.data = torch.ones(num_verb_classes) * bias_value
        else:
            self.verb_class_embed = MLP(hidden_dim, hidden_dim, num_verb_classes, 2)  # 2/18 ~
            prior_prob = 0.01
            bias_value = -math.log((1 - prior_prob) / prior_prob)
            self.verb_class_embed.layers[-1].bias.data = torch.ones(num_verb_classes) * bias_value
        
        # For Object Detection
        self._bbox_embed = _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data[2:], -2.0)

   
        box_embed_layerlist = [_bbox_embed for i in range(self.num_layers)]  # share box prediction each layer
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.decoder.bbox_embed = self.bbox_embed
        # self.decoder.bbox_embed = None
        
        # V5 revised # v4까지는 mlp module_list로써 layer 개수만큼 있었는데 
        self.obj2sub_bbox_embed = obj2sub_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(obj2sub_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(obj2sub_bbox_embed.layers[-1].bias.data, 0)
        nn.init.constant_(obj2sub_bbox_embed.layers[-1].bias.data[2:], -2.0)        
        self.sub2obj_bbox_embed = sub2obj_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(sub2obj_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(sub2obj_bbox_embed.layers[-1].bias.data, 0)
        nn.init.constant_(sub2obj_bbox_embed.layers[-1].bias.data[2:], -2.0)       
        
        # V6 
        self.relation_proj = nn.Linear(self.hidden_dim, self.hidden_dim)        
        # self.obj_interaction_class_embed = nn.Linear(hidden_dim, num_hoi_obj_classes + 1) # # 최초
        self.self_obj_interaction_class_embed = MLP(hidden_dim * 2 , hidden_dim, num_hoi_obj_classes + 1, 2) # 2/18~
        self.self_sub_interaction_class_embed = MLP(hidden_dim * 2 , hidden_dim, num_hoi_obj_classes + 1, 2) # 2/18~
        self.obj_interaction_class_embed = nn.Linear(hidden_dim, num_hoi_obj_classes + 1) # 2/18~
        self.sub_interaction_class_embed = nn.Linear(hidden_dim, num_hoi_obj_classes + 1) # 2/18~
        self.relation_mask_embed = MLP(hidden_dim*2, hidden_dim, mask_dim, 3)
        self.intersection_mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        
        self.multiple_human_query = nn.Embedding(self.num_multiple_human_query, hidden_dim)
        self.hoi_decoder_norm = nn.LayerNorm(hidden_dim)
        self.hoi_bbox_decoder_norm = nn.LayerNorm(hidden_dim)
        self.hoi_verb_decoder_norm = nn.LayerNorm(hidden_dim)       
        self.hoi_residual_decoder_norm = nn.LayerNorm(hidden_dim)       

        self.hoi_box_pos_emb_layer = torch.nn.Linear(hidden_dim * 2, hidden_dim)
        self.ref_anchor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
        self.c_pe_norm = nn.LayerNorm(hidden_dim)
        # self.box_pe_norm = nn.LayerNorm(hidden_dim)
        self.epsilon = 1e-7
        self.drop_rate = drop_rate
        
        # torch.autograd.set_detect_anomaly(True)
        
    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification

        back_cfg = cfg['MODEL']['BACKBONE']
        enc_cfg = cfg['MODEL']['ENCODER']
        dec_cfg = cfg['MODEL']['DECODER']

        ret["num_classes"] = enc_cfg['NUM_CLASSES']
        ret["hidden_dim"] = dec_cfg['HIDDEN_DIM']
        ret["num_queries"] = dec_cfg['NUM_OBJECT_QUERIES']

        # Transformer parameters:
        ret["nheads"] = dec_cfg['NHEADS']
        ret["dim_feedforward"] = dec_cfg['DIM_FEEDFORWARD']
        ret["dec_layers"] = dec_cfg['DEC_LAYERS']
        ret["dec_layers_interaction"] = dec_cfg['DEC_LAYERS_INTERACTION']
        ret["enforce_input_project"] = dec_cfg['ENFORCE_INPUT_PROJ']
        ret["mask_dim"] = enc_cfg['MASK_DIM']
        ret["two_stage"] = dec_cfg['TWO_STAGE']
        ret["hoi_two_stage"] = dec_cfg['HOI_TWO_STAGE']
        ret["initialize_box_type"] = dec_cfg['INITIALIZE_BOX_TYPE']  # ['no', 'bitmask', 'mask2box']
        ret["dn"]=dec_cfg['DN']
        ret["hoi_dn"]=dec_cfg['HOI_DN']
        ret["noise_scale"]=dec_cfg['DN_NOISE_SCALE']
        ret["dn_num"]=dec_cfg['DN_NUM']
        ret["hoi_dn_num"]=dec_cfg['HOI_DN_NUM']
        ret["hoi_obj_proposal_num"]=dec_cfg['HOI_OBJ_PROPOSAL_NUM']
        ret["hoi_sub_proposal_num"]=dec_cfg['HOI_SUB_PROPOSAL_NUM']
        ret["human_idx"]=dec_cfg['HUMAN_IDX']
        ret["initial_pred"] = dec_cfg['INITIAL_PRED']
        ret["hoi_initial_pred"] = dec_cfg['HOI_INITIAL_PRED']
        ret["learn_tgt"] = dec_cfg['LEARN_TGT']
        ret["total_num_feature_levels"] = dec_cfg['TOTAL_NUM_FEATURE_LEVELS']
        ret["semantic_ce_loss"] = dec_cfg['TEST']['SEMANTIC_ON'] and dec_cfg['SEMANTIC_CE_LOSS'] and not dec_cfg['TEST']['PANOPTIC_ON']
        ret["num_obj_classes"] = dec_cfg["NUM_OBJECT_CLASSES"]
        ret["num_hoi_obj_classes"] = dec_cfg["NUM_HOI_OBJECT_CLASSES"]
        ret["num_verb_classes"] = dec_cfg["NUM_VERB_CLASSES"]
        ret["use_attn_mask"] = dec_cfg.get("USE_ATTN_MASK", True)
        ret["no_obj"] = dec_cfg.get("NO_OBJ", False)
        ret["verb_mlp"] = dec_cfg.get("VERB_MLP", False)
        ret["use_self_attn"] = dec_cfg.get("USE_SELF_ATTN", False)
        ret["multiple_human_query"] = dec_cfg.get("MULTIPLE_HUMAN_KEY", False)
        ret["num_multiple_human_query"] = dec_cfg.get("NUM_MULTIPLE_HUMAN_KEY", 1)
        ret["use_skip_connection_with_obj_cls"] = dec_cfg.get("USE_SKIP_CONNECTION_WITH_OBJ_CLS", False)
        ret["do_sub_bbox_loss"] = dec_cfg.get("DO_SUB_BBOX_LOSS", True)
        ret["drop_rate"] = dec_cfg.get("DROP_RATE", True)
        ret["do_intersection_mask_loss"] = dec_cfg.get("DO_INTERSECTION_MASK_LOSS", False)
        ret["feature_cat"] = dec_cfg.get("FEATURE_CAT", False)
        ret["backbone_name"] = back_cfg.get("NAME", 'resnet')
        
        return ret

    def prepare_for_dn(self, targets, tgt, refpoint_emb, batch_size):
        """
        modified from dn-detr. You can refer to dn-detr
        https://github.com/IDEA-Research/DN-DETR/blob/main/models/dn_dab_deformable_detr/dn_components.py
        for more details
            :param dn_args: scalar, noise_scale
            :param tgt: original tgt (content) in the matching part
            :param refpoint_emb: positional anchor queries in the matching part
            :param batch_size: bs
        """
        if self.training:
            scalar, noise_scale = self.dn_num,self.noise_scale
            device = 'cuda'
            for t in targets:
                if t['obj_labels'] is not None:
                    device = t['obj_labels'].device
                    break
            
                
            known = [(torch.ones_like(t['obj_labels'])).to(device) for t in targets]
            know_idx = [torch.nonzero(t) for t in known]
            known_num = [sum(k) for k in known]

            # use fix number of dn queries 
            if max(known_num)>0:
                scalar = scalar//(int(max(known_num)))
            else:
                scalar = 0
            if scalar == 0:
                input_query_label = None
                input_query_bbox = None
                attn_mask = None
                mask_dict = None
                return input_query_label, input_query_bbox, attn_mask, mask_dict

            # can be modified to selectively denosie some label or boxes; also known label prediction
            unmask_bbox = unmask_label = torch.cat(known)
            labels = torch.cat([t['obj_labels'] for t in targets])
            boxes = torch.cat([t['obj_boxes'] for t in targets])
            batch_idx = torch.cat([torch.full_like(t['obj_labels'].long(), i) for i, t in enumerate(targets)])
            # known
            known_indice = torch.nonzero(unmask_label + unmask_bbox)
            known_indice = known_indice.view(-1)

            # noise
            known_indice = known_indice.repeat(scalar, 1).view(-1)
            known_labels = labels.repeat(scalar, 1).view(-1)
            known_bid = batch_idx.repeat(scalar, 1).view(-1)
            known_bboxs = boxes.repeat(scalar, 1)
            known_labels_expaned = known_labels.clone()
            known_bbox_expand = known_bboxs.clone()

            # noise on the label
            if noise_scale > 0:
                p = torch.rand_like(known_labels_expaned.float())
                chosen_indice = torch.nonzero(p < (noise_scale * 0.5)).view(-1)  # half of bbox prob
                new_label = torch.randint_like(chosen_indice, 0, self.num_classes)  # randomly put a new one here
                known_labels_expaned.scatter_(0, chosen_indice, new_label)
            # noise on the bbox 
            if noise_scale > 0:
                diff = torch.zeros_like(known_bbox_expand)
                diff[:, :2] = known_bbox_expand[:, 2:] / 2
                diff[:, 2:] = known_bbox_expand[:, 2:]
                known_bbox_expand += torch.mul((torch.rand_like(known_bbox_expand) * 2 - 1.0),
                                               diff).to(known_bbox_expand.device) * noise_scale
                known_bbox_expand = known_bbox_expand.clamp(min=0.0, max=1.0)

            m = known_labels_expaned.long().to(known_bbox_expand.device)
            input_label_embed = self.label_enc(m)
            input_bbox_embed = inverse_sigmoid(known_bbox_expand)
            single_pad = int(max(known_num))
            pad_size = int(single_pad * scalar)

            padding_label = torch.zeros(pad_size, self.hidden_dim).to(known_bbox_expand.device)
            padding_bbox = torch.zeros(pad_size, 4).to(known_bbox_expand.device)

            if not refpoint_emb is None:
                input_query_label = torch.cat([padding_label, tgt], dim=0).repeat(batch_size, 1, 1)
                input_query_bbox = torch.cat([padding_bbox, refpoint_emb], dim=0).repeat(batch_size, 1, 1)
            else:
                input_query_label=padding_label.repeat(batch_size, 1, 1)
                input_query_bbox = padding_bbox.repeat(batch_size, 1, 1)

            # map
            map_known_indice = torch.tensor([]).to(device)
            if len(known_num):
                map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])  # [1,2, 1,2,3]
                map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(scalar)]).long()
            if len(known_bid):
                input_query_label[(known_bid.long(), map_known_indice)] = input_label_embed
                input_query_bbox[(known_bid.long(), map_known_indice)] = input_bbox_embed

            tgt_size = pad_size + self.num_queries
            attn_mask = torch.ones(tgt_size, tgt_size).to(device) < 0
            # match query cannot see the reconstruct
            attn_mask[pad_size:, :pad_size] = True
            # reconstruct cannot see each other
            for i in range(scalar):
                if i == 0:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                if i == scalar - 1:
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
                else:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
            mask_dict = {
                'known_indice': torch.as_tensor(known_indice).long(),
                'batch_idx': torch.as_tensor(batch_idx).long(),
                'map_known_indice': torch.as_tensor(map_known_indice).long(),
                'known_lbs_bboxes': (known_labels, known_bboxs),
                'know_idx': know_idx,
                'pad_size': pad_size,
                'scalar': scalar,
            }
        else:
            if not refpoint_emb is None:
                input_query_label = tgt.repeat(batch_size, 1, 1)
                input_query_bbox = refpoint_emb.repeat(batch_size, 1, 1)
            else:
                input_query_label=None
                input_query_bbox=None
            attn_mask = None
            mask_dict=None

        # 100*batch*256
        if not input_query_bbox is None:
            input_query_label = input_query_label
            input_query_bbox = input_query_bbox

        return input_query_label,input_query_bbox,attn_mask,mask_dict

    def dn_post_process(self,outputs_class,outputs_coord,mask_dict,outputs_mask):
        """
            post process of dn after output from the transformer
            put the dn part in the mask_dict
            """
        assert mask_dict['pad_size'] > 0
        output_known_class = outputs_class[:, :, :mask_dict['pad_size'], :]
        outputs_class = outputs_class[:, :, mask_dict['pad_size']:, :]
        output_known_coord = outputs_coord[:, :, :mask_dict['pad_size'], :]
        outputs_coord = outputs_coord[:, :, mask_dict['pad_size']:, :]
        if outputs_mask is not None:
            output_known_mask = outputs_mask[:, :, :mask_dict['pad_size'], :]
            outputs_mask = outputs_mask[:, :, mask_dict['pad_size']:, :]
        out = {'pred_logits': output_known_class[-1], 'pred_boxes': output_known_coord[-1],'pred_masks': output_known_mask[-1]}

        out['aux_outputs'] = self._set_aux_loss(
                outputs_class=output_known_class, 
                outputs_seg_mask= output_known_mask,
                outputs_box=output_known_coord)
        
        mask_dict['output_known_lbs_bboxes']=out
        return outputs_class, outputs_coord, outputs_mask

    ## TODO 
    def prepare_for_hoi_dn(self, targets, tgt, batch_size):
        """
        modified from dn-detr. You can refer to dn-detr
        https://github.com/IDEA-Research/DN-DETR/blob/main/models/dn_dab_deformable_detr/dn_components.py
        for more details
            :param dn_args: scalar, noise_scale
            :param tgt: original tgt (content) in the matching part
            :param batch_size: bs
        """
        
        if self.training:
            scalar, noise_scale = self.hoi_dn_num, self.noise_scale
            device = 'cuda'
            for t in targets:
                if t['obj_labels'] is not None:
                    device = t['obj_labels'].device
                    break
                
            known = [(torch.ones_like(t['obj_labels'])).to(device) for t in targets]
            know_idx = [torch.nonzero(t) for t in known]
            known_num = [sum(k) for k in known]


            # use fix number of dn queries 
            if max(known_num)>0:
                scalar = scalar//(int(max(known_num)))
            else:
                scalar = 0
            if scalar == 0:
                input_query_label = None
                input_query_bbox = None
                attn_mask = None
                mask_dict = None
                return input_query_label, input_query_bbox, attn_mask, mask_dict
            # can be modified to selectively denosie some label or boxes; also known label prediction
            unmask_bbox = unmask_label = torch.cat(known)
            labels = torch.cat([t['obj_labels'] for t in targets])
            batch_idx = torch.cat([torch.full_like(t['obj_labels'].long(), i) for i, t in enumerate(targets)])

            # noise
            known_indice = known_indice.repeat(scalar, 1).view(-1)
            known_labels = labels.repeat(scalar, 1).view(-1)
            
            
    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def advanced_pe_like_pvic(self, detector_bbox, features):
        # cx,cy,w,h
        c_pe = box_ops.compute_sinusoidal_box_pe(detector_bbox[:,:,:2], 20)
        wh_pe = box_ops.compute_sinusoidal_box_pe(detector_bbox[:,:,2:], 20)


        box_pe = torch.cat([c_pe, wh_pe], dim=-1)
        box_pe = self.hoi_box_pos_emb_layer(box_pe)

        # ref_w, ref_h
        ref_hw_cond = self.ref_anchor_head(features).sigmoid()   # n_query, 2

        c_pe[..., :128] *= (ref_hw_cond[:,:,1] / (detector_bbox[:,:,3] + 5e-2 )).unsqueeze(-1)
        c_pe[..., 128:] *= (ref_hw_cond[:,:,0] / (detector_bbox[:,:,2] + 5e-2 )).unsqueeze(-1)
        c_pe = self.c_pe_norm(c_pe)
        
        return box_pe, c_pe


    def pred_obj_box(self, reference, hs, ref0=None):
        """
        :param reference: reference box coordinates from each decoder layer
        :param hs: content -> each decoder layer's norm(output)
        :param ref0: whether there are prediction from the first layer
        
        deformable-detr-like anchor update
        look for twice 
        """
        device = reference[0].device

        if ref0 is None:
            outputs_coord_list = []
        else:
            outputs_coord_list = [ref0.to(device)]
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(zip(reference[:-1], self.bbox_embed, hs)):
            layer_delta_unsig = layer_bbox_embed(layer_hs).to(device)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig).to(device)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)
        return outputs_coord_list

    def pred_sub_box(self, decoder_output):
        """
        :param reference: reference box coordinates from each decoder layer
        :param hs: content
        :param ref0: whether there are prediction from the first layer
        """
        decoder_output = self.hoi_bbox_decoder_norm(decoder_output)
        decoder_output = decoder_output.transpose(0, 1)
        decoder_output = torch.where(torch.isnan(decoder_output), 1e-4, decoder_output)
        
        outputs_sub_coord = torch.clamp(self.obj2sub_bbox_embed(decoder_output[:, :self.seg2hoi_proposal_num]), min=-10, max=10).sigmoid()
        outputs_obj_coord = torch.clamp(self.sub2obj_bbox_embed(decoder_output[:, self.seg2hoi_proposal_num:]), min=-10, max=10).sigmoid()
        
        outputs_coord = torch.concat([outputs_sub_coord, outputs_obj_coord], dim=1) 
        # outputs_coord = torch.where(torch.isnan(outputs_coord), 1e-4, outputs_coord)

        return outputs_coord 

    def pred_hoi_obj_box(self, decoder_output):
        """
        :param reference: reference box coordinates from each decoder layer
        :param hs: content
        :param ref0: whether there are prediction from the first layer
        """
        decoder_output = self.hoi_bbox_decoder_norm(decoder_output)
        decoder_output = decoder_output.transpose(0, 1)
        outputs_sub_coord = self.hoi_obj_bbox_embed(decoder_output).sigmoid()
        return outputs_sub_coord

    def forward_verb_prediction_heads(self, decoder_output, object_proposals):
        object_proposals = self.decoder_norm(object_proposals)
        decoder_output = self.hoi_decoder_norm(decoder_output)
        
        decoder_output = torch.cat((decoder_output, object_proposals), dim=-1)
        decoder_output = decoder_output.transpose(0, 1) 

        # decoder_output = torch.where(torch.isnan(decoder_output), 1e-4, decoder_output)

        decoder_output = self.cat_verb_class_embed(decoder_output) # 512 -> 256 
        outputs_verb = self.verb_class_embed(decoder_output) # verb_class_embed로 29개의 class로 매핑
        return outputs_verb
    
    def forward_prediction_heads(self, output, mask_features, pred_mask=True):
        decoder_output = self.decoder_norm(output) 
        decoder_output = decoder_output.transpose(0, 1)
        outputs_class = self.class_embed(decoder_output)

        if self.no_obj:
            output_no_obj_class = self.no_obj_class_embed(decoder_output)
            outputs_class = torch.cat((outputs_class[:,:,:-1], output_no_obj_class, outputs_class[:,:,-1].unsqueeze(-1)), dim=-1)
            
        mask_embed = self.mask_embed(decoder_output)
        # mask_embed의 c 부분의 채널이 mask_feature 채널의 weight를 담당. 
        #  mask_features의 모든 채널의 weighted sum으로 n_q개의 output_mask 획득 
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        if not pred_mask and self.training: 
            outputs_mask = outputs_mask.detach()
            mask_embed = mask_embed.detach()
        return outputs_class, outputs_mask, mask_embed

    def forward_hoi_obj_prediction_heads(self, decoder_output, mask_dino_output, mask_features, pred_mask=False):
        # print("v20 deocoder output shape : ", decoder_output.shape)
        # print("mask_dino_output output shape : ", mask_dino_output.shape)
        
        # # Relation_feature + Mask_dino_feature
        # residual_output_proposals = decoder_output + mask_dino_output
        
        # decoder_output_ = self.hoi_decoder_norm(residual_output_proposals) + self.epsilon
        mask_dino_output = self.decoder_norm(mask_dino_output)
        decoder_output = self.hoi_decoder_norm(decoder_output)

        # self prediction for auxiluary loss 
        decoder_output_ = torch.cat((decoder_output, mask_dino_output), dim=-1)
        decoder_output_mask = decoder_output + mask_dino_output

        # interaction prediction 
        # decoder_outtput 
        
        decoder_output_ = decoder_output_.transpose(0, 1)
        decoder_output = decoder_output.transpose(0,1)
        decoder_output_mask = decoder_output_mask.transpose(0,1)
        
        # get output from obj query
        outputs_sub_interaction_class = self.sub_interaction_class_embed(decoder_output[:, :self.seg2hoi_proposal_num]) 
        outputs_self_obj_interaction_class = self.self_obj_interaction_class_embed(decoder_output_[:, :self.seg2hoi_proposal_num])
        
        # get output from sub query
        outputs_obj_interaction_class = self.obj_interaction_class_embed(decoder_output[:, self.seg2hoi_proposal_num:]) 
        outputs_self_sub_interaction_class = self.self_sub_interaction_class_embed(decoder_output_[:, self.seg2hoi_proposal_num:])
        
        # only Relation_feature 
        relation_mask_embed = None 
        outputs_relation_mask = None 
        if pred_mask:
            relation_mask_embed = self.relation_mask_embed(decoder_output_)
            outputs_relation_mask = torch.einsum("bqc,bchw->bqhw", relation_mask_embed, mask_features)

        outputs_intersection_mask = None
        if self.do_intersection_mask_loss:
            intersection_mask_embed = self.intersection_mask_embed(decoder_output_mask)
            outputs_intersection_mask = torch.einsum("bqc,bchw->bqhw", intersection_mask_embed, mask_features)
            

        return torch.concat([outputs_sub_interaction_class, outputs_obj_interaction_class], dim=1), \
                torch.concat([outputs_self_obj_interaction_class, outputs_self_sub_interaction_class], dim=1), \
                outputs_relation_mask, outputs_intersection_mask
    
    def forward(self, x, mask_features, masks, backbone_features= None, targets=None, backbone_attn_mask = None, task='seg'):
        # x is a list of multi-scale feature
        assert len(x) == self.num_feature_levels, f"{len(x)} != {self.num_feature_levels}"
        do_seg = ('hoi' not in task)   # if task is hoi, not do segmentation training
        device = x[0].device
        enable_mask = 0
        if masks is not None:
            for src in x:
                if src.size(2) % 32 or src.size(3) % 32:
                    enable_mask = 1
        if enable_mask == 0:
            masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), device=src.device, dtype=torch.bool) for src in x]

        src_flatten = []
        mask_flatten = []
        spatial_shapes = []

        hoi_src = []
        hoi_pos = []
        size_list = []
        topk_obj_proporsals = None

        # backbone_feature로 cross attention
        if backbone_features is not None:
            srcs = backbone_features['srcs']
            poses = backbone_features['pos']
            
            for lvl, (hoi_src_feature, hoi_pos_embed) in enumerate(zip(srcs, poses)):
                # print("lvl : ", lvl, self.num_layers_interaction, hoi_src_feature.shape)
                idx=self.num_feature_levels-1-lvl
                bs, _, _, _=hoi_src_feature.shape
                src_flatten.append(self.input_proj[idx](x[idx]).flatten(2).transpose(1, 2))
                mask_flatten.append(masks[lvl].flatten(1))
                size_list.append(x[idx].shape[-2:])
                hoi_pos.append(hoi_pos_embed.flatten(2))
                hoi_src.append(hoi_src_feature.flatten(2) + self.level_embed.weight[idx][None, :, None])
                
                hoi_pos[-1] = hoi_pos[-1].permute(2, 0, 1)
                hoi_src[-1] = hoi_src[-1].permute(2, 0, 1)
            hoi_src = hoi_src[::-1]
            hoi_pos = hoi_pos[::-1]
            
        # transformer pixel_encoder로 cross attention
        else:
            for lvl in range(self.num_feature_levels):
                idx=self.num_feature_levels-1-lvl
                bs, _, _, _=x[idx].shape
                src_flatten.append(self.input_proj[idx](x[idx]).flatten(2).transpose(1, 2))
                mask_flatten.append(masks[lvl].flatten(1))
                size_list.append(x[idx].shape[-2:])
                hoi_pos.append(self.pe_layer(x[idx], None).flatten(2))
                hoi_src.append(self.input_proj[idx](x[idx]).flatten(2) + self.level_embed.weight[idx][None, :, None])

                # flatten NxCxHxW to HWxNxC # HOI head에서 사용되는 backbone의 feature들 
                hoi_pos[-1] = hoi_pos[-1].permute(2, 0, 1)
                hoi_src[-1] = hoi_src[-1].permute(2, 0, 1)
                
        src_flatten = torch.cat(src_flatten, 1)  # bs, \sum{hxw}, c -> torch.Size([1, 21760, 256])
        mask_flatten = torch.cat(mask_flatten, 1)  # bs, \sum{hxw} -> torch.Size([1, 21760])
        
        if self.backbone_name == "swin":
            hoi_src_flatten = torch.cat(hoi_src[:-1], 0)
            hoi_pos_flatten = torch.cat(hoi_pos[:-1], 0)
        else:
            hoi_src_flatten = torch.cat(hoi_src, 0)
            hoi_pos_flatten = torch.cat(hoi_pos, 0)

        spatial_shapes = torch.as_tensor(size_list, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])) # [    0, 16384, 20480, 21504]
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        if self.two_stage:
            output_memory, output_proposals = gen_encoder_output_proposals(src_flatten, mask_flatten, spatial_shapes)
            output_memory = self.enc_output_norm(self.enc_output(output_memory)) # linear -> Norm 진행
            
            enc_outputs_class_unselected = self.class_embed(output_memory) # flattend_multiscale_feature를 embeding layer 통과
            enc_outputs_coord_unselected = self._bbox_embed(output_memory) + output_proposals # # flattend_multiscale_feature를 embeding layer 통과 및 output proposal 추가
            
            topk = self.num_queries
            topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1]
            refpoint_embed_undetach = torch.gather(enc_outputs_coord_unselected, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4))  # unsigmoid
            refpoint_embed = refpoint_embed_undetach.detach()
            tgt_undetach = torch.gather(output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim))  # unsigmoid
            # Top-K_protosal index로 뽑은 enc_feature를 바탕으로 class_query_embeding, mask_query_embedding 획득 
            outputs_class, outputs_mask, _ = self.forward_prediction_heads(tgt_undetach.transpose(0, 1), mask_features, do_seg)
            output = tgt_undetach.detach() # content query
            
            # DINO mixed query selection -> content query makes learnable 
            # Mask dino에서는 사용안함. 모두 다 encoder에서 받아온 feature로 query 뽑음! 
            if self.learn_tgt:
                output = self.query_feat.weight[None].repeat(bs, 1, 1)
            
            interm_outputs = dict()
            interm_outputs['pred_obj_logits'] = outputs_class                       
            interm_outputs['pred_obj_boxes'] = refpoint_embed_undetach.sigmoid()
            interm_outputs['pred_obj_masks'] = outputs_mask

            if self.initialize_box_type != 'no':
                # convert masks into boxes to better initialize box in the decoder
                assert self.initial_pred
                flaten_mask = outputs_mask.detach().flatten(0, 1)
                h, w = outputs_mask.shape[-2:]
                if self.initialize_box_type == 'bitmask':  # slower, but more accurate
                    refpoint_embed = BitMasks(flaten_mask > 0).get_bounding_boxes().tensor.to(device)
                elif self.initialize_box_type == 'mask2box':  # faster conversion
                    refpoint_embed = box_ops.masks_to_boxes(flaten_mask > 0).to(device)
                else:
                    assert NotImplementedError

                # refpoint for Deformable DETR 
                refpoint_embed = box_ops.box_xyxy_to_cxcywh(refpoint_embed) / torch.as_tensor([w, h, w, h], dtype=torch.float).to(device)
                refpoint_embed = refpoint_embed.reshape(outputs_mask.shape[0], outputs_mask.shape[1], 4)
                refpoint_embed = inverse_sigmoid(refpoint_embed)
        else:
            output = self.query_feat.weight[None].repeat(bs, 1, 1)
            refpoint_embed = self.query_embed.weight[None].repeat(bs, 1, 1) 

        tgt_mask = None
        mask_dict = None
        if self.dn != "no" and self.training:
            assert targets is not None
            input_hoi_src_flattenquery_label, input_query_bbox, tgt_mask, mask_dict = \
                self.prepare_for_dn(targets, None, None, x[0].shape[0])
            if mask_dict is not None:
                output=torch.cat([input_query_label, output],dim=1)
                refpoint_embed=torch.cat([input_query_bbox,refpoint_embed],dim=1)

        predictions_obj_class = []
        predictions_mask = []
        if 'self_sup' in task:
            for_self_supervised_manner = {}
            
        # initial pred를 사용할 경우 decoder block 들어가기 전 부터 Loss 계산을 위해
        if self.initial_pred:
            # content query에 dn_noise 추가된 query를 사용하여 다시 output_class, output_mask 계산.
            outputs_class, outputs_mask, _ = self.forward_prediction_heads(output.transpose(0, 1), mask_features, self.training and do_seg)
            predictions_obj_class.append(outputs_class) 
            predictions_mask.append(outputs_mask)

        hs, references = self.decoder(
            tgt=output.transpose(0, 1), # torch.Size([400, B, 256])
            memory=src_flatten.transpose(0, 1), # torch.Size([21760, B, 256]) # 
            memory_key_padding_mask=mask_flatten, # torch.Size([B, 21760]), 모두 False #
            pos=None,
            refpoints_unsigmoid=refpoint_embed.transpose(0, 1), # torch.Size([400, B, 4])
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=tgt_mask # torch.Size([400, 400]) for self attention mask # dn으로 생성된 quert attn_mask 
        )

        for i, output in enumerate(hs):
            outputs_class, outputs_mask, _ = self.forward_prediction_heads(output.transpose(0, 1), mask_features, (self.training or (i == len(hs)-1)) and do_seg)
            predictions_obj_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        # iteratively box prediction
        if self.initial_pred:
            # look forward twice
            predictions_obj_box = self.pred_obj_box(references, hs, refpoint_embed.sigmoid())
            assert len(predictions_obj_class) == self.num_layers + 1
        else:
            predictions_obj_box = self.pred_box(references, hs)
        
        if mask_dict is not None:
            predictions_mask=torch.stack(predictions_mask)
            predictions_obj_class=torch.stack(predictions_obj_class)
            # print(predictions_obj_class,predictions_obj_box, mask_dict,predictions_mask)
            predictions_obj_class, predictions_obj_box, predictions_mask=\
                self.dn_post_process(predictions_obj_class,predictions_obj_box, mask_dict,predictions_mask)
            predictions_obj_class,predictions_mask=list(predictions_obj_class),list(predictions_mask)
        elif self.training:  # this is to insure self.label_enc participate in the model
            predictions_obj_class[-1] += 0.0 * self.label_enc.weight.sum()

        # V6 
        nan_occur = False 
        if not do_seg:
            predictions_verb_classes = []
            predictions_sub_box = []
            prediction_hoi_obj_box = [] 
            predictions_hoi_mask = []
            predictions_hoi_intersection_mask = [] 
            predictions_interacting_obj_classes = [] 
            predictions_sub_classes = [] 
            predictions_attn_weights = [] 
            
            if self.hoi_two_stage:
                 # 마지막 predictions_obj_class의 값을 기반으로 top-k proposal 획득
                # topk_obj_proporsals = torch.topk(predictions_obj_class[-1].max(-1)[0], self.hoi_obj_proposal_num, dim=1)[1]
                # top-k proposal을 기반으로 마지막 hidden_state에서 content_qeury 획득. 
                self.seg2hoi_proposal_num = seg2hoi_proposal_num = int(self.hoi_obj_proposal_num//1.25)
                topk_value, topk_obj_proporsals = torch.topk(predictions_obj_class[-1][:,:, :-1].max(-1)[0], seg2hoi_proposal_num, dim=1)
                
                object_proposals = torch.stack([hs[-1][i][topk_obj_proporsals[i]] for i in range(output.size(0))],0)
                seg2hoi_proppsal_class = torch.stack([predictions_obj_class[-1][i][topk_obj_proporsals[i]] for i in range(output.size(0))], dim=0 )
                seg2hoi_proposal_box   = torch.stack([predictions_obj_box[-1][i][topk_obj_proporsals[i]] for i in range(output.size(0))], dim=0 )
                seg2hoi_proposal_mask  = torch.stack([predictions_mask[-1][i][topk_obj_proporsals[i]] for i in range(output.size(0))], dim=0 )
                
                # object content query에서 relation_query로 projection 
                inter_output_init = object_proposals.clone()

                # box_center positional embedding
                # inter_query_embed = box_ops.compute_sinusoidal_box_pe(seg2hoi_proposal_box[:,:,:2]).squeeze(1).transpose(0,1)
                # inter_query_embed_global = self.hoi_box_pos_emb_layer(inter_query_embed)
                
                box_pe, c_pe = self.advanced_pe_like_pvic(seg2hoi_proposal_box.transpose(1,0), object_proposals.transpose(1,0))
                # human index 임의로 zeros로 생성 후
                # human_batch_idx = [torch.where(torch.argmax(predictions_obj_class[-1][i], -1) == 0)[0] for i in range(predictions_obj_class[-1].size(0))]
                
                human_batch_idx = [torch.where(seg2hoi_proppsal_class[i][:, 0] > -1)[0] for i in range(seg2hoi_proppsal_class.size(0))]
                human_features = torch.zeros((predictions_obj_class[-1].size(0), self.hoi_sub_proposal_num, object_proposals.size(2))).to(box_pe.device) + 1e-6
                human_features_pos = torch.zeros((predictions_obj_class[-1].size(0), self.hoi_sub_proposal_num, object_proposals.size(2))).to(box_pe.device) + 1e-6
                human_features_mask = torch.ones((predictions_obj_class[-1].size(0) * self.num_heads, object_proposals.size(1), self.hoi_sub_proposal_num)).bool().to(box_pe.device)
                human_features_mask_for_sub = torch.ones((predictions_obj_class[-1].size(0) * self.num_heads, self.hoi_sub_proposal_num, self.hoi_sub_proposal_num)).bool().to(box_pe.device)
                human_batch_bool = torch.zeros((predictions_obj_class[-1].size(0), self.hoi_sub_proposal_num, 1)).to(box_pe.device)
                
                obj_batch_idx = [torch.where(seg2hoi_proppsal_class[i][:, 0] != 0.0)[0] for i in range(seg2hoi_proppsal_class.size(0))]
                obj_features = torch.zeros_like(object_proposals).to(box_pe.device)
                obj_pos_query_embed = torch.zeros_like(object_proposals).to(box_pe.device)
                human_pos_query_embed = torch.zeros_like(human_features_pos).to(box_pe.device)
                obj_pos_query_embed_global = torch.zeros_like(object_proposals).to(box_pe.device)
                human_pos_query_embed_global = torch.zeros_like(human_features_pos).to(box_pe.device)
                
                for i in range(object_proposals.size(0)): # for batch_num
                    obj_num = obj_batch_idx[i].size(0)
                    obj_features[i, : obj_num] = inter_output_init[i][obj_batch_idx[i]]
                    obj_pos_query_embed[i, :obj_num] = box_pe[obj_batch_idx[i],i]
                    obj_pos_query_embed_global[i, :obj_num] = c_pe[obj_batch_idx[i],i]
                    
                    if human_num := human_batch_idx[i].size(0):
                        if not self.do_multiple_human_query:
                            human_num = min(self.hoi_sub_proposal_num, human_num)
                            human_features[i, : human_num] = object_proposals[i][human_batch_idx[i][:human_num]]
                            human_features_mask[i* self.num_heads : (i+1)*self.num_heads, :, :human_num] = False
                            human_features_mask_for_sub[i* self.num_heads : (i+1)*self.num_heads, :, :human_num] = False
                            # new v9_2
                            human_features_pos[i, : human_num] = self.multiple_human_query.weight[0][None,:]   
                        else:
                            human_num = min(int(self.hoi_sub_proposal_num /self.num_multiple_human_query) , human_num )
                            human_features_mask[i* self.num_heads : (i+1)*self.num_heads, :, :human_num * self.num_multiple_human_query] = False
                            human_features_mask_for_sub[i* self.num_heads : (i+1)*self.num_heads, :, :human_num * self.num_multiple_human_query] = False
                            for j in range(self.num_multiple_human_query):    
                                human_features[i, human_num * j :  human_num * (j+1)] = object_proposals[i][human_batch_idx[i][:human_num]] 
                                human_features_pos[i, human_num * j :  human_num * (j+1)] = self.multiple_human_query.weight[j][None,:]
                            # human_batch_idx[i].repeat()
                        human_batch_idx[i] = human_batch_idx[i][:human_num].repeat(self.num_multiple_human_query)
                    
                        if not self.do_multiple_human_query:
                            human_pos_query_embed[i, :human_num] = box_pe[human_batch_idx[i], i]
                            human_pos_query_embed_global[i, :human_num] = c_pe[human_batch_idx[i], i]
                        else:
                            human_pos_query_embed[i, :human_num * self.num_multiple_human_query] = box_pe[human_batch_idx[i], i]
                            human_pos_query_embed_global[i, :human_num * self.num_multiple_human_query] = c_pe[human_batch_idx[i], i]

                    else:
                        # print("didn't found human ")
                        human_max_idx = torch.argmax(seg2hoi_proppsal_class[i][:,self.human_idx])
                        if not self.do_multiple_human_query:
                            human_features[i, :1] = object_proposals[i][human_max_idx]
                            human_features_mask[i* self.num_heads : (i+1)*self.num_heads, :, :1] = False
                            human_features_mask_for_sub[i* self.num_heads : (i+1)*self.num_heads, :, :1] = False
                            # new v9_2
                            human_features_pos[i, :1] = self.multiple_human_query.weight[0][None,:]
                            
                        else:
                            human_features[i, :1 * self.num_multiple_human_query] = object_proposals[i][human_max_idx]
                            human_features_mask[i* self.num_heads : (i+1)*self.num_heads, :, :self.num_multiple_human_query] = False
                            human_features_mask_for_sub[i* self.num_heads : (i+1)*self.num_heads, :, :self.num_multiple_human_query] = False
                            for j in range(self.num_multiple_human_query):    
                                human_features_pos[i, human_num * j :  human_num * (j+1)] = self.multiple_human_query.weight[j][None,:]
                        human_batch_idx[i] = human_max_idx.repeat(self.num_multiple_human_query)
                    
                        if not self.do_multiple_human_query:
                            human_pos_query_embed[i, :1] = box_pe[human_batch_idx[i], i]
                            human_pos_query_embed_global[i, :1] = c_pe[human_batch_idx[i], i]
                        else:
                            human_pos_query_embed[i, :self.num_multiple_human_query] = box_pe[human_batch_idx[i], i]
                            human_pos_query_embed_global[i, :self.num_multiple_human_query] = c_pe[human_batch_idx[i], i]

                    human_batch_bool[i, :len(human_batch_idx[i])] = 1 
                
                obj_pos_query_embed = obj_pos_query_embed.transpose(0,1)    
                human_pos_query_embed = human_pos_query_embed.transpose(0,1)  
                
                obj_pos_query_embed_global = obj_pos_query_embed_global.transpose(0,1)    
                human_pos_query_embed_global = human_pos_query_embed_global.transpose(0,1)    
                
                inter_output_init = inter_output_init.transpose(0,1)    
                inter_output = inter_output_init.clone()
                
                obj_features = obj_features.transpose(0,1)            
                human_features = human_features.transpose(0,1)
                human_features_pos = human_features_pos.transpose(0,1)
                human_batch_bool = human_batch_bool.transpose(0,1)
                # M_o
                obj_features_init = obj_features.clone()
                # M_s
                # change original vision decoder output 
                if not self.feature_cat:
                    cat_feature_init = torch.cat([obj_features, human_features])
                    
                human_features = human_features + human_features_pos
            
            else:
                # one stage 용 learnable query embedding
                inter_output = self.inter_query_feat.weight.unsqueeze(1).repeat(1, bs, 1) # learnable content query -> cls_embed 값으로부터 뽑으면 좋겠음
                inter_query_embed = self.inter_query_embed.weight.unsqueeze(1).repeat(1, bs, 1) # learnable positional query -> mask_emb로부터 하면 좋겠고

            ## TODO  HOI dn  
            if self.hoi_dn != "no" and self.training:
                assert targets is not None
                input_query_label, input_query_bbox, tgt_mask, mask_dict = \
                    self.prepare_for_hoi_dn(targets, None, x[0].shape[0])
                if mask_dict is not None:
                    output=torch.cat([input_query_label, output],dim=1)
                    refpoint_embed=torch.cat([input_query_bbox,refpoint_embed],dim=1)
            
            # # 첫 쿼리 값부터 학습가능하도록 설계 -> hoi : False 
            # if self.hoi_initial_pred:
            #     outputs_verb_class = self.forward_verb_prediction_heads(inter_output)
            #     outputs_sub_box = self.pred_sub_box(inter_output) # subject mask를 해도 좋겠는데 
            #     predictions_verb_classes.append(outputs_verb_class) 
            #     if self.do_sub_bbox_loss:
            #         predictions_sub_box.append(outputs_sub_box)


            #########################
            # prediction heads on learnable query features 
            # 여기 문제 있음. attn mask를 얻을 때, Seg decoder 마지막 layer의 feature와 encoder를 \
            # 내적한 mask feature를 가져와서 그대로 사용. hoi decoder feature 값으로 고려 전혀 안하는 중. 
            # -> 내 생각 아래 for문에 있는 inter_output과 mask_features와 내적해서 얻어야할 거 같은데. 
            # -> 고민 필요 -> 그냥 안쓰는걸로. 
            # -> V6에서는 use_attn_mask = False -> Mask_Dino에서 말하길, attn_mask가 별 도움 안된다고 함.
            attn_mask = None
            if self.use_attn_mask:
                attn_mask = self.get_attn_mask(outputs_mask, attn_mask_target_size=size_list[0])

            # predictions_hoi_sub_class_ = torch.zeros(seg2hoi_proppsal_class.size(0), self.hoi_sub_proposal_num, seg2hoi_proppsal_class.size(2)+1).to(seg2hoi_proppsal_class.device)
            # predictions_hoi_obj_class_ = torch.zeros(seg2hoi_proppsal_class.size(0), seg2hoi_proposal_num, seg2hoi_proppsal_class.size(2)+1).to(seg2hoi_proppsal_class.device)
            predictions_hoi_sub_box_ = torch.zeros(seg2hoi_proposal_box.size(0), self.hoi_sub_proposal_num, seg2hoi_proposal_box.size(2)).to(seg2hoi_proposal_box.device)
            predictions_hoi_obj_box_ = torch.zeros(seg2hoi_proposal_box.size(0), seg2hoi_proposal_num, seg2hoi_proposal_box.size(2)).to(seg2hoi_proposal_box.device)
            for j, obj_batch_idx_ in enumerate(obj_batch_idx):
                # predictions_hoi_sub_class_[j][:human_batch_idx[j].size(0), :-1] = seg2hoi_proppsal_class[j][human_batch_idx[j]] 
                # predictions_hoi_sub_class_[j][:human_batch_idx[j].size(0), -1] = 1e-4
                # predictions_hoi_obj_class_[j][:obj_batch_idx_.size(0), :-1] = seg2hoi_proppsal_class[j][obj_batch_idx_] 
                # predictions_hoi_obj_class_[j][:obj_batch_idx_.size(0), -1] = 1e-4

                predictions_hoi_obj_box_[j][:obj_batch_idx_.size(0)] = seg2hoi_proposal_box[j][obj_batch_idx_] + 1e-4
                predictions_hoi_sub_box_[j][:human_batch_idx[j].size(0)] = seg2hoi_proposal_box[j][human_batch_idx[j]] + 1e-4

            # print("obj pos_emb max, min : " , torch.min(obj_pos_query_embed), torch.max(obj_pos_query_embed))
            # print("sub pos_emb max, min : " , torch.min(human_pos_query_embed), torch.max(human_pos_query_embed))
            # print("obj pos_emb global max, min : " , torch.min(obj_pos_query_embed_global), torch.max(obj_pos_query_embed_global))
            # print("sub pos_emb global max, min : " , torch.min(human_pos_query_embed_global), torch.max(human_pos_query_embed_global))
            # print("learnable human pos min,max : ", torch.min(human_features_pos), torch.max(human_features_pos))
        
            # cat_feature_init = self.decoder_norm(cat_feature_init)
            # obj_features = self.decoder_norm(obj_features)
            # human_features = self.decoder_norm(human_features)
            # print("cat_feature_init pos min,max : ", torch.min(cat_feature_init), torch.max(cat_feature_init))

            # print("obj feature min_max : ", torch.min(obj_features), torch.max(obj_features))
            # print("human feature min_max : ", torch.min(human_features), torch.max(human_features))
            # V6 이후 수정             
            for i in range(self.num_layers_interaction):
                level_index = i % self.num_feature_levels
                
                if self.use_attn_mask:
                    attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
                
                # print(i, "obj feature min_max : ", torch.min(obj_features), torch.max(obj_features))
                # print(i, "human feature min_max : ", torch.min(human_features), torch.max(human_features))
                # attention: self-attention first
                # obj only self_attn 
                obj_features2 = self.transformer_self_attention_obj_layers[i](
                    obj_features, tgt_mask = None,
                    tgt_key_padding_mask = None,
                    query_pos = obj_pos_query_embed
                )
                # sub only self_attn
                human_features2 = self.transformer_self_attention_sub_layers[i](
                    human_features , tgt_mask = human_features_mask_for_sub,
                    tgt_key_padding_mask = None,
                    query_pos = human_pos_query_embed
                )
                
                # nan_obj_feature = torch.where(torch.isnan(obj_features))
                # nan_human_features = torch.where(torch.isnan(human_features))
                # nan_obj_feature2 = torch.where(torch.isnan(obj_features2))
                # nan_human_features2 = torch.where(torch.isnan(human_features2))
                # if len(nan_obj_feature[0]):
                #     self.save_nan_files("obj_feature_0", nan_obj_feature, targets)
                #     nan_occur = True 
                # if len(nan_obj_feature2[0]):
                #     self.save_nan_files("sub_feature_0", nan_obj_feature2, targets)
                #     nan_occur = True 
                # if len(nan_human_features[0]):
                #     self.save_nan_files("obj_feature_1", nan_human_features, targets)
                #     nan_occur = True 
                # if len(nan_human_features2[0]):
                #     self.save_nan_files("sub_feature_1", nan_human_features2, targets)
                #     nan_occur = True 
                    
                # attention: cross-attention 2 - pair 잘 엮이도록 
                # obj2sub cross_attn
                obj_features3, qk_attn_weight = self.transformer_cross_attention_obj_feature_layers[i](
                    obj_features2, human_features2 ,
                    memory_mask = human_features_mask,
                    memory_key_padding_mask = None,  # here we do not apply masking on padded region
                    pos = human_pos_query_embed_global,
                    query_pos = obj_pos_query_embed_global
                )
                # sub2obj cross_attn
                human_features3, _ = self.transformer_cross_attention_sub_feature_layers[i](
                    human_features2 , obj_features2,
                    memory_mask = None,
                    memory_key_padding_mask = None,  # here we do not apply masking on padded region
                    pos = obj_pos_query_embed_global,
                    query_pos = human_pos_query_embed_global 
                )
                # human_features3 *= human_batch_bool

                # nan_obj_feature3 = torch.where(torch.isnan(obj_features3))
                # nan_human_features3 = torch.where(torch.isnan(human_features3))
                # if len(nan_obj_feature3[0]):
                #     self.save_nan_files("obj_feature_2", nan_obj_feature3, targets)
                #     nan_occur = True 
                # if len(nan_human_features3[0]):
                #     self.save_nan_files("sub_feature_2", nan_human_features3, targets)
                #     nan_occur = True 
                    
                # attention: cross-attention 1 - backbone_feature 잘 수용하게
                # obj2sub branch의 backbone attn
                obj_features3 = self.transformer_cross_attention_backbone_feature_obj_layers[i](
                    obj_features3, hoi_src_flatten,
                    memory_mask=None,
                    memory_key_padding_mask=None,  # here we do not apply masking on padded region
                    pos=hoi_pos_flatten, 
                    query_pos=obj_pos_query_embed_global
                )
                # sub2obj branch의 backbone attn 
                human_features3 = self.transformer_cross_attention_backbone_feature_sub_layers[i](
                    human_features3 , hoi_src_flatten,
                    memory_mask=None,
                    memory_key_padding_mask=None,  # here we do not apply masking on padded region
                    pos=hoi_pos_flatten, 
                    query_pos=human_pos_query_embed_global
                )
                # nan_obj_feature3 = torch.where(torch.isnan(obj_features3))
                # nan_human_features3 = torch.where(torch.isnan(human_features3))
                # if len(nan_obj_feature3[0]):
                #     self.save_nan_files("obj_feature_3", nan_obj_feature3, targets)
                #     nan_occur = True 
                # if len(nan_human_features3[0]):
                #     self.save_nan_files("sub_feature_3", nan_human_features3, targets)
                #     nan_occur = True 
                # Logit 계산해야할 부분 
                # FFN
                # oRs
                obj_features3 = self.transformer_ffn_obj_layers[i](
                    obj_features3
                )
                # sRo
                human_features3 = self.transformer_ffn_sub_layers[i](
                    human_features3
                )
                # nan_obj_feature3 = torch.where(torch.isnan(obj_features3))
                # nan_human_features3 = torch.where(torch.isnan(human_features3))
                # if len(nan_obj_feature3[0]):
                #     self.save_nan_files("obj_feature_4", nan_obj_feature3, targets)
                #     nan_occur = True 
                # if len(nan_human_features3[0]):
                #     self.save_nan_files("sub_feature_4", nan_human_features3, targets)
                #     nan_occur = True 
                    
                # oRs
                obj_features = (obj_features + obj_features3)/2 # origin + delta_origin # 장기 기억을 위해 residual 
                # sRo
                human_features = (human_features + human_features3)/2
                
                # oRs
                # obj_features = obj_features3 # origin + delta_origin # 장기 기억을 위해 residual 
                # # sRo
                # human_features = human_features3
                # human_features *= human_batch_bool
                
                if not self.feature_cat:
                    cat_feature      = torch.cat([obj_features, human_features])
                # else:
                #     # obj 관련                         [Maskdino_o, seg2hoi_sRo]
                #     cat_feature      = torch.cat([obj_features_init, human_features])
                #     # sub 관련                         [seg2hoi_oRs, Maskdino_s]
                #     cat_feature_init = torch.cat([obj_features, human_features_init])
                
                # print("is output3 nan ? ", torch.where(torch.isnan(inter_output)))
                
                outputs_verb_class = self.forward_verb_prediction_heads(cat_feature, cat_feature_init)
                # print("is output nan ? ", torch.where(torch.isnan(inter_output)))

                outputs_interacting_obj_class, outputs_self_prediction_class , outputs_relation_mask, outputs_intersection_mask= \
                    self.forward_hoi_obj_prediction_heads(cat_feature, cat_feature_init, mask_features, pred_mask=True )

                # 순서 변경 --> 최초 object_proposals.transpose(0,1) - inter_output 
                # residual_sub_proposals = inter_output - object_proposals.transpose(0,1) 
                # outputs_sub_box = self.pred_sub_box(residual_sub_proposals)
                outputs_sub_box = self.pred_sub_box(cat_feature) 
                # outputs_obj_box = self.pred_hoi_obj_box(-residual_sub_proposals) 
                
                # nan_outputs_verb_class = torch.where(torch.isnan(outputs_verb_class))
                # # nan_outputs_interacting_obj_class = torch.where(torch.isnan(outputs_interacting_obj_class))
                # # nan_outputs_sub_box = torch.where(torch.isnan(outputs_sub_box))
                # if len(nan_outputs_verb_class[0]):
                #     self.save_nan_files("nan_outputs_verb_class", nan_outputs_verb_class, targets)
                #     nan_occur = True 
                # if len(nan_outputs_interacting_obj_class[0]):
                #     self.save_nan_files("nan_outputs_interacting_obj_class", nan_outputs_interacting_obj_class, targets)
                #     nan_occur = True 
                # if len(nan_outputs_sub_box[0]):
                #     self.save_nan_files("nan_outputs_sub_box", nan_outputs_sub_box, targets)
                #     nan_occur = True 
                
                final_sub_class = torch.concat((outputs_interacting_obj_class[:, :seg2hoi_proposal_num], outputs_self_prediction_class[:, seg2hoi_proposal_num:]), dim=1)
                final_obj_class = torch.concat((outputs_self_prediction_class[:, :seg2hoi_proposal_num], outputs_interacting_obj_class[:, seg2hoi_proposal_num:]), dim=1)
                
                final_sub_box = torch.concat((outputs_sub_box[:, :seg2hoi_proposal_num], predictions_hoi_sub_box_), dim=1)
                final_obj_box = torch.concat((predictions_hoi_obj_box_, outputs_sub_box[:, seg2hoi_proposal_num:]), dim=1)
                
                # final_obj_box[:,seg2hoi_proposal_num:] *= human_batch_bool.transpose(0,1)
                # final_obj_box = torch.where(final_obj_box==0.0, -10, final_obj_box)
                
                predictions_verb_classes.append(outputs_verb_class)
                predictions_interacting_obj_classes.append(final_obj_class)
                predictions_sub_classes.append(final_sub_class)
                
                predictions_sub_box.append(final_sub_box)
                prediction_hoi_obj_box.append(final_obj_box)       
                # print("final_sub_box", final_sub_box) 
                # print("final_obj_box", final_obj_box) 
                predictions_hoi_mask.append(outputs_relation_mask)
                predictions_hoi_intersection_mask.append(outputs_intersection_mask)
                predictions_attn_weights.append(qk_attn_weight)

                if self.use_attn_mask:
                    attn_mask = self.get_attn_mask(outputs_mask, attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels])


                # inter_output = inter_output + inter_output_init 
                

            # predictions_hoi_obj_box_2 = torch.zeros(predictions_obj_box.size(0), predictions_obj_box.size(1), object_proposals.size(1), predictions_obj_box.size(3)).to(object_proposals.device)
            # predictions_hoi_sub_box_2 = torch.zeros(predictions_obj_box.size(0), predictions_obj_box.size(1), self.hoi_sub_proposal_num, predictions_obj_box.size(3)).to(object_proposals.device)

            # for i in range(predictions_obj_box.size(0)):
            #     for j, obj_batch_idx_ in enumerate(obj_batch_idx):
            #         predictions_hoi_obj_box_2[i][j][:obj_batch_idx_.size(0)] = seg2hoi_proposal_box[j][obj_batch_idx_]
            #         predictions_hoi_sub_box_2[i][j][:human_batch_idx[j].size(0)] = seg2hoi_proposal_box[j][human_batch_idx[j]]
                
            # prediction_hoi_obj_box = torch.cat((predictions_hoi_obj_box_2,predictions_hoi_sub_box_2), dim=2)
            # print("")
            
            # if nan_occur:
            #     print("Nan value occur !!! ")
            #     return 0 
        if task =='seg':
            out = {
                'pred_obj_logits': predictions_obj_class[-1],
                'pred_obj_boxes': predictions_obj_box[-1],
                'pred_sub_boxes': predictions_sub_box[-1] if not do_seg else None,
                'pred_verb_logits': predictions_verb_classes[-1] if not do_seg else None,
                'pred_obj_masks': predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(
                    outputs_class= predictions_obj_class,
                    outputs_box= predictions_obj_box,
                    outputs_sub_box=predictions_sub_box if not do_seg else None,
                    outputs_seg_mask=None if not do_seg else predictions_mask,
                    outputs_verb=predictions_verb_classes if not do_seg else None,
                    task = task 
                )
            }
            
        elif task == 'hoi':
            out = {
                'pred_obj_logits': predictions_interacting_obj_classes[-1], # predictions_interacting_obj_classes[-1],
                'pred_sub_logits': predictions_sub_classes[-1], # predictions_interacting_obj_classes[-1],
                'pred_obj_boxes': prediction_hoi_obj_box[-1],  # if not do_seg predictions_hoi_obj_box[-1], 
                'pred_sub_boxes': predictions_sub_box[-1] if not do_seg else None,
                'pred_verb_logits': predictions_verb_classes[-1] if not do_seg else None,
                'pred_obj_masks': None if not do_seg else predictions_mask[-1],
                'aux_outputs': self._set_aux_loss(
                    outputs_class= predictions_interacting_obj_classes,
                    outputs_box= prediction_hoi_obj_box, 
                    outputs_sub_class= predictions_sub_classes, 
                    outputs_sub_box=predictions_sub_box if not do_seg else None,
                    outputs_seg_mask=None if not do_seg else predictions_mask,
                    outputs_verb=predictions_verb_classes if not do_seg else None,
                    task = task 
                )
            }
            
        elif task == 'hoi_self_sup':
            out = {
                'pred_obj_logits': predictions_interacting_obj_classes[-1], # predictions_interacting_obj_classes[-1],
                'pred_sub_logits': predictions_sub_classes[-1], # predictions_interacting_obj_classes[-1],
                'pred_obj_boxes': prediction_hoi_obj_box[-1],  # if not do_seg predictions_hoi_obj_box[-1], 
                'pred_sub_boxes': predictions_sub_box[-1] if not do_seg else None,
                'pred_verb_logits': predictions_verb_classes[-1] if not do_seg else None,
                'pred_obj_masks': predictions_hoi_mask[-1],
                'pred_qk_weights' : predictions_attn_weights[-1], # QK attn_weight 
                'pred_intersection_masks' : predictions_hoi_intersection_mask[-1],
                # 'pred_human_features_mask' : human_features_mask[::self.num_heads],

                'self_sup_buffer': self._set_self_sup_target(
                    outputs_cls = seg2hoi_proppsal_class,
                    outputs_bbox = seg2hoi_proposal_box,
                    outputs_seg_mask = seg2hoi_proposal_mask,
                    seg2hoi_human_batch_idx = human_batch_idx,
                    seg2hoi_human_features_mask = human_features_mask[::self.num_heads],

                ),
                'aux_outputs': self._set_aux_loss(
                    outputs_class= predictions_interacting_obj_classes,
                    outputs_box= prediction_hoi_obj_box, 
                    outputs_sub_class= predictions_sub_classes, 
                    outputs_sub_box=predictions_sub_box if not do_seg else None,
                    outputs_seg_mask=predictions_hoi_mask,
                    outputs_intersection_mask=predictions_hoi_intersection_mask,
                    outputs_verb=predictions_verb_classes if not do_seg else None,
                    outputs_qk_weight=predictions_attn_weights,
                    task = task 
                )
            }
            
        # if self.two_stage:
        #     out['interm_outputs'] = interm_outputs

                
        # print("Hello ? HICO ? ", task )
        # print('HICO targets : ', targets)
        # print('HICO outputs : ', out)
        return out, mask_dict

    def get_attn_mask(self, output_mask, attn_mask_target_size):
        attn_mask = F.interpolate(output_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
        attn_mask = attn_mask.detach()
        return attn_mask
    
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_box, outputs_sub_class=None, outputs_sub_box=None, outputs_seg_mask=None, outputs_intersection_mask=None, outputs_verb=None, outputs_qk_weight=None, task = 'seg'):
        if task == 'hoi':
            min_dec_layers_num = min(self.num_layers, self.num_layers_interaction)
            return [
                {'pred_obj_logits': a, 'pred_obj_boxes': b, 'pred_obj_masks':None, 'pred_sub_class': c, 'pred_sub_boxes': d, 'pred_verb_logits': e}
                for a, b, c, d, e in zip(outputs_class[-min_dec_layers_num:-1], 
                                      outputs_box[-min_dec_layers_num:-1],
                                      outputs_sub_class[-min_dec_layers_num:-1], 
                                      outputs_sub_box[-min_dec_layers_num:-1], 
                                      outputs_verb[-min_dec_layers_num:-1])]
            
        elif task == 'hoi_self_sup':
            min_dec_layers_num = min(self.num_layers, self.num_layers_interaction)
            return [
                {'pred_obj_logits': a, 'pred_obj_boxes': b, 'pred_obj_masks':f, 'pred_intersection_masks':g, 'pred_sub_logits': c, 'pred_sub_boxes': d, 'pred_verb_logits': e, 'pred_qk_weights' : h}
                for a, b, c, d, e, f, g, h in zip(outputs_class[-min_dec_layers_num:-1], 
                                      outputs_box[-min_dec_layers_num:-1],
                                      outputs_sub_class[-min_dec_layers_num:-1], 
                                      outputs_sub_box[-min_dec_layers_num:-1], 
                                      outputs_verb[-min_dec_layers_num:-1],
                                      outputs_seg_mask[-min_dec_layers_num:-1],
                                      outputs_intersection_mask[-min_dec_layers_num:-1],
                                      outputs_qk_weight[-min_dec_layers_num:-1])]
        
        elif task == 'seg':
            return [
                {'pred_obj_logits': a, 'pred_obj_boxes': b, 'pred_obj_masks': c, 'pred_sub_boxes': None, 'pred_verb_logits': None}
                for a, b, c in zip(outputs_class[:-1], 
                                   outputs_box[:-1],
                                   outputs_seg_mask[:-1])]


    # @torch.jit.unused
    # def _set_self_sup_target(self, outputs_cls, outputs_bbox, outputs_seg_mask, seg2hoi_top_k_proposals, seg2hoi_human_batch_idx):
    #     return [
    #         {'mask_dino_obj_logit': a, 'mask_dino_obj_boxes': b, 'mask_dino_obj_masks': c, 'seg2hoi_top_k_proposals': d, 'seg2hoi_human_batch_idx': e}
    #         for a, b, c, d, e  in zip(outputs_cls,
    #                          outputs_bbox,
    #                          outputs_seg_mask,
    #                          seg2hoi_top_k_proposals,
    #                          seg2hoi_human_batch_idx)]
        
    @torch.jit.unused
    def _set_self_sup_target(self, outputs_cls, outputs_bbox, outputs_seg_mask, seg2hoi_human_batch_idx, seg2hoi_human_features_mask):
        return [
            {'mask_dino_obj_logit': a, 'mask_dino_obj_boxes': b, 'mask_dino_obj_masks': c, 'seg2hoi_human_batch_idx': e, 'seg2hoi_human_features_mask': f}
            for a, b, c, e, f  in zip(outputs_cls,
                             outputs_bbox,
                             outputs_seg_mask,
                             seg2hoi_human_batch_idx,
                             seg2hoi_human_features_mask)]
        
    def save_nan_files(self, f_name, feature, targets):
        file_path = os.path.join(os.path.join(os.getcwd(), "nan_file_path"), f_name)
        
        mode = 'a' if os.path.exists(file_path) else 'w'
        if len(feature[0]):
            print(f"is {f_name} nan ? ", feature)
            # 파일 열기
            with open(file_path, mode) as file:
                # nan 값이 발생한 파일 이름을 파일에 추가
                file.write(targets[feature[1][0]]['file_name'] + "\n")


@register_decoder
def get_seg2hoi_transformer_decoder(cfg, in_channels, mask_classification):
    return Seg2HOIDecoderV21_1_4_renew_output_align(cfg, in_channels, mask_classification)
