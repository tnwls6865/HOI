# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------

from datetime import datetime
import logging
import copy
import itertools
import torch

from typing import Any, Dict, List, Set

from detectron2.projects.deeplab import build_lr_scheduler
from fvcore.common.config import CfgNode
from utils.distributed import is_main_process
from .default_trainer import DefaultTrainer
from utils.seg2hoi_visualizer import ShellColors as sc
import re

import wandb

import pdb

logger = logging.getLogger(__name__)


class Seg2HOI_Trainer(DefaultTrainer):
    """
    Construct Mask2Former_Trainer for optimizer and lr_scheduler
    """
    def create_optimizer_and_scheduler(self):
        """
        Set up self.optimizers and self.lr_schedulers

        This method initializes self.optimizers and self.lr_schedulers as dictionaries of
        instances of the classes that OPTIMIZER and LR_SCHEDULER in the config file points to.
        One optimizer and lr scheduler for each model in self.raw_models. They have the same keys
        as self.raw_models.
        """
        self.opt['init_optimizer_in_deepspeed'] = False
        self.opt['init_lr_scheduler_in_deepspeed'] = False
        
        self.optimizers = {module_name: None for module_name in self.model_names}
        self.lr_schedulers = {module_name: None for module_name in self.model_names}

        cfg_solver = self.opt['SOLVER']
        weight_decay_norm = cfg_solver['WEIGHT_DECAY_NORM']
        weight_decay_embed = cfg_solver['WEIGHT_DECAY_EMBED']
        weight_decay_bias = cfg_solver.get('WEIGHT_DECAY_BIAS', 0.0)

        defaults = {}
        defaults["lr"] = cfg_solver['BASE_LR']
        defaults["weight_decay"] = cfg_solver['WEIGHT_DECAY']

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )
        
        fix_param = self.opt['SOLVER'].get('FIX_PARAM',{})
        ignore_fix = self.opt['SOLVER'].get('IGNORE_FIX',[])
        for _module_name in self.model_names:
            flag_continue = False
            for name, param in self.raw_models[_module_name].named_parameters():
                for ig in ignore_fix:
                    if ig in name:
                        flag_continue = True
                        break

                if flag_continue:
                    flag_continue = False
                    continue

                for key, value in fix_param.items():
                    if key in name and value == True:
                        param.requires_grad = False

            for name, param in self.raw_models[_module_name].named_parameters():
                print(name, param.requires_grad)

        lr_multiplier = self.opt['SOLVER']['LR_MULTIPLIER']

        for _module_name in self.model_names:
            # parameters = self.raw_models[module_name].get_training_parameters()
            # self.optimizers[module_name] = optimizer_class(parameters, **optimizer_parameters)
            # params = []
            # for module_param_name, value in self.raw_models[module_name].named_parameters(recurse=True):
            params: List[Dict[str, Any]] = []
            memo: Set[torch.nn.parameter.Parameter] = set()
            for module_name, module in self.raw_models[_module_name].named_modules():
                for module_param_name, value in module.named_parameters(recurse=False):
                    if not value.requires_grad:
                        continue
                    # Avoid duplicating parameters
                    if value in memo:
                        continue
                    memo.add(value)

                    hyperparams = copy.copy(defaults)

                    for key, lr_mul in lr_multiplier.items():
                        if key in "{}.{}".format(module_name, module_param_name):
                            hyperparams["lr"] = hyperparams["lr"] * lr_mul
                            if is_main_process():
                                logger.info("Modify Learning rate of {}: {}".format("{}.{}".format(module_name, module_param_name), lr_mul))
                    if (
                        "relative_position_bias_table" in module_param_name
                        or "absolute_pos_embed" in module_param_name
                        or "norm" in module_name
                        # or "bias" in module_param_name
                    ):
                        hyperparams["weight_decay"] = 0.0
                    if isinstance(module, norm_module_types):
                        hyperparams["weight_decay"] = weight_decay_norm
                    if isinstance(module, torch.nn.Embedding):
                        hyperparams["weight_decay"] = weight_decay_embed
                    # if "bias" in module_name:
                    if "bias" in module_name or "bias" in module_param_name:
                        hyperparams["weight_decay"] = weight_decay_bias
                    hyperparams['param_names'] = module_name + '.' + module_param_name
                    params.append({"params": [value], **hyperparams})

            def maybe_add_full_model_gradient_clipping(optim):
                # detectron2 doesn't have full model gradient clipping now
                clip_norm_val = cfg_solver['CLIP_GRADIENTS']['CLIP_VALUE']
                enable = (
                    cfg_solver['CLIP_GRADIENTS']['ENABLED']
                    and cfg_solver['CLIP_GRADIENTS']['CLIP_TYPE'] == "full_model"
                    and clip_norm_val > 0.0
                )

                class FullModelGradientClippingOptimizer(optim):
                    def step(self, closure=None):
                        all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                        torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                        super().step(closure=closure)

                return FullModelGradientClippingOptimizer if enable else optim

            optimizer_type = cfg_solver['OPTIMIZER']
            if optimizer_type == "SGD":
                optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                    params, cfg_solver['BASE_LR'], momentum=cfg_solver['MOMENTUM']
                )
            elif optimizer_type == "ADAMW":
                optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                    params, cfg_solver['BASE_LR']
                )
            else:
                raise NotImplementedError(f"no optimizer type {optimizer_type}")
            
            self.optimizers[_module_name] = optimizer
            self.optimizers[_module_name].zero_grad()

        num_epoch = self.opt['SOLVER']['MAX_NUM_EPOCHS']
        cfg_solver['MAX_ITER'] = num_epoch * self.train_params['updates_per_epoch']
        cfg_solver['STEPS'] = [int(x*cfg_solver['MAX_ITER']) for x in cfg_solver['STEPS']]
        logger.info(f"Calculate MAX_ITER @ {cfg_solver['MAX_ITER']} and STEPS @ {cfg_solver['STEPS']}")

        # for module_name in self.model_names:
        #     scheduler_cfg = CfgNode({'SOLVER': cfg_solver})
        #     self.lr_schedulers[module_name] = build_lr_scheduler(scheduler_cfg, self.optimizers[module_name])

        for module_name in self.model_names:
            if cfg_solver["LR_SCHEDULER_NAME"] == "StepLR":
                self.lr_schedulers[module_name] = torch.optim.lr_scheduler.StepLR(self.optimizers[module_name], cfg_solver['LR_DROP'])
            if cfg_solver["LR_SCHEDULER_NAME"] == "MultiStepLR":
                self.lr_schedulers[module_name] = torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizers[module_name], 
                    milestones=cfg_solver['LR_STEP'],
                    gamma=cfg_solver['GAMMA'])
            else:
                scheduler_cfg = CfgNode({'SOLVER': cfg_solver})
                self.lr_schedulers[module_name] = build_lr_scheduler(scheduler_cfg, self.optimizers[module_name])
            

        for module_name in self.model_names:
            num_params = 0
            num_trainable_params = 0
            for name, param in self.raw_models[module_name].named_parameters():
                num_params += param.numel()
                if param.requires_grad:
                    num_trainable_params += param.numel()
            logger.info(f"Total number of parameters in {module_name} module (on each GPU): {num_params}")
            logger.info(f"Number of trainable parameters in {module_name} module (on each GPU): {num_trainable_params}")
            
        print(f"{sc.OKBLUE} Optimizer : {optimizer} {sc.ENDC}")

    def create_optimizer_and_scheduler_lr_schedule_per_layer(self):
        """
        Set up self.optimizers and self.lr_schedulers

        This method initializes self.optimizers and self.lr_schedulers as dictionaries of
        instances of the classes that OPTIMIZER and LR_SCHEDULER in the config file points to.
        One optimizer and lr scheduler for each model in self.raw_models. They have the same keys
        as self.raw_models.
        """
        print(f"{sc.OKBLUE} Hellow I am here  !!!:  {sc.ENDC}")
        self.opt['init_optimizer_in_deepspeed'] = False
        self.opt['init_lr_scheduler_in_deepspeed'] = False
        
        self.optimizers = {module_name: None for module_name in self.model_names}
        self.lr_schedulers = {module_name: None for module_name in self.model_names}

        cfg_solver = self.opt['SOLVER']
        weight_decay_norm = cfg_solver['WEIGHT_DECAY_NORM']
        weight_decay_embed = cfg_solver['WEIGHT_DECAY_EMBED']
        weight_decay_bias = cfg_solver.get('WEIGHT_DECAY_BIAS', 0.0)

        defaults = {}
        defaults["lr"] = cfg_solver['BASE_LR']
        defaults["weight_decay"] = cfg_solver['WEIGHT_DECAY']

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )
        
        fix_param = self.opt['SOLVER'].get('FIX_PARAM',{})
        ignore_fix = self.opt['SOLVER'].get('IGNORE_FIX',[])
        for _module_name in self.model_names:
            flag_continue = False
            for name, param in self.raw_models[_module_name].named_parameters():
                for ig in ignore_fix:
                    if ig in name:
                        flag_continue = True
                        break

                if flag_continue:
                    flag_continue = False
                    continue

                for key, value in fix_param.items():
                    if key in name and value == True:
                        param.requires_grad = False

            for name, param in self.raw_models[_module_name].named_parameters():
                print(name, param.requires_grad)

        lr_multiplier = self.opt['SOLVER']['LR_MULTIPLIER']
        dec_layer_num = self.opt['MODEL']['DECODER']['DEC_LAYERS_INTERACTION']

        for _module_name in self.model_names:
            # parameters = self.raw_models[module_name].get_training_parameters()
            # self.optimizers[module_name] = optimizer_class(parameters, **optimizer_parameters)
            # params = []
            # for module_param_name, value in self.raw_models[module_name].named_parameters(recurse=True):
            params: List[Dict[str, Any]] = []
            memo: Set[torch.nn.parameter.Parameter] = set()
            
            no_decay_name = ['pos_embed', 'norm', 'bias']
            dec_layer_num = self.opt['MODEL']['DECODER']['DEC_LAYERS_INTERACTION']
            lr_schedule_per_depth = self.opt['SOLVER']['LR_SCHEDULE_PER_DEPTH']
            for module_name, module in self.raw_models[_module_name].named_modules():
                for module_param_name, value in module.named_parameters(recurse=False):
                    if not value.requires_grad:
                        continue
                    # Avoid duplicating parameters
                    if value in memo:
                        continue
                    memo.add(value)

                    hyperparams = copy.copy(defaults)
                    
                    # 정규 표현식을 사용하여 숫자만 추출
                    module_numbers = re.findall(r'\d+', module_name) 
                    do_lr_multiply = [i for i in lr_schedule_per_depth if i in module_name]
                
                    for key, lr_mul in lr_multiplier.items():
                        if key in "{}.{}".format(module_name, module_param_name):
                            if module_numbers != [] and do_lr_multiply != []:     
                                hyperparams["lr"] = (hyperparams["lr"] * lr_mul) * 0.9 ** (dec_layer_num - int(module_numbers[0]))
                            else:
                                hyperparams["lr"] = hyperparams["lr"] * lr_mul
                            if is_main_process():
                                logger.info("Modify Learning rate of {}: {}".format("{}.{}".format(module_name, module_param_name), lr_mul))
                    if (
                        "relative_position_bias_table" in module_param_name
                        or "absolute_pos_embed" in module_param_name
                        or "bias" in module_param_name
                        or "norm" in module_name
                    ):
                        hyperparams["weight_decay"] = 0.0
                    if isinstance(module, norm_module_types):
                        hyperparams["weight_decay"] = weight_decay_norm
                    if isinstance(module, torch.nn.Embedding):
                        hyperparams["weight_decay"] = weight_decay_embed
                    if "bias" in module_name:
                        hyperparams["weight_decay"] = weight_decay_bias
            
                    hyperparams['param_names'] = module_name + '.' + module_param_name
                    params.append({"params": [value], **hyperparams})

            def maybe_add_full_model_gradient_clipping(optim):
                # detectron2 doesn't have full model gradient clipping now
                clip_norm_val = cfg_solver['CLIP_GRADIENTS']['CLIP_VALUE']
                enable = (
                    cfg_solver['CLIP_GRADIENTS']['ENABLED']
                    and cfg_solver['CLIP_GRADIENTS']['CLIP_TYPE'] == "full_model"
                    and clip_norm_val > 0.0
                )

                class FullModelGradientClippingOptimizer(optim):
                    def step(self, closure=None):
                        all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                        torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                        super().step(closure=closure)

                return FullModelGradientClippingOptimizer if enable else optim

            optimizer_type = cfg_solver['OPTIMIZER']
            if optimizer_type == "SGD":
                optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                    params, cfg_solver['BASE_LR'], momentum=cfg_solver['MOMENTUM']
                )
            elif optimizer_type == "ADAMW":
                optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                    params, cfg_solver['BASE_LR']
                )
            else:
                raise NotImplementedError(f"no optimizer type {optimizer_type}")
            
            self.optimizers[_module_name] = optimizer
            self.optimizers[_module_name].zero_grad()
            
        num_epoch = self.opt['SOLVER']['MAX_NUM_EPOCHS']
        cfg_solver['MAX_ITER'] = num_epoch * self.train_params['updates_per_epoch']
        cfg_solver['STEPS'] = [int(x*cfg_solver['MAX_ITER']) for x in cfg_solver['STEPS']]
        logger.info(f"Calculate MAX_ITER @ {cfg_solver['MAX_ITER']} and STEPS @ {cfg_solver['STEPS']}")

        # for module_name in self.model_names:
        #     scheduler_cfg = CfgNode({'SOLVER': cfg_solver})
        #     self.lr_schedulers[module_name] = build_lr_scheduler(scheduler_cfg, self.optimizers[module_name])

        for module_name in self.model_names:
            if cfg_solver["LR_SCHEDULER_NAME"] == "StepLR":
                self.lr_schedulers[module_name] = torch.optim.lr_scheduler.StepLR(self.optimizers[module_name], cfg_solver['LR_DROP'])
            if cfg_solver["LR_SCHEDULER_NAME"] == "MultiStepLR":
                self.lr_schedulers[module_name] = torch.optim.lr_scheduler.MultiStepLR(
                    self.optimizers[module_name], 
                    milestones=cfg_solver['LR_STEP'],
                    gamma=cfg_solver['GAMMA'])
            else:
                scheduler_cfg = CfgNode({'SOLVER': cfg_solver})
                self.lr_schedulers[module_name] = build_lr_scheduler(scheduler_cfg, self.optimizers[module_name])
            

        for module_name in self.model_names:
            num_params = 0
            num_trainable_params = 0
            for name, param in self.raw_models[module_name].named_parameters():
                num_params += param.numel()
                if param.requires_grad:
                    num_trainable_params += param.numel()
            logger.info(f"Total number of parameters in {module_name} module (on each GPU): {num_params}")
            logger.info(f"Number of trainable parameters in {module_name} module (on each GPU): {num_trainable_params}")
            
            
        print(f"{sc.OKBLUE} Optimizer : {optimizer} {sc.ENDC}")
    
    def backward_loss(self, loss, loss_nan, model_names=['default']):  # noqa: E252

        def backward(loss_tensor):
            if self.opt['FP16']:
                # try:
                self.grad_scaler.scale(loss_tensor).backward()
                # except Exception as err:
                #     pdb.set_trace()
            else:
                loss_tensor.backward()
            
        if self.grad_acc_steps > 1:
            loss = loss / self.grad_acc_steps
        if ~(loss_nan):
            backward(loss)
        else:
            print("########### Nan Occur ###############")
        
        return loss
    
    def update_model(self, loss_nan, model_name='default'):
        if not loss_nan:
            if self.opt['FP16']:
                self.grad_scaler.unscale_(self.optimizers[model_name])
                self.grad_scaler.step(self.optimizers[model_name])
            else:
                self.optimizers[model_name].step()

        self.optimizers[model_name].zero_grad()
        self.train_params['optim_steps'][model_name] += 1
        # self.lr_schedulers[model_name].step()    
        

    def train_step(self, batch):
        self.grad_acc_batches.append(batch) # support batch accumulation

        if self.is_gradient_accumulation_boundary():
            # set all modules and criteria into training mode
            for model_name in self.model_names:
                self.models[model_name].train()

            assert len(self.grad_acc_batches) == self.grad_acc_steps

            total_batch_sample = 0
            for batch_index, batch in enumerate(self.grad_acc_batches):

                loss_info, sample_size_info, extra_info, loss_nan = \
                    self.pipeline.forward_step(self,
                                            batch,
                                            self.grad_acc_batches,
                                            batch_index,
                                            is_distributed=self.distributed)
                if not loss_nan:
                    self.train_loss.update_iter(loss_info)
                    
                total_batch_sample += sample_size_info['num_samples']

            if not loss_nan:
                if self.opt['FP16']:
                    # Update GradScaler after an effective batch
                    self.grad_scaler.update()

            # update losses and item counts of an effective batch to the AverageMeters
            if self.distributed and self.opt['world_size'] > 1:
                total_batch_sample = torch.tensor(total_batch_sample).to(self.opt['device'])
                torch.distributed.all_reduce(total_batch_sample, torch.distributed.ReduceOp.SUM)
                total_batch_sample = total_batch_sample.item()

            self.train_params['total_batch_size'] += total_batch_sample
            self.grad_acc_batches = []

        self.train_params['num_updates'] += 1

    def train(self):
        """
        Training
        """
        self.init_train()
        current_optim_steps = self._get_and_validate_current_optim_steps()
        num_epochs = self.opt['SOLVER']['MAX_NUM_EPOCHS']
        # wandb_interval = self.opt.get('WANDB_INTERVAL',)

        best_perf = {"bbox": -1.0,
                     "segm": -1.0,
                     "hoi": -1.0}
        
        best_model = {"bbox": False,
                      "segm": False,
                      "hoi": False}
        
        best_mAP = {"bbox": 0.,
                    "segm": 0.,
                    "hoi": 0.}

        if self.opt.get('EVAL_AT_START', False):
            results = self._eval_on_set(self.save_folder)
            if self.opt['rank'] == 0:
                for name in results.keys():
                    if name == "coco_2017_val/coco":
                        for key in ['bbox', 'segm']:
                            best_mAP[key] = results[name][key]['AP']
                            if self.opt['WANDB']:
                                wandb.log({f"seg_{key}_mAP": best_mAP[key]})
                    
                    if name == "vcoco_val/vcoco" or name == "hico_val/hico":
                        if self.opt['WANDB']:
                            hoi_mAP = best_mAP["hoi"] * 100
                            wandb.log({"hoi_mAP_all": hoi_mAP})
                            
        train_prev_logged_time = datetime.now()

        for epoch in range(self.train_params['start_epoch_idx'], num_epochs): 
            self.train_params['current_epoch_idx'] = epoch
            logger.info(f"Start epoch: {epoch} training.")
            epoch_start_time = datetime.now()
            for batch_idx, batch in enumerate(self.train_dataloaders):
                if self.train_params['current_epoch_idx'] == self.train_params['start_epoch_idx']:
                    if batch_idx < self.train_params['start_batch_idx']: # skip the first few batches for resuming
                        continue

                self.train_params['current_batch_idx'] = batch_idx
                prev_optim_steps = current_optim_steps
                prev_total_batch_size = self.train_params['total_batch_size']

                # update
                self.prev_optim_steps = prev_optim_steps
                self.train_step(batch)

                current_optim_steps = self._get_and_validate_current_optim_steps()
                
                # logging
                if prev_optim_steps != current_optim_steps:  # an optimizer update was made
                    log_first = self.opt.get("LOG_FIRST", 10)
                    log_every = self.opt.get("LOG_EVERY", 100)
                    if (current_optim_steps % log_every == 0) or (epoch == 0 and current_optim_steps <= log_first): # print logging

                        last_lr = {}
                        for module_name in self.model_names:
                            last_lr[module_name] = self.lr_schedulers[module_name].optimizer.param_groups[-1]['lr']

                        train_time_delta = (datetime.now() - train_prev_logged_time).total_seconds()
                        train_prev_logged_time = datetime.now()
                        MB = 1024.0 * 1024.0
                        memory = torch.cuda.max_memory_allocated() / MB

                        if self.opt['rank'] == 0:
                            if self.opt['WANDB'] :
                                # log for wandb
                                wandb.log({"learning rate": list(last_lr.values())[-1]}, step=self.prev_optim_steps)
                                # wb_loss_info = {key: obj.val for key, obj in self.train_loss.losses.items()}
                                wb_loss_info = {}
                                
                                for key, obj in self.train_loss.losses.items():
                                    contains_number = bool(re.search(r'\d', key))
                                    if contains_number: continue
                                    wb_loss_info.update({key + "_avg": obj.avg})
                                wandb.log(wb_loss_info, step=self.prev_optim_steps)

                            # log for terminal
                            logger.info(f"epochs[{epoch:6}/{num_epochs}] optim steps[{current_optim_steps:.0f}] "
                                        f"batch idx[{batch_idx+1}/{self.dataset_length}] "
                                        f"learning rate[{', '.join([f'{key}: {val:.5e}' for key, val in last_lr.items()])}] "
                                        f"train loss[{', '.join([f'{key}: {obj.val:.5f}/{obj.avg:.5f}' for key, obj in self.train_loss.losses.items()])}] "
                                        # f"total_loss[{total_loss:.5f}/{total_loss_avg:.5f} "
                                        f"items per batch[{self.train_params['total_batch_size'] - prev_total_batch_size}] "
                                        f"items per second[{(self.train_params['total_batch_size'] - prev_total_batch_size) / train_time_delta:.2f}] "
                                        f"total items[{self.train_params['total_batch_size']}] "
                                        f"mini batches[{self.train_params['num_updates']:6}] "
                                        f"memory[{memory:.0f}] "
                                        f"epoch remaining[{str((datetime.now() - epoch_start_time) / (batch_idx + 1) * (self.train_params['updates_per_epoch'] - batch_idx - 1)).split('.')[0]}]")

                # evaluate and save ckpt every epoch
                # if batch_idx + 1 == 11:
                if batch_idx + 1 == self.train_params['updates_per_epoch']:
                    self.save_checkpoint(self.train_params['num_updates'])
                    results = self._eval_on_set(self.save_folder)
                    # if self.opt['rank'] == 0 and self.opt['WANDB']:
                    #     wandb.log(results)

                    if self.opt['rank'] == 0:
                        for name in results.keys():
                            if name == "vcoco_val/vcoco" or name == "hico_val/hico" or "hico" in name:
                                best_mAP["hoi"] = results[name]['mAP']
                                if self.opt['WANDB']:
                                    hoi_mAP = best_mAP["hoi"] * 100
                                    wandb.log({"hoi_mAP_all": hoi_mAP})
                                    
                                if best_mAP["hoi"] > best_perf["hoi"]:
                                    best_perf["hoi"] = best_mAP["hoi"]
                                    best_model["hoi"] = True
                                else:
                                    best_model["hoi"] = False
                                if best_model["hoi"]:
                                    logger.info(f"HOI: {epoch} Epoch is best!")
                            
                            if name == "coco_2017_val/coco":
                                for key in ['bbox', 'segm']:
                                    best_mAP[key] = results[name][key]['AP']

                                    if self.opt['WANDB']:
                                        wandb.log({f"seg_{key}_mAP": best_mAP[key]})
                                        
                                    if best_mAP[key] > best_perf[key]:
                                        best_perf[key] = best_mAP[key]
                                        best_model[key] = True
                                    else:
                                        best_model[key] = False

                                    if best_model[key]:
                                        logger.info(f"SEG {key}: {epoch} Epoch is best!")

                    break

            self.lr_schedulers['default'].step()
            logger.info(f"This epoch takes {datetime.now() - epoch_start_time}")
            logger.info(f"PROGRESS: {100.0 * (epoch + 1) / num_epochs:.2f}%")
            logger.info(f"Config files are at {self.opt['conf_files']}")