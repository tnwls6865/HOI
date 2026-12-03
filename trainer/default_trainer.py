# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------

from datetime import datetime
import os
import sys
import importlib
import wandb
import re
import logging
import torch
from copy import deepcopy

from .distributed_trainer import DistributedTrainer
from .utils_trainer import UtilsTrainer
from .utils.misc import *

logger = logging.getLogger(__name__)

class DefaultTrainer(UtilsTrainer, DistributedTrainer):

    def __init__(self, opt):
        """
        Set up the task the model is being trained for.
        """
        super().__init__(opt)
        base_name = 'base_dir'
        base_path =  os.path.join(self.opt['base_path'], '__init__.py')
        spec = importlib.util.spec_from_file_location(base_name, base_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[base_name] = module
        spec.loader.exec_module(module)
        logger.info(f"Imported {base_name} at base_path {self.opt['base_path']}")

        pipeline_module = importlib.import_module(f"base_dir.pipeline.{self.opt['PIPELINE']}")
        pipeline_class = getattr(pipeline_module, self.opt['PIPELINE'])
        logger.info(f"Pipeline for training: {self.opt['PIPELINE']}")
        self.pipeline = pipeline_class(self.opt)

    def eval(self, ):
        logger.info('-----------------------------------------------')
        logger.info("Evaluating model ... ")
        self.mode = "eval"

        # self.model_names, self.raw_models, self.criteria = self.pipeline.set_up_model()
        self.raw_models = self.pipeline.initialize_model()
        self.model_names = self.raw_models.keys()

        # move models to the device
        for module_name in self.model_names:
            self.raw_models[module_name].to(self.opt['device'])

        # load model during evaluation
        if self.opt['WEIGHT'] and os.path.isfile(self.opt['RESUME_FROM']):
            model_path = self.opt['RESUME_FROM'] 
            self.load_model(model_path, self.opt.get('LOAD_ONLY_ENCODER', True), load_all_params=True)
        else:
            raise ValueError(f"Model not found: {model_path}")

        results = self._eval_on_set(self.save_folder)
        return results

    def _eval_on_set(self, save_folder):
        logger.info(f"Evaluation start ...")
        if self.opt['FP16']:
            from torch.cuda.amp import autocast
            with autocast():
                results = self.pipeline.evaluate_model(self, save_folder)
        else:        
            results = self.pipeline.evaluate_model(self, save_folder)
        if self.opt['rank'] == 0:
            logger.info(results)
        return results

    def compute_loss(self, forward_func, batch):

        def forward(func, trainer, batch):
            if self.opt['FP16']:
                from torch.cuda.amp import autocast
                with autocast():
                    loss = func(trainer, batch)
            else:
                loss = func(trainer, batch)
            return loss

        loss = forward(forward_func, self, batch)
        return loss

    def backward_loss(self, loss, model_names=['default']):  # noqa: E252

        def backward(loss_tensor):
            if self.opt['FP16']:
                self.grad_scaler.scale(loss_tensor).backward()
            else:
                loss_tensor.backward()
            
        if self.grad_acc_steps > 1:
            loss = loss / self.grad_acc_steps
            
        backward(loss)
        return loss

    def update_model(self, model_name='default'):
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

                loss_info, sample_size_info, extra_info = \
                    self.pipeline.forward_step(self,
                                            batch,
                                            self.grad_acc_batches,
                                            batch_index,
                                            is_distributed=self.distributed)

                self.train_loss.update_iter(loss_info)
                total_batch_sample += sample_size_info['num_samples']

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
        
    def init_train(self):
        self.mode = "train"
        logger.info('-------------------------------------------------------')
        logger.info("Training on rank: {}".format(self.opt['rank']))

        self.raw_models = self.pipeline.initialize_model()
        self.model_names = list(self.raw_models.keys())

        # move models to the device
        for module_name in self.model_names:
            self.raw_models[module_name].to(self.opt['device'])

        self.train_dataloaders = self.pipeline.get_dataloaders(self, 'train', is_evaluation=False)
        self.dataset_length = len(self.train_dataloaders)
        self.train_params = {
                             "updates_per_epoch": len(self.train_dataloaders),
                             "total_batch_size": 0,
                             "num_updates": 0,
                             "optim_steps": {module_name: 0 for module_name in self.model_names},
                             "start_epoch_idx": 0,
                             "start_batch_idx": 0,
                             "current_epoch_idx": 0,
                             "current_batch_idx": 0,
                             "resume_epoch_idx": 0, 
                             }

        self.train_loss = LossMeter()
        self.grad_acc_batches = []

        if self.opt['CUDA']:
            torch.cuda.empty_cache()

        if self.opt.get('LAYER_LR_SCHEDULE',False):
            self.create_optimizer_and_scheduler_lr_schedule_per_layer()
        else:
            self.create_optimizer_and_scheduler()
        
        self.models = {model_name: self.raw_models[model_name] for model_name in self.model_names}

        if self.opt['FP16']:
            from torch.cuda.amp import GradScaler
            self.grad_scaler = GradScaler()
            logger.warning("PyTorch AMP GradScaler initialized.")

        if self.distributed:
            self._initialize_ddp()

        if self.opt.get('WEIGHT', False):
            self.load_weight(self.opt['RESUME_FROM'], must_exist=True, load_only_encoder=self.opt.get('LOAD_ONLY_ENCODER', True), load_all_params=self.opt.get('LOAD_ALL_PARAMS', False))
        if self.opt.get('RESUME', False):
            self.load_checkpoint(self.opt['RESUME_FROM'], must_exist=True)
            print("start_epoch_idx : ", self.train_params['start_epoch_idx'])
            print("self.lr_schedulers['default']", self.lr_schedulers['default'].base_lrs, self.lr_schedulers['default'].last_epoch)
            # for _ in range(self.train_params['start_epoch_idx']):
            #     if _%2==0:
            #         continue
            #     self.lr_schedulers['default'].step()
            
        ######################
        # Start the main loop
        ######################
        if self.opt['rank'] == 0:
            # Train!
            logger.info("***** Running training *****")
            logger.info(f"  Num of GPUs = {self.opt['world_size']}")
            logger.info(f"  Num Epochs = {self.opt['SOLVER']['MAX_NUM_EPOCHS']}")
            logger.info(f"  Num of Mini Batches per Epoch = {self.train_params['updates_per_epoch']}")
            logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {self.opt['SOLVER']['MAX_NUM_EPOCHS'] * self.train_params['updates_per_epoch']}")
            logger.info(f"  Gradient Accumulation steps = {self.grad_acc_steps}")
            logger.info(f"  Total optimization steps = {self.opt['SOLVER']['MAX_NUM_EPOCHS'] * self.train_params['updates_per_epoch'] // self.grad_acc_steps}")

        if self.opt['rank'] == 0 and self.opt['WANDB']:
            for model_name in self.model_names:
                wandb.watch(self.models[model_name])

    def train(self):
        """
        Training
        """
        self.init_train()
        current_optim_steps = self._get_and_validate_current_optim_steps()
        num_epochs = self.opt['SOLVER']['MAX_NUM_EPOCHS']
        # wandb_interval = self.opt.get('WANDB_INTERVAL',)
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

        best_perf = {"bbox": -1.0,
                     "segm": -1.0,
                     "hoi": -1.0}
        
        best_model = {"bbox": False,
                      "segm": False,
                      "hoi": False}
        
        best_mAP = {"bbox": 0.,
                    "segm": 0.,
                    "hoi": 0.}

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
                            if name == "vcoco_val/vcoco" or name == "hico_val/hico":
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