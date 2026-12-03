# --------------------------------------------------------
# X-Decoder -- Generalized Decoding for Pixel, Image, and Language
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Modified by Xueyan Zou (xueyan@cs.wisc.edu)
# --------------------------------------------------------
# Modified from X-Decoder https://github.com/microsoft/X-Decoder/tree/v2.0 by Daejong Jin.

import os
import sys
import torch
import logging
import wandb
import warnings
warnings.filterwarnings("ignore")

from utils.arguments import load_opt_command

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(args=None):
    '''
    [Main function for the entry point]
    1. Set environment variables for distributed training.
    2. Load the config file and set up the trainer.
    '''

    opt, cmdline_args = load_opt_command(args)
    command = cmdline_args.command

    if cmdline_args.user_dir:
        absolute_user_dir = os.path.abspath(cmdline_args.user_dir)
        opt['base_path'] = absolute_user_dir

    if opt['TRAINER'] == 'seg2hoi':
        from trainer import Seg2HOI_Trainer as Trainer
    else:
        assert False, "The trainer type: {} is not defined!".format(opt['TRAINER'])
    
    trainer = Trainer(opt)
    os.environ['TORCH_DISTRIBUTED_DEBUG']='DETAIL'

    if command == "train":
        if opt['rank'] == 0 and opt['WANDB']:
            model_name = opt["MODEL"]["NAME"] + "_" + opt["MODEL"]["TYPE"] + "_" + opt["MODEL"]["BACKBONE"]["NAME"]
            max_epoch = opt["SOLVER"]["MAX_NUM_EPOCHS"]
            scheduler = opt["SOLVER"]["LR_SCHEDULER_NAME"]
            # 내 key로 바꾸기 
            wandb.login(key=os.environ.get('WANDB_KEY'))
            wandb.init(
                config=opt,
                project="After_0128", # 내가 사용할 project 이름 설정하면 됨. 
                name=f'MODEL({model_name})_EPOCHS({max_epoch})_SCHEDULER({scheduler})_LOG_EVERY({opt["LOG_EVERY"]})',
            )
        trainer.train()
    elif command == "evaluate":
        trainer.eval()
    else:
        raise ValueError(f"Unknown command: {command}")

if __name__ == "__main__":
    main()
    sys.exit(0)