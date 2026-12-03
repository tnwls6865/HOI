# Seg2HOI from Mask-DINO

Juhan Park, Kyungjae Lee, Jungchan Cho

## Overview

V-COCO HOI detection. The reported model freezes MaskDINO Swin-L and trains the HOI decoder. The V-COCO test split has 4,946 images.

The reported score is the official evaluator result:

`Average Role [scenario_1] AP = 70.73, omitting the action "point"`

| Model | Backbone | Epoch | Role AP |
| --- | --- | --- | --- |
| Seg2HOI Swin-L (pos2) | MaskDINO Swin-L | 49 | 70.73 |

Direct Python dependencies and their versions are listed in `OpenSW_List.txt`.

## 과제 설명: 에이전트 입력 - 인간-객체 상호작용

![Seg2HOI 구조](images/architecture.png)

Human-Object Interaction(HOI) 인식은 장면 속 사람과 물체 그리고 둘 사이의 행동을 함께 찾는 기술이다. 에이전트가 장면을 행동 수준에서 이해하는 데 쓰인다.

본 과제에서는 사전학습된 segmentation foundation model(MaskDINO) 위에 HOI Decoder를 연결한 Seg2HOI 프레임워크를 개발하였다. Foundation model은 고정하고 HOI Decoder만 학습한다. 모델은 사람과 물체의 box, 행동 class, 상호작용 영역 mask를 함께 예측한다.

HOI 데이터셋에는 상호작용 영역에 대한 mask 주석이 없다. 그래서 foundation model이 예측한 사람과 물체의 mask를 합쳐 pseudo label로 사용한다.

학습과 평가는 V-COCO 벤치마크에서 수행하였다.

## Installation

Use the prepared conda environment:

```sh
cd /home/user_cau/ETRI2026/HOI2026
conda activate hoi_2026
```

To create the environment again:

```sh
cd /home/user_cau/ETRI2026/HOI2026

conda create -n hoi_2026 -c conda-forge python=3.9 pip ninja cmake cython numpy=1.26 scipy -y
conda activate hoi_2026

pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

python -m pip install 'git+https://github.com/facebookresearch/detectron2.git@a2f4a8771ab77e8411c26b27f24f9489a28a2453'
python -m pip install -r requirements.txt

cd seg2hoi/body/encoder/ops
sh make.sh
cd ../../../../

ln -sfn /home/user_cau/taeheon_ws/ETRI/detectron2_datasets/v-coco datasets/v-coco
ln -sfn /home/user_cau/taeheon_ws/ETRI/Seg2HOI/data data
```

`hoi_2026` uses Python 3.9.23 and the cu121 PyTorch wheel. `detectron2` reports version 0.6 and is the git commit `a2f4a877`. Package versions for the open-source list are in `OpenSW_List.txt`.

## Dataset

`datasets/v-coco` is a symlink to the prepared V-COCO directory:

```
/home/user_cau/ETRI2026/HOI2026/datasets/v-coco
  -> /home/user_cau/taeheon_ws/ETRI/detectron2_datasets/v-coco
```

`data` is a symlink to the checkpoint directory:

```
/home/user_cau/ETRI2026/HOI2026/data
  -> /home/user_cau/taeheon_ws/ETRI/Seg2HOI/data
```

The dataset root read by the code is `DETECTRON2_DATASETS`. In this environment it is `/home/user_cau/taeheon_ws/ETRI/detectron2_datasets`.

```
Seg2HOI
 |─ datasets
 │   └─ v-coco
 |       |─ annotations
 |       |   |─ trainval_vcoco.json
 |       |   |─ test_vcoco.json
 |       |   └─ corre_vcoco.npy
 |       |─ data
 |       |   |─ instances_vcoco_all_2014.json
 |       |   |─ splits
 |       |   |   └─ vcoco_test.ids
 |       |   └─ vcoco
 |       |       └─ vcoco_test.json
 |       |─ images
 |       |   |─ train2014
 |       |   └─ val2014
 |       |─ prior.pickle
 |       └─ vsrl_eval.py
```

Training uses `vcoco_train` (`images/train2014`, `annotations/trainval_vcoco.json`): 5,400 images. Testing uses `vcoco_val` (`images/val2014`, `annotations/test_vcoco.json`): 4,946 images. Both splits use 29 verb classes and 80 object categories. Boxes are `[x1, y1, x2, y2]`.

## Features

- MaskDINO Swin-L stays frozen, and an HOI decoder is trained on top of it.
- The reported run uses decoder `seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2`.
- Official V-COCO Role AP is computed with `POSTPROCESS.OFFICIAL.USE True`. The reported number omits the action `point` in scenario 1.

## Training

MaskDINO Swin-L is frozen. Only the HOI decoder is trained. The config allows 60 epochs. The reported checkpoint is epoch 49, iteration 33075. Training uses 4 GPUs and a total batch size of 8.

```sh
cd /home/user_cau/ETRI2026/HOI2026
conda activate hoi_2026

mkdir -p ckpts
wget https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_swinl_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask52.3ap_box59.0ap.pth \
  -O ckpts/maskdino_swinl_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask52.3ap_box59.0ap.pth
```

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4 entry.py train \
  --conf_files configs/seg2hoi/seg2hoi_vcoco_swint_large_v20_1_4_backbone_residual_long_renew_align_final.yaml \
  --overrides \
  FP16 False \
  WANDB True \
  WEIGHT true \
  RESUME_FROM ckpts/maskdino_swinl_50ep_300q_hid2048_3sd1_instance_maskenhanced_mask52.3ap_box59.0ap.pth \
  VCOCO.TEST.BATCH_SIZE_TOTAL 16 \
  VCOCO.TRAIN.BATCH_SIZE_TOTAL 8 \
  SAVE_DIR data/output/seg2hoi_decoder_swinT_v21_1_4_renew_output_align_revise_please4_upgrade_pos2 \
  VCOCO.INPUT.EVAL_LOAD_WITH_PAD False \
  MODEL.DECODER.NAME seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2 \
  MODEL.DECODER.COST_SUB_BOX_WEIGHT 2.5 \
  MODEL.DECODER.DROP_RATE 0.3 \
  SOLVER.WEIGHT_DECAY 0.0001 \
  MODEL.DECODER.DO_SUB_CLS_LOSS False \
  MODEL.DECODER.DO_INTERSECTION_MASK_LOSS False
```

## Evaluation

Single GPU. This command loads the epoch-49 checkpoint and runs official V-COCO evaluation before training. `SOLVER.MAX_NUM_EPOCHS 0` keeps the training loop from running.

```sh
cd /home/user_cau/ETRI2026/HOI2026
conda activate hoi_2026
```

```sh
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 entry.py train \
  --conf_files configs/seg2hoi/seg2hoi_vcoco_swint_large_v20_1_4_backbone_residual_long_renew_align_final.yaml \
  --overrides \
  FP16 False \
  WANDB false \
  WEIGHT true \
  LOAD_ALL_PARAMS true \
  LOAD_ONLY_ENCODER false \
  RESUME_FROM data/output/seg2hoi_decoder_swinT_v21_1_4_renew_output_align_revise_please4_upgrade_pos2/00033075_66_31_AP/default/model_state_dict.pt \
  VCOCO.TEST.BATCH_SIZE_TOTAL 4 \
  VCOCO.TRAIN.BATCH_SIZE_TOTAL 1 \
  SAVE_DIR data/output/seg2hoi_decoder_v21_1_4_renew_output_align_revise_please4_upgrade_pos2_fp32_eval \
  MODEL.DECODER.MULTIPLE_HUMAN_KEY True \
  EVAL_AT_START true \
  POSTPROCESS.OFFICIAL.USE True \
  MODEL.DECODER.NAME seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2 \
  VCOCO.INPUT.EVAL_LOAD_WITH_PAD True \
  SOLVER.MAX_NUM_EPOCHS 0 \
  MODEL.DECODER.DO_SUB_CLS_LOSS False
```

Reported result:

```
Average Role [scenario_1] AP = 70.73, omitting the action "point"
```

| Model | Role AP | Checkpoint |
| --- | --- | --- |
| Seg2HOI Swin-L (pos2) | 70.73 | `data/output/seg2hoi_decoder_swinT_v21_1_4_renew_output_align_revise_please4_upgrade_pos2/00033075_66_31_AP/default/model_state_dict.pt` |

## File tree

```
HOI2026
  ├── ckpts
  ├── configs
  ├── CONTRIBUTING.md
  ├── data
  │   └── output
  │       └── seg2hoi_decoder_swinT_v21_1_4_renew_output_align_revise_please4_upgrade_pos2
  │           └── 00033075_66_31_AP
  │               └── default
  │                   └── model_state_dict.pt
  ├── datasets
  │   └── v-coco
  ├── entry.py
  ├── LICENSE
  ├── NOTICE.md
  ├── OpenSW_List.txt
  ├── README.md
  ├── requirements.txt
  ├── seg2hoi
  ├── trainer
  └── 공개 라이선스 원문 관련 고지문.txt
```

## License

Code written for this project is released under the Apache License, Version 2.0. See [LICENSE](LICENSE).

Copyright (c) 2024-2026 ETRI

This repository also contains source from MaskDINO, Detectron2, Mask2Former, and Deformable DETR, which are under the Apache License, Version 2.0, and from X-Decoder and Swin Transformer, which are under the MIT License. See [NOTICE.md](NOTICE.md) and [공개 라이선스 원문 관련 고지문.txt](공개%20라이선스%20원문%20관련%20고지문.txt).

## Citing Mask DINO

```BibTeX
@misc{li2022mask,
      title={Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation},
      author={Feng Li and Hao Zhang and Huaizhe xu and Shilong Liu and Lei Zhang and Lionel M. Ni and Heung-Yeung Shum},
      year={2022},
      eprint={2206.02777},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

```BibTeX
@misc{zhang2022dino,
      title={DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection},
      author={Hao Zhang and Feng Li and Shilong Liu and Lei Zhang and Hang Su and Jun Zhu and Lionel M. Ni and Heung-Yeung Shum},
      year={2022},
      eprint={2203.03605},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}

@inproceedings{li2022dn,
      title={Dn-detr: Accelerate detr training by introducing query denoising},
      author={Li, Feng and Zhang, Hao and Liu, Shilong and Guo, Jian and Ni, Lionel M and Zhang, Lei},
      booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
      pages={13619--13627},
      year={2022}
}

@inproceedings{
      liu2022dabdetr,
      title={{DAB}-{DETR}: Dynamic Anchor Boxes are Better Queries for {DETR}},
      author={Shilong Liu and Feng Li and Hao Zhang and Xiao Yang and Xianbiao Qi and Hang Su and Jun Zhu and Lei Zhang},
      booktitle={International Conference on Learning Representations},
      year={2022},
      url={https://openreview.net/forum?id=oMI9PjOb9Jl}
}
```

## Acknowledgement

* [MaskDINO](https://github.com/IDEA-Research/MaskDINO)
* [Mask2Former](https://github.com/facebookresearch/Mask2Former)
* [DINO](https://github.com/IDEA-Research/DINO)
* [Detectron2](https://github.com/facebookresearch/detectron2)
* [X-Decoder](https://github.com/microsoft/X-Decoder)
* [Swin Transformer](https://github.com/microsoft/Swin-Transformer)
* [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR)

## 용역과제 수행

Juhan Park, Kyungjae Lee, Jungchan Cho
