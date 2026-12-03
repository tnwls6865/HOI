# HOI Instruction

V-COCO HOI detection 공인인증 평가용 안내입니다.  
보고 수치는 official evaluator의 `Average Role [scenario_1] AP = 70.73, omitting the action "point"` 입니다.

## 1. 학습 데이터와 테스트 데이터의 구성 및 위치

데이터 root는 환경변수 `DETECTRON2_DATASETS` 입니다. 현재 값은 아래와 같습니다.

```
/home/user_cau/taeheon_ws/ETRI/detectron2_datasets
```

repo 안의 `datasets/v-coco`는 위 경로의 `v-coco`로 연결된 symlink입니다.

```
/home/user_cau/ETRI2026/HOI2026/datasets/v-coco
  -> /home/user_cau/taeheon_ws/ETRI/detectron2_datasets/v-coco
```

config에서 학습/테스트 split 이름은 아래와 같습니다.

```python
# configs/seg2hoi/seg2hoi_vcoco_swint_large_v20_1_4_backbone_residual_long_renew_align_final.yaml  (188–192행)
DATASETS:
  TRAIN: ["vcoco_train"]
  TEST: ["vcoco_val"]
```

| 구분 | Dataset 이름 | 이미지 | Annotation | 구성 |
| --- | --- | --- | --- | --- |
| 학습 | `vcoco_train` | `v-coco/images/train2014` | `v-coco/annotations/trainval_vcoco.json` | 이미지 5,400장, HOI pair 25,810개, bbox 47,423개 |
| 테스트 | `vcoco_val` | `v-coco/images/val2014` | `v-coco/annotations/test_vcoco.json` | 이미지 4,946장, HOI pair 23,209개, bbox 42,999개 |

공통 구성: verb class 29개, object category 80개. bbox 형식은 `[x1, y1, x2, y2]` 입니다.

이미지 폴더 자체는 COCO 2014 전체입니다. 학습과 테스트에서 실제로 읽는 이미지는 위 JSON에 적힌 파일만입니다.

```
v-coco/images/train2014   # COCO train2014 전체
v-coco/images/val2014     # COCO val2014 전체
```

테스트 시 official Role AP 계산에 추가로 사용하는 파일입니다.

```
v-coco/annotations/corre_vcoco.npy
v-coco/data/vcoco/vcoco_test.json
v-coco/data/instances_vcoco_all_2014.json
v-coco/data/splits/vcoco_test.ids          # image id 4,946개
```

split과 파일 매핑은 아래 코드에 고정되어 있습니다.

```python
# datasets/registration/register_vcoco_dataset.py  (8–24행)
_PREDEFINED_SPLITS_VCOCO_CAPTION = {
    "vcoco_train": (
        "v-coco/images/train2014",
        "v-coco/annotations/trainval_vcoco.json",
        ...
    ),
    "vcoco_val": (
        "v-coco/images/val2014",
        "v-coco/annotations/test_vcoco.json",
        "v-coco/annotations/corre_vcoco.npy",
        "v-coco/data/vcoco/vcoco_test.json",
        "v-coco/data/instances_vcoco_all_2014.json",
        "v-coco/data/splits/vcoco_test.ids",
    ),
}
```

제출 checkpoint 위치입니다.

```
data/output/seg2hoi_decoder_swinT_v21_1_4_renew_output_align_revise_please4_upgrade_pos2/00033075_66_31_AP/default/model_state_dict.pt
```

`data`는 아래 경로의 symlink입니다.

```
/home/user_cau/ETRI2026/HOI2026/data
  -> /home/user_cau/taeheon_ws/ETRI/Seg2HOI/data
```

## 2. 관련 코드 파일과 주요 코드의 행 위치

| 역할 | 파일 | 행 |
| --- | --- | --- |
| 실행 진입점 | `entry.py` | 22–57 |
| config 로드 | `utils/arguments.py` | 50 |
| 학습/테스트 split 지정 | `configs/seg2hoi/seg2hoi_vcoco_swint_large_v20_1_4_backbone_residual_long_renew_align_final.yaml` | 188–192, 251–261, 306–310 |
| Dataset 등록 | `datasets/registration/register_vcoco_dataset.py` | 8–33, 35–53, 92–118 |
| 학습 DataLoader | `datasets/build.py` | 417–424, 507–538 |
| 테스트 DataLoader | `datasets/build.py` | 468–503 |
| official evaluator 선택 | `datasets/build.py` | 592–601 |
| 이미지/annotation 변환 | `datasets/dataset_mappers/vcoco_dataset_mapper.py` | 55–132, 254–331 |
| 모델 생성, official postprocess 선택 | `seg2hoi/architectures/seg2hoi_model.py` | 287–303, 709–721 |
| HOI decoder | `seg2hoi/body/decoder/seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2.py` | 23 |
| loss | `seg2hoi/modules/criterion.py` | 322, 435, 503, 588, 609, 705 |
| backbone/encoder freeze | `trainer/seg2hoi_trainer.py` | 72–88, 167–183 |
| weight 로드 | `trainer/default_trainer.py` | 203–204 |
| weight 로드 | `trainer/utils_trainer.py` | 136–138 |
| 학습 loop, 시작 시 평가 | `trainer/seg2hoi_trainer.py` | 455–477, 493–557 |
| 학습 step | `pipeline/Seg2HOIPipeline.py` | 52–80, 87–134 |
| 테스트 inference | `pipeline/Seg2HOIPipeline.py` | 136–221 |
| Role AP 계산 | `datasets/evaluation/official_vcoco_evaluation.py` | 94–99, 246–247, 316–325, 369–379 |

## 3. 각 코드 구간의 역할과 내용

### 3.1 실행 진입점

```python
# entry.py  (22–57행)
def main(args=None):
    opt, cmdline_args = load_opt_command(args)
    command = cmdline_args.command
    ...
    if opt['TRAINER'] == 'seg2hoi':
        from trainer import Seg2HOI_Trainer as Trainer
    trainer = Trainer(opt)
    if command == "train":
        trainer.train()
    elif command == "evaluate":
        trainer.eval()
```

`entry.py train`이 config와 override를 읽고 `Seg2HOI_Trainer`를 만듭니다.  
공인인증 테스트도 `train` 명령으로 실행합니다. `SOLVER.MAX_NUM_EPOCHS 0`이라 학습 loop는 돌지 않고, `EVAL_AT_START true`로 평가만 수행합니다.

### 3.2 Dataset 등록과 로드

```python
# datasets/registration/register_vcoco_dataset.py  (35–53행)
def load_vcoco_json(image_root, anno_file):
    ...
    for idx, v in enumerate(vcoco_anns):
        record["file_name"] = os.path.join(image_root, v["file_name"])
        ...
        anno["bbox_mode"] = BoxMode.XYXY_ABS
```

```python
# datasets/registration/register_vcoco_dataset.py  (117–118행)
_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_vcoco(_root)
```

JSON의 `file_name`을 이미지 root에 붙여 절대 경로로 만들고, bbox를 `XYXY_ABS`로 표시합니다.  
`vcoco_val`에는 official 평가용 annotation 경로도 metadata로 붙습니다.

### 3.3 학습 DataLoader와 테스트 DataLoader

```python
# datasets/build.py  (417–424행)
def get_config_from_name(cfg, dataset_name):
    elif "vcoco" in dataset_name:
        cfg.update(cfg["VCOCO"])
```

```python
# datasets/build.py  (536–538행)
elif mapper_name == "vcoco":
    mapper = VCOCODatasetMapper(cfg, True)
    loaders["vcoco"] = build_detection_train_loader(cfg, dataset_name, mapper=mapper)
```

```python
# datasets/build.py  (487–488행)
elif "vcoco_val" == dataset_name:
    mapper = VCOCODatasetMapper(cfg, False, crop_gen=cfg['INPUT']['CROP']['ENABLED'])
```

학습은 `vcoco_train`에 `VCOCODatasetMapper(is_train=True)`를 사용합니다.  
테스트는 `vcoco_val`에 `VCOCODatasetMapper(is_train=False)`를 사용합니다.  
dataset 이름이 `vcoco`를 포함하면 config의 `VCOCO` 블록이 적용됩니다.

### 3.4 이미지와 annotation 변환

```python
# datasets/dataset_mappers/vcoco_dataset_mapper.py  (64–93행)
if is_train:
    ...
    if enable_scale:
        augmentation.extend([
            seg2hoi_T.ResizeScale(...),
            seg2hoi_T.FixedSizeCrop(crop_size=(image_size, image_size)),
        ])
```

```python
# datasets/dataset_mappers/vcoco_dataset_mapper.py  (118–131행)
if not eval_load_with_pad:
    augmentation.extend([T.Resize((image_size, image_size))])
else:
    augmentation.extend([
        seg2hoi_T.ResizeLargestEdge(image_size, image_size),
        T.FixedSizeCrop(crop_size=(image_size, image_size)),
    ])
```

```python
# datasets/dataset_mappers/vcoco_dataset_mapper.py  (307–330행)
if not self.is_train:
    valid_instances = self._get_valid_instances(dataset_dict)
    dataset_dict["instances"] = valid_instances
    return dataset_dict
...
dataset_dict["hoi_instances"] = self._annotations_to_hoi_instances(...)
```

학습 때는 scale, crop, flip을 적용하고 HOI annotation을 `hoi_instances`로 만듭니다.  
테스트 때는 augmentation을 적용하지 않습니다. 공인인증 테스트는 `VCOCO.INPUT.EVAL_LOAD_WITH_PAD True`라서 긴 변을 `IMAGE_SIZE`(1024)에 맞춘 뒤 padding합니다.

### 3.5 모델 구성과 freeze

```python
# seg2hoi/architectures/seg2hoi_model.py  (287–303행)
backbone = build_backbone(cfg)
seg_hoi_head = build_seg2hoi_head(cfg, backbone.output_shape())
...
if cfg["POSTPROCESS"]["OFFICIAL"]["USE"]:
    hoi_postprocessors = OfficialPostProcessHOI(...)
```

```python
# trainer/seg2hoi_trainer.py  (72–88행)
fix_param = self.opt['SOLVER'].get('FIX_PARAM',{})
ignore_fix = self.opt['SOLVER'].get('IGNORE_FIX',[])
...
if key in name and value == True:
    param.requires_grad = False
```

모델은 Swin-L backbone, deformable encoder, HOI decoder로 구성됩니다.  
decoder 이름은 `seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2` 입니다.

```python
# seg2hoi/body/decoder/seg2hoi_decoder_v21_1_4_renew_output_align_revise4_hico_upgraded_pos2.py  (23–23행)
class Seg2HOIDecoderV21_1_4_renew_output_align(nn.Module):
```

학습 시 `SOLVER.FIX_PARAM`에 있는 backbone, encoder, pixel decoder, segmentation decoder는 `requires_grad = False`입니다.  
`SOLVER.IGNORE_FIX`에 있는 HOI decoder 모듈만 학습됩니다.  
optimizer는 `AdamW`, scheduler는 `MultiStepLR`, milestone은 epoch 40, 50입니다.

```python
# trainer/seg2hoi_trainer.py  (167–183행)
num_epoch = self.opt['SOLVER']['MAX_NUM_EPOCHS']
...
if cfg_solver["LR_SCHEDULER_NAME"] == "MultiStepLR":
    self.lr_schedulers[module_name] = torch.optim.lr_scheduler.MultiStepLR(
        self.optimizers[module_name],
        milestones=cfg_solver['LR_STEP'],
        gamma=cfg_solver['GAMMA'])
```

학습 초기 weight는 MaskDINO Swin-L checkpoint입니다. `WEIGHT true`, `LOAD_ALL_PARAMS false`로 이름이 맞는 weight만 로드합니다.

```python
# trainer/default_trainer.py  (203–204행)
if self.opt.get('WEIGHT', False):
    self.load_weight(..., load_all_params=self.opt.get('LOAD_ALL_PARAMS', False))
```

테스트는 `LOAD_ALL_PARAMS true`로 제출 checkpoint의 전체 weight를 로드합니다.

### 3.6 학습 step과 loss

```python
# pipeline/Seg2HOIPipeline.py  (87–114행)
def forward_step(...):
    batch = move_batch_to_device(batch, self._opt['device'])
    loss_dict = trainer.compute_loss(self.forward_func, batch)
    ...
    total_loss = sum(loss for loss in loss_dict.values())
```

```python
# pipeline/Seg2HOIPipeline.py  (130–131행)
trainer.backward_loss(total_loss, loss_nan, model_names=['default'])
trainer.update_model(loss_nan, model_name='default')
```

한 step에서 batch를 GPU로 옮기고 loss를 계산한 뒤 backward와 optimizer update를 수행합니다.

HOI loss는 `seg2hoi/modules/criterion.py`에 있습니다.

| 함수 | 행 | 내용 |
| --- | --- | --- |
| `loss_verb_labels` | 609 | verb classification loss |
| `loss_sub_obj_boxes` | 322 | subject / object box loss |
| `loss_masks` | 435 | union mask loss |
| `loss_intersection_masks` | 503 | intersection mask loss |
| `loss_sub_cls` | 588 | subject class loss. 이번 학습은 `DO_SUB_CLS_LOSS False` |
| `forward` | 705 | 위 loss를 모아 반환 |

```python
# trainer/seg2hoi_trainer.py  (493–557행)
for epoch in range(self.train_params['start_epoch_idx'], num_epochs):
    for batch_idx, batch in enumerate(self.train_dataloaders):
        self.train_step(batch)
        if batch_idx + 1 == self.train_params['updates_per_epoch']:
            self.save_checkpoint(self.train_params['num_updates'])
            results = self._eval_on_set(self.save_folder)
```

epoch가 끝날 때마다 checkpoint를 저장하고 validation을 수행합니다.  
제출 weight는 epoch 49 종료, iteration 33075에서 저장된 checkpoint입니다.

### 3.7 테스트 inference와 Role AP

```python
# trainer/seg2hoi_trainer.py  (476–477행)
if self.opt.get('EVAL_AT_START', False):
    results = self._eval_on_set(self.save_folder)
```

```python
# pipeline/Seg2HOIPipeline.py  (164–193행)
if 'vcoco' in dataset_label or 'hico' in dataset_label:
    task = "hoi"
...
outputs = model(batch, inference_task=task)
self.evaluator.process(batch, outputs)
```

```python
# seg2hoi/architectures/seg2hoi_model.py  (709–721행)
def evaluate_hoi(self, batched_inputs, ...):
    images = [(x - self.pixel_mean) / self.pixel_std for x in images]
    features = self.backbone(images.tensor)
    outputs, _ = self.seg_hoi_head(features, attn_mask=attn_masks, task=task)
```

테스트는 학습 전에 `vcoco_val` 전체를 HOI task로 inference합니다.  
`POSTPROCESS.OFFICIAL.USE True`이면 official postprocess와 official evaluator를 사용합니다.

```python
# datasets/build.py  (592–597행)
if evaluator_type == "vcoco":
    if cfg["POSTPROCESS"]["OFFICIAL"]["USE"]:
        evaluator_list.append(OfficialVCOCOEvaluator(...))
```

```python
# datasets/evaluation/official_vcoco_evaluation.py  (94–99행)
def evaluate(self, ovr_thresh=0.5, eval_types=['scenario_1', 'scenario_2']):
    for eval_type in eval_types:
        map['AP_{}'.format(eval_type)] = self._do_role_eval(..., eval_type=eval_type)
```

```python
# datasets/evaluation/official_vcoco_evaluation.py  (316–325행)
if eval_type == 'scenario_1':
    if np.all(role_boxes[j, :] == 0.0) or np.all(np.isnan(role_boxes[j, :])):
        ov_role = 1.0
    else:
        ov_role = 0.0
elif eval_type == 'scenario_2':
    ov_role = 1.0
```

```python
# datasets/evaluation/official_vcoco_evaluation.py  (374–379행)
print('Average Role [%s] AP = %.2f'%(eval_type, np.nanmean(role_ap) * 100.00))
...
role_ap[-3][0] = np.nan # remove point_inst
print('Average Role [%s] AP = %.2f, omitting the action "point"'%(eval_type, np.nanmean(role_ap) * 100.00))
```

person box와 role box의 IoU가 0.5 이상이면 true positive입니다.  
`scenario_1`은 object가 없는 action에서 object box를 예측하면 오답으로 처리합니다.  
보고 수치는 `scenario_1`에서 action `point`를 제외한 Average Role AP입니다.
