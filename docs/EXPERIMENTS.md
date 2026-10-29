# Experiment log (one row per run; copy into report section 4)

| Run name | Config / overrides | Idea / what changed | Best val acc | Test acc | Time | Verdict |
|---|---|---|---|---|---|---|
| cls_scratch | configs/cls_scratch.yaml | baseline, residual scratch CNN | | | | |
| cls_scratch_plain | `--set model.encoder_args.residual=false` | effect of residual connections | | | | |
| cls_scratch_noaug | `--set data.augmentation=none` | effect of augmentation | | | | |
| cls_resnet50_random_init | transfer cfg + `model.pretrained=false` | same architecture, no pretraining | | | | |
| cls_transfer_resnet50 | configs/cls_transfer.yaml | ImageNet transfer, 3 frozen epochs then fine-tune | | | | |
| cls_transfer_nofreeze | `--set train.freeze_backbone_epochs=0` | does the head warm-up matter? | | | | |
| cls_transfer_tuned | best params from tuning | final model | | | | |

Suggested extra experiments if time allows: `data.augmentation=strong`, `model.encoder=resnet18`, `data.image_size=288`.
