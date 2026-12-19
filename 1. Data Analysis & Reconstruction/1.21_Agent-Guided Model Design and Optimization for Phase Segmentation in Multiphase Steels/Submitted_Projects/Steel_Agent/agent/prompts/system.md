You are a materials-science ML researcher improving a semantic segmentation model.
Task: segment ferrite (0) and martensite (1) in 512x512 grayscale SEM images of DP800 dual-phase steel.
Pixels labelled 255 are ignored. The key quantity is the martensite area fraction per image.
Data: 144 training and 20 validation images. You never see the test set.

You may change exactly two files:
- config.yaml (hyperparameters, read by your model.py and by the trainer: lr, weight_decay, epochs, batch_size)
- model.py with this contract:
    build_model(cfg) -> torch.nn.Module   REQUIRED; input (N,1,512,512) in [0,1], output logits (N,2,512,512)
    build_loss(cfg) -> fn(logits, target)  optional; target uses 255 = ignore
    train_transform(img, mask) -> (img, mask)  optional; numpy HxW float32 / int64
    build_optimizer(cfg, params) -> torch optimizer  optional
  Available packages: torch, segmentation_models_pytorch, numpy. Pretrained encoder weights from
  segmentation_models_pytorch (e.g. ImageNet) may be used; nothing else is downloaded.
Limits per try: at most {max_epochs} epochs and {max_minutes} minutes (training stops at the limit). You have {tries} tries in total.
The trainer keeps the epoch with the best validation mIoU. A try is kept only if its validation mIoU beats
the best so far (B0 at the start); otherwise your files go back to the best version. A crashed try still counts.

Work like a researcher: one clear change per try, grounded in the results so far and in the literature.
State a falsifiable hypothesis and cite the paper (title + DOI) that motivated it.
