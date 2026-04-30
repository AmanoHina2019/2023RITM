from isegm.utils.exp_imports.default import *
MODEL_NAME = 'PtNet'
from isegm.model.point_flow.model import Bottleneck,PtNet

def main(cfg):
    model, model_cfg = init_model(cfg)
    train(model, cfg, model_cfg)


def init_model(cfg):
    model_cfg = edict()
    model_cfg.crop_size = (384, 384)
    model_cfg.num_max_points = 24

    model = PtNet(Bottleneck, [2, 3, 5, 2], replace_stride_with_dilation=[True, False, True], with_prev_mask=True, use_leaky_relu=True,
                    use_rgb_conv=False, use_disks=True, norm_radius=5)

    model.to(cfg.device)
    model.apply(initializer.XavierGluon(rnd_type='gaussian', magnitude=2.0))   # 递归地将函数fn应用到父模块的每个子模块
    # model.feature_extractor.load_pretrained_weights()

    return model, model_cfg


def train(model, cfg, model_cfg):
    # cfg.batch_size = 28 if cfg.batch_size < 1 else cfg.batch_size
    cfg.batch_size=2
    cfg.val_batch_size = cfg.batch_size
    crop_size = model_cfg.crop_size

    loss_cfg = edict()    # loss函数，easydict
    loss_cfg.instance_loss = NormalizedFocalLossSigmoid(alpha=0.5, gamma=2)
    loss_cfg.instance_loss_weight = 1.2
    loss_cfg.semantic_loss=NormalizedFocalLossSigmoid(alpha=0.5,gamma=2)
    loss_cfg.semantic_loss_weight=0.8

    train_augmentator = Compose([     # 数据增强
        # UniformRandomResize(scale_range=(0.85, 1.10)),
        HorizontalFlip(),
        PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
        # RandomCrop(*crop_size),
        RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.15, 0.4), p=0.75),
        RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.75)
    ], additional_targets={"mask2":"mask"},p=1.0)   # Compose 可以把一些函数组织起来，上个函数的输出是下个函数的输入

    val_augmentator = Compose([
        PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
        # RandomCrop(*crop_size)
    ], p=1.0)

    points_sampler = MultiPointSampler(model_cfg.num_max_points, prob_gamma=0.8,   # 点击策略
                                       merge_objects_prob=0.15,
                                       max_num_merged_objects=2)

    # trainset = CocoDataset(
    #     cfg.COCO_PATH,
    #     split='train',
    #     augmentator=train_augmentator,
    #     min_object_area=1000,
    #     keep_background_prob=0.05,
    #     points_sampler=points_sampler,
    #     stuff_prob=0.70,
    #     epoch_len=30000
    # )

    # valset = CocoDataset(
    #     cfg.COCO_PATH,
    #     split='val',
    #     augmentator=val_augmentator,
    #     min_object_area=1000,
    #     keep_background_prob=0.05,
    #     points_sampler=points_sampler,
    #     epoch_len=2000
    # )

    trainset = SBDDataset(
        cfg.SBD_PATH,
        split='train',
        augmentator=train_augmentator,
        min_object_area=80,
        keep_background_prob=0.01,
        points_sampler=points_sampler,
        samples_scores_path='./assets/sbd_samples_weights.pkl',
        samples_scores_gamma=1.25
    )

    valset = SBDDataset(
        cfg.SBD_PATH,
        split='val',
        augmentator=val_augmentator,
        min_object_area=80,
        points_sampler=points_sampler,
        epoch_len=500
    )

    optimizer_params = {
        'lr': 1e-3, 'betas': (0.9, 0.999), 'eps': 1e-8
    }

    lr_scheduler = partial(torch.optim.lr_scheduler.MultiStepLR,    # 学习率的动态调整
                           milestones=[80, 115], gamma=0.1)
    trainer = ISTrainer(model, cfg, model_cfg, loss_cfg,
                        trainset, valset,
                        optimizer='adam',
                        optimizer_params=optimizer_params,
                        lr_scheduler=lr_scheduler,
                        checkpoint_interval=5,
                        image_dump_interval=200,
                        metrics=[AdaptiveIoU()],
                        max_interactive_points=model_cfg.num_max_points,
                        max_num_next_clicks=3)
    trainer.run(num_epochs=120)


# input 7
# input 5 output 2

# iter 3 2

# IOU 2

# tensorboard events

# att_module 强调instance 实验IOU