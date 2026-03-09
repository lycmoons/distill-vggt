import os
import logging
from torch.utils.data import DataLoader
from vggt.models.vggt import VGGT
from vggt.models.vggt_student import VGGTStudent
from training.data.distill_dataset import ScannetDistillDataset, collate_fn
from training.distill_trainer import DistillationTrainer


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
    
    # 训练配置
    TEACHER_MODEL_PATH = "/data/model"
    DATA_ROOT = "/data/vggt-main/scannet_2d"
    TRAIN_SPLIT = "/data/vggt-main/data_splits/scannet_train_scenes.json"
    CHECKPOINT_DIR = "/data/vggt-main/checkpoints_"
    NUM_EPOCHS = 30
    BATCH_SIZE = 2
    NUM_WORKERS = 4
    LR = 1e-4
    SAVE_EVERY = 5
    DEVICE_TEACHER = "cuda:0"
    DEVICE_STUDENT = "cuda:1"
    

    # 加载老师模型和学生模型，一开始默认都是在 GPU0 上
    logger.info(f"Loading teacher model from {TEACHER_MODEL_PATH}")
    teacher = VGGT.from_pretrained(TEACHER_MODEL_PATH)
    logger.info("Teacher model loaded")
    logger.info("Creating student model from teacher")
    student = VGGTStudent.from_teacher(teacher)
    logger.info("Student model created")

    # 创建数据加载器
    logger.info(f"Loading training data from {DATA_ROOT}")
    train_dataset = ScannetDistillDataset(
        data_root=DATA_ROOT,
        split_file=TRAIN_SPLIT,
        num_images_range=(2, 20),
        img_size=518,
        mode="crop"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        drop_last=True
    )
    logger.info(f"Training dataset: {len(train_dataset)} scenes")

    # 实例化训练器
    trainer = DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        train_loader=train_loader,
        device_teacher=DEVICE_TEACHER,
        device_student=DEVICE_STUDENT,
        lr=LR,
        save_dir=CHECKPOINT_DIR,
        log_interval=10
    )

    # 开始训练
    logger.info("Starting distillation training...")
    trainer.train(num_epochs=NUM_EPOCHS, save_every=SAVE_EVERY)
    logger.info("All done!")


if __name__ == "__main__":
    main()
