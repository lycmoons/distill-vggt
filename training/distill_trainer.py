import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from vggt.models.vggt import VGGT
from vggt.models.vggt_student import VGGTStudent
from training.data.distill_dataset import ScannetDistillDataset, collate_fn
from training.distill_loss import DistillationLoss


logger = logging.getLogger(__name__)


class DistillationTrainer:
    def __init__(
        self,
        teacher_model: VGGT,
        student_model: VGGTStudent,
        train_loader: DataLoader,
        device_teacher: str = "cuda:0",
        device_student: str = "cuda:1",
        lr: float = 1e-4,
        save_dir: str = "./checkpoints",
        log_interval: int = 10
    ):
        # 将老师模型和学生模型放到各自的 GPU 上
        self.teacher = teacher_model.to(device_teacher)
        self.student = student_model.to(device_student)

        # 保存配置
        self.train_loader = train_loader
        self.device_teacher = device_teacher
        self.device_student = device_student
        self.save_dir = Path(save_dir)
        self.log_interval = log_interval
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # 冻结老师模型的所有参数，并将其设置为推理状态
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        # 冻结学生模型部分参数
        self._freeze_student_components()

        # 将学生模型中没冻结的参数给到优化器
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.student.parameters()),
            lr=lr,
            weight_decay=0.01
        )

        # 损失函数
        self.criterion = DistillationLoss()

        # 记录训练阶段
        self.current_epoch = 0
        self.global_step = 0

        # 保存训练过程中的损失变化
        self.loss_history = []

        # 保存训练过程每一个 epoch 的耗时
        self.epoch_times = []


    # 冻结学生模型部分参数
    def _freeze_student_components(self):
        # 冻结视觉编码器参数
        for param in self.student.aggregator.patch_embed.parameters():
            param.requires_grad = False

        # camera token 和 register token 也可以继续训练
        self.student.aggregator.camera_token.requires_grad = True
        self.student.aggregator.register_token.requires_grad = True

        # 冻结预测头参数
        if self.student.camera_head is not None:
            for param in self.student.camera_head.parameters():
                param.requires_grad = False
        if self.student.point_head is not None:
            for param in self.student.point_head.parameters():
                param.requires_grad = False
        if self.student.depth_head is not None:
            for param in self.student.depth_head.parameters():
                param.requires_grad = False
        if self.student.track_head is not None:
            for param in self.student.track_head.parameters():
                param.requires_grad = False

        # Transformer 部分需要蒸馏训练
        for block in self.student.aggregator.frame_blocks:
            for param in block.parameters():
                param.requires_grad = True
        for block in self.student.aggregator.global_blocks:
            for param in block.parameters():
                param.requires_grad = True
        logger.info("Frozen student's vision backbone and heads")
        logger.info("Unfrozen student's Transformer blocks")


    # 训练一个 epoch
    def train_epoch(self) -> Dict[str, float]:
        # 将模型设置为训练状态
        self.student.train()
        epoch_loss = 0.0
        num_batches = 0

        # 一个 epoch 的进度条
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            images_list = batch['images']
            batch_avg_loss = 0.0

            # 单独计算 batch 内每个样本的损失，并进行梯度累积
            self.optimizer.zero_grad()
            for images in images_list:
                images = images.unsqueeze(0)

                # 将数据分别放到老师模型和学生模型所在的两个 GPU 上
                images_t = images.to(self.device_teacher)
                images_s = images.clone().to(self.device_student)

                # 老师模型进行推理
                with torch.no_grad():
                    teacher_features, _ = self.teacher.aggregator(images_t)

                # 学生模型正向传播获取所有 Transformer 层的特征
                student_output = self.student.forward_distill(images_s)
                student_features = student_output['all_features']

                # 计算损失，用于特征对齐
                loss = self.criterion(student_features, teacher_features) / len(images_list)
                loss.backward()
                batch_avg_loss += loss.item()
            self.optimizer.step()

            epoch_loss += batch_avg_loss
            num_batches += 1
            pbar.set_postfix({'loss': f'{batch_avg_loss:.6f}'})

            # 记录当前阶段的损失，并以日志形式输出
            if batch_idx % self.log_interval == 0:
                logger.info(f"Epoch {self.current_epoch} | Batch {batch_idx} | Loss: {batch_avg_loss:.6f}")
                self.loss_history.append({
                    'epoch': self.current_epoch,
                    'batch': batch_idx,
                    'loss': batch_avg_loss
                })

        # 计算 epoch 内的平均损失
        epoch_avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        return {'loss': epoch_avg_loss}


    # 训练多个 epoch
    def train(self, num_epochs: int, save_every: int = 5):
        logger.info(f"Starting training for {num_epochs} epochs")
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            metrics = self.train_epoch()

            # 记录每一个 epoch 的耗时
            epoch_time = time.time() - epoch_start_time
            self.epoch_times.append({
                'epoch': epoch,
                'time': epoch_time
            })
            logger.info(f"Epoch {epoch} completed in {epoch_time:.2f}s | Loss: {metrics['loss']:.6f}")

            # 每隔 5 个 epoch 保存一次 checkpoint 和训练日志
            if (epoch + 1) % save_every == 0 or epoch == num_epochs - 1:
                self.save_checkpoint(epoch)
                self.save_training_log()
        logger.info("Training completed!")

        # 最后在保存一次训练日志和 epoch 耗时记录
        self.save_training_log()
        self.save_epoch_times()

    # 保存当前模型 checkpoint
    def save_checkpoint(self, epoch: int):
        checkpoint_path = self.save_dir / f"student_epoch_{epoch:03d}.pt"
        torch.save({
            'epoch': epoch,
            'student_state_dict': self.student.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss_history': self.loss_history
        }, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

    # 保存训练日志（覆盖写入）
    def save_training_log(self):
        log_path = self.save_dir / "training_log.json"
        with open(log_path, 'w') as f:
            json.dump(self.loss_history, f, indent=2)
        logger.info(f"Training log saved to {log_path}")

    # 保存训练日志（覆盖写入）
    def save_epoch_times(self):
        times_path = self.save_dir / "epoch_times.json"
        with open(times_path, 'w') as f:
            json.dump(self.epoch_times, f, indent=2)
        logger.info(f"Epoch times saved to {times_path}")