from typing import List
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class CameraTokenLoss(nn.Module):
    """
    多层Transformer的camera token的MSE损失
    """
    def __init__(self):
        super().__init__()
        self.criterion = nn.MSELoss()

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        student_layers: List[int],
        teacher_layers: List[int]
    ) -> torch.Tensor:
        """
        计算多层camera token的平均MSE损失

        Args:
            student_features: 学生模型的所有层特征
            teacher_features: 教师模型的所有层特征
            student_layers: 学生模型要对齐的层索引列表
            teacher_layers: 教师模型要对齐的层索引列表

        Returns:
            camera token平均损失
        """
        total_loss = 0.0
        num_valid_layers = 0

        for s_layer, t_layer in zip(student_layers, teacher_layers):
            if s_layer >= len(student_features):
                logger.warning(f"Student layer {s_layer} out of range for camera token loss")
                continue
            if t_layer >= len(teacher_features):
                logger.warning(f"Teacher layer {t_layer} out of range for camera token loss")
                continue

            s_feat = student_features[s_layer]  # (B, S, P, 2C)
            t_feat = teacher_features[t_layer]  # (B, S, P, 2C)

            # 提取camera token（position 0）
            s_camera_token = s_feat[:, :, 0:1, :]  # (B, S, 1, 2C)
            t_camera_token = t_feat[:, :, 0:1, :]  # (B, S, 1, 2C)

            loss = self.criterion(
                s_camera_token,
                t_camera_token.detach().to(s_camera_token.device)
            )
            total_loss = total_loss + loss
            num_valid_layers += 1

        if num_valid_layers > 0:
            return total_loss / num_valid_layers
        else:
            logger.warning("No valid layers for camera token loss")
            return torch.tensor(0.0, device=student_features[0].device)


class RegisterTokenLoss(nn.Module):
    """
    多层Transformer的register token的MSE损失
    """
    def __init__(self, num_register_tokens: int = 4):
        super().__init__()
        self.num_register_tokens = num_register_tokens
        self.criterion = nn.MSELoss()

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        student_layers: List[int],
        teacher_layers: List[int]
    ) -> torch.Tensor:
        """
        计算多层register token的平均MSE损失

        Args:
            student_features: 学生模型的所有层特征
            teacher_features: 教师模型的所有层特征
            student_layers: 学生模型要对齐的层索引列表
            teacher_layers: 教师模型要对齐的层索引列表

        Returns:
            register token平均损失
        """
        total_loss = 0.0
        num_valid_layers = 0

        for s_layer, t_layer in zip(student_layers, teacher_layers):
            if s_layer >= len(student_features):
                logger.warning(f"Student layer {s_layer} out of range for register token loss")
                continue
            if t_layer >= len(teacher_features):
                logger.warning(f"Teacher layer {t_layer} out of range for register token loss")
                continue

            s_feat = student_features[s_layer]  # (B, S, P, 2C)
            t_feat = teacher_features[t_layer]  # (B, S, P, 2C)

            # 提取register tokens（positions 1 到 1+num_register_tokens）
            s_register_tokens = s_feat[:, :, 1:1+self.num_register_tokens, :]  # (B, S, num_register_tokens, 2C)
            t_register_tokens = t_feat[:, :, 1:1+self.num_register_tokens, :]  # (B, S, num_register_tokens, 2C)

            loss = self.criterion(
                s_register_tokens,
                t_register_tokens.detach().to(s_register_tokens.device)
            )
            total_loss = total_loss + loss
            num_valid_layers += 1

        if num_valid_layers > 0:
            return total_loss / num_valid_layers
        else:
            logger.warning("No valid layers for register token loss")
            return torch.tensor(0.0, device=student_features[0].device)


class PatchTokenLoss(nn.Module):
    """
    多层Transformer的纯patch token（去掉camera和register tokens）的MSE损失
    """
    def __init__(self, loss_type: str = "mse", num_register_tokens: int = 4):
        super().__init__()
        self.num_register_tokens = num_register_tokens

        if loss_type == "mse":
            self.criterion = nn.MSELoss()
        elif loss_type == "smooth_l1":
            self.criterion = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        student_layers: List[int],
        teacher_layers: List[int]
    ) -> torch.Tensor:
        """
        计算多层patch token的平均MSE损失

        Args:
            student_features: 学生模型的所有层特征
            teacher_features: 教师模型的所有层特征
            student_layers: 学生模型要对齐的层索引列表
            teacher_layers: 教师模型要对齐的层索引列表

        Returns:
            patch token平均损失
        """
        total_loss = 0.0
        num_valid_layers = 0

        for s_layer, t_layer in zip(student_layers, teacher_layers):
            if s_layer >= len(student_features):
                logger.warning(f"Student layer {s_layer} out of range for patch token loss")
                continue
            if t_layer >= len(teacher_features):
                logger.warning(f"Teacher layer {t_layer} out of range for patch token loss")
                continue

            s_feat = student_features[s_layer]  # (B, S, P, 2C)
            t_feat = teacher_features[t_layer]  # (B, S, P, 2C)

            # 去掉camera token（position 0）和register tokens（positions 1 到 1+num_register_tokens）
            # 保留patch tokens（从position 1+num_register_tokens开始）
            patch_start_idx = 1 + self.num_register_tokens

            s_patch_tokens = s_feat[:, :, patch_start_idx:, :]  # (B, S, P-patch_start_idx, 2C)
            t_patch_tokens = t_feat[:, :, patch_start_idx:, :]  # (B, S, P-patch_start_idx, 2C)

            loss = self.criterion(
                s_patch_tokens,
                t_patch_tokens.detach().to(s_patch_tokens.device)
            )
            total_loss = total_loss + loss
            num_valid_layers += 1

        if num_valid_layers > 0:
            return total_loss / num_valid_layers
        else:
            logger.warning("No valid layers for patch token loss")
            return torch.tensor(0.0, device=student_features[0].device)


class DistillationLoss(nn.Module):
    """
    蒸馏损失：联合camera token、register token和patch token损失
    """
    def __init__(
        self,
        student_layers: List[int] = [2, 5, 8, 11],
        teacher_layers: List[int] = [4, 11, 17, 23],
        loss_type: str = "mse",
        num_register_tokens: int = 4,
        camera_token_weight: float = 2.0,   # camera token权重（默认更高）
        register_token_weight: float = 0.5, # register token权重
        patch_token_weight: float = 1.0,    # patch token权重
        use_joint_loss: bool = True,
    ):
        super().__init__()
        self.student_layers = student_layers
        self.teacher_layers = teacher_layers
        self.camera_token_weight = camera_token_weight
        self.register_token_weight = register_token_weight
        self.patch_token_weight = patch_token_weight
        self.use_joint_loss = use_joint_loss

        if len(student_layers) != len(teacher_layers):
            raise ValueError("Number of student and teacher layers must match")

        # 初始化三个独立的损失模块
        self.camera_token_loss = CameraTokenLoss()
        self.register_token_loss = RegisterTokenLoss(
            num_register_tokens=num_register_tokens
        )
        self.patch_token_loss = PatchTokenLoss(
            loss_type=loss_type,
            num_register_tokens=num_register_tokens
        )

        # 保存原始损失用于兼容（use_joint_loss=False时）
        if loss_type == "mse":
            self.original_criterion = nn.MSELoss()
        elif loss_type == "smooth_l1":
            self.original_criterion = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        计算蒸馏损失

        Args:
            student_features: 学生模型的所有层特征
            teacher_features: 教师模型的所有层特征

        Returns:
            蒸馏损失
        """
        if self.use_joint_loss:
            return self._joint_loss_forward(student_features, teacher_features)
        else:
            return self._original_loss_forward(student_features, teacher_features)

    def _joint_loss_forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        联合损失模式：
        1. 多层camera token的MSE损失（权重最高，强调camera对齐）
        2. 多层register token的MSE损失（权重较低）
        3. 多层patch token的MSE损失（标准权重）
        """
        # 第一部分：camera token损失（4层）
        camera_loss = self.camera_token_loss(
            student_features,
            teacher_features,
            student_layers=self.student_layers,
            teacher_layers=self.teacher_layers
        )

        # 第二部分：register token损失（4层）
        register_loss = self.register_token_loss(
            student_features,
            teacher_features,
            student_layers=self.student_layers,
            teacher_layers=self.teacher_layers
        )

        # 第三部分：patch token损失（4层）
        patch_loss = self.patch_token_loss(
            student_features,
            teacher_features,
            student_layers=self.student_layers,
            teacher_layers=self.teacher_layers
        )

        # 联合损失（camera token权重最高）
        joint_loss = (
            self.camera_token_weight * camera_loss +
            self.register_token_weight * register_loss +
            self.patch_token_weight * patch_loss
        )

        return joint_loss

    def _original_loss_forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        原始损失模式：使用所有特征（包括camera和register tokens）
        """
        total_loss = 0.0

        for s_layer, t_layer in zip(self.student_layers, self.teacher_layers):
            if s_layer >= len(student_features):
                logger.warning(f"Student layer {s_layer} out of range")
                continue
            if t_layer >= len(teacher_features):
                logger.warning(f"Teacher layer {t_layer} out of range")
                continue
            s_feat = student_features[s_layer]
            t_feat = teacher_features[t_layer]
            loss = self.original_criterion(s_feat, t_feat.detach().to(s_feat.device))
            total_loss = total_loss + loss
        return total_loss / len(self.student_layers)
