import torch
import torch.nn as nn
from typing import List
from vggt.models.vggt import VGGT
from vggt.models.aggregator import Aggregator
from vggt.heads.camera_head import CameraHead
from vggt.heads.dpt_head import DPTHead
from vggt.heads.track_head import TrackHead

# 学生 VGGT 模型
class VGGTStudent(VGGT):
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024,
                 enable_camera=True, enable_point=True, enable_depth=True, enable_track=True):
        nn.Module.__init__(self)

        # AA-Transformer 只有 12 层
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size,
                                      embed_dim=embed_dim, depth=12)

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None

        # DPT 头使用的是 2、5、8、11 层 Transformer 的输出
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1",
                                   intermediate_layer_idx=[2, 5, 8, 11]) if enable_point else None
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1",
                                   intermediate_layer_idx=[2, 5, 8, 11]) if enable_depth else None
        self.track_head = TrackHead(dim_in=2 * embed_dim, patch_size=patch_size) if enable_track else None

    # 通过老师模型来初始化创建一个学生模型
    @classmethod
    def from_teacher(cls, teacher_model):
        # 使用与老师模型相同的参数配置来创建模型
        student = cls(
            img_size=teacher_model.aggregator.patch_size * 37,
            patch_size=teacher_model.aggregator.patch_size,
            embed_dim=1024,            #teacher_model.aggregator.frame_blocks[0].dim,
            enable_camera=teacher_model.camera_head is not None,
            enable_point=teacher_model.point_head is not None,
            enable_depth=teacher_model.depth_head is not None,
            enable_track=teacher_model.track_head is not None
        )

        # 视觉编码器直接复制老师模型的
        student.aggregator.patch_embed.load_state_dict(
            teacher_model.aggregator.patch_embed.state_dict()
        )

        # 特殊 token 直接复制老师模型的
        student.aggregator.camera_token.data = teacher_model.aggregator.camera_token.data.clone()
        student.aggregator.register_token.data = teacher_model.aggregator.register_token.data.clone()

        # 使用老师模型中 frame attention 的偶数层来初始化学生模型的 frame attention
        for student_idx, teacher_idx in enumerate(range(0, 24, 2)):
            student.aggregator.frame_blocks[student_idx].load_state_dict(
                teacher_model.aggregator.frame_blocks[teacher_idx].state_dict()
            )

        # 使用老师模型中 global attention 的偶数层来初始化学生模型的 global attention
        for student_idx, teacher_idx in enumerate(range(0, 24, 2)):
            student.aggregator.global_blocks[student_idx].load_state_dict(
                teacher_model.aggregator.global_blocks[teacher_idx].state_dict()
            )

        # 预测头的参数直接复制老师模型的
        if student.camera_head is not None:
            student.camera_head.load_state_dict(teacher_model.camera_head.state_dict())
        if student.point_head is not None:
            student.point_head.load_state_dict(teacher_model.point_head.state_dict())
        if student.depth_head is not None:
            student.depth_head.load_state_dict(teacher_model.depth_head.state_dict())
        if student.track_head is not None:
            student.track_head.load_state_dict(teacher_model.track_head.state_dict())
        return student

    # 返回最终预测结果的正向传播
    def forward(self, images: torch.Tensor, query_points: torch.Tensor = None):
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        predictions = {}

        with torch.autocast(device_type="cuda", enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

        if self.track_head is not None and query_points is not None:
            track_list, vis, conf = self.track_head(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx, query_points=query_points
            )
            predictions["track"] = track_list[-1]
            predictions["vis"] = vis
            predictions["conf"] = conf

        if not self.training:
            predictions["images"] = images

        return predictions


    # 返回需要与老师模型对齐的 2、5、8、11 层 Transformer 特征
    def forward_distill(self, images: torch.Tensor):
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        # predictions = {}

        # with torch.autocast(device_type="cuda", enabled=False):
        #     if self.camera_head is not None:
        #         pose_enc_list = self.camera_head(aggregated_tokens_list)
        #         predictions["pose_enc"] = pose_enc_list[-1]

        #     if self.depth_head is not None:
        #         depth, depth_conf = self.depth_head(
        #             aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
        #         )
        #         predictions["depth"] = depth
        #         predictions["depth_conf"] = depth_conf

        #     if self.point_head is not None:
        #         pts3d, pts3d_conf = self.point_head(
        #             aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
        #         )
        #         predictions["world_points"] = pts3d
        #         predictions["world_points_conf"] = pts3d_conf

        return {
            "all_features": aggregated_tokens_list,
            # "patch_start_idx": patch_start_idx,
            # "predictions": predictions
        }


# 通过加载老师模型，初始化创建学生模型
def create_student_from_teacher(teacher_model_path: str, device='cuda:0'):
    teacher = VGGT.from_pretrained(teacher_model_path).to(device)
    student = VGGTStudent.from_teacher(teacher).to(device)
    return student
