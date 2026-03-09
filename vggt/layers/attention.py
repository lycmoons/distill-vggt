# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import os
import warnings
import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

XFORMERS_AVAILABLE = False


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(self, x: Tensor, pos=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MemEffAttention(Attention):
    def forward(self, x: Tensor, attn_bias=None, pos=None) -> Tensor:
        assert pos is None
        if not XFORMERS_AVAILABLE:
            if attn_bias is not None:
                raise AssertionError("xFormers is required for using nested tensors")
            return super().forward(x)

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        q, k, v = unbind(qkv, 2)

        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# 在后面的 global attention 中，对键值对进行采样，减少计算量
class SGAAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        rope=None,
        sga_stride: int = 2,
        num_frames: int = 1,
        tokens_per_frame: int = 0,
        special_tokens: int = 0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope
        self.sga_stride = sga_stride
        self.num_frames = num_frames
        self.tokens_per_frame = tokens_per_frame
        self.special_tokens = special_tokens

    # 获取采样的索引
    def _create_subsample_indices(self, device, P_patch):
        sga_stride = self.sga_stride
        other_frame_indices = []
        other_frame_kept_mask = []

        # 将 patches 组织成 image like 的形状的长与宽
        h = w = int(P_patch ** 0.5)
        if h * w != P_patch:
            for i in range(0, P_patch, sga_stride * sga_stride):
                for j in range(min(sga_stride, P_patch - i)):
                    idx = i + j
                    if idx < P_patch:
                        other_frame_indices.append(idx)
            other_frame_indices = torch.tensor(other_frame_indices, device=device)
            kept_set = set(other_frame_indices.tolist())
            other_frame_kept_mask = torch.tensor([i in kept_set for i in range(P_patch)], device=device)

        # 可以完美的组织成 image like 的形状
        else:
            # 便利需要保存的 patch，并保存其索引
            for i in range(0, h, sga_stride):
                for j in range(0, w, sga_stride):
                    idx = i * w + j
                    other_frame_indices.append(idx)
            other_frame_indices = torch.tensor(other_frame_indices, device=device)
            kept_set = set(other_frame_indices.tolist())
            other_frame_kept_mask = torch.tensor([i in kept_set for i in range(P_patch)], device=device)
        return other_frame_indices, other_frame_kept_mask

    # SGA 的正向传播
    def forward(self, x: torch.Tensor, pos=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        del qkv  # 及时释放

        # 将 special_tokens 和 patches 分开
        special_tokens = self.special_tokens
        P_patch = N - special_tokens
        if special_tokens > 0:
            q_special = q[:, :, :special_tokens, :]
            k_special = k[:, :, :special_tokens, :]
            v_special = v[:, :, :special_tokens, :]

            q_patch = q[:, :, special_tokens:, :]
            k_patch = k[:, :, special_tokens:, :]
            v_patch = v[:, :, special_tokens:, :]
        else:
            q_patch = q
            k_patch = k
            v_patch = v
            q_special = None
            k_special = None
            v_special = None

        # 获取需要保存的 patches 的索引
        other_frame_indices, other_frame_kept_mask = self._create_subsample_indices(
            x.device, P_patch // self.num_frames
        )

        # 将需要保留的 K V 保存在 k_subsampled v_subsampled
        P_per_frame = P_patch // self.num_frames
        ref_start = 0
        ref_end = P_per_frame
        k_ref = k_patch[:, :, ref_start:ref_end, :]
        v_ref = v_patch[:, :, ref_start:ref_end, :]
        k_subsampled_list = [k_ref]
        v_subsampled_list = [v_ref]

        # 直接使用索引提取，避免创建中间的 k_frame, v_frame 张量
        for f in range(1, self.num_frames):
            frame_start = f * P_per_frame
            frame_end = (f + 1) * P_per_frame
            # 直接索引，不创建中间frame张量副本
            k_sub = k_patch[:, :, frame_start:frame_end, :][:, :, other_frame_indices, :]
            v_sub = v_patch[:, :, frame_start:frame_end, :][:, :, other_frame_indices, :]
            k_subsampled_list.append(k_sub)
            v_subsampled_list.append(v_sub)

        k_subsampled_no_mean = torch.cat(k_subsampled_list, dim=2)
        v_subsampled_no_mean = torch.cat(v_subsampled_list, dim=2)
        del k_subsampled_list, v_subsampled_list

        # 将特殊 token 加进来
        if special_tokens > 0:
            k_subsampled_no_mean = torch.cat([k_special, k_subsampled_no_mean], dim=2)
            v_subsampled_no_mean = torch.cat([v_special, v_subsampled_no_mean], dim=2)
            del q_special, k_special, v_special
        del k_ref  # 保留k_patch用于均值计算，删除k_ref

        # 单独计算每个 token 查询与自己所表示的键值对的注意力分数（diagonal）
        # diagonal_scores: (B, N, num_heads) -> 需要转置为 (B, num_heads, N)
        diagonal_scores = (q * k).sum(dim=-1) * self.scale  # (B, num_heads, N)
        diagonal_scores = diagonal_scores.permute(0, 2, 1)  # (B, N, num_heads) for后期concat

        # 计算丢弃的 k v 的平均值
        k_mean_list = []
        v_mean_list = []
        for f in range(1, self.num_frames):
            frame_start = f * P_per_frame
            frame_end = (f + 1) * P_per_frame
            k_frame = k_patch[:, :, frame_start:frame_end, :]
            v_frame = v_patch[:, :, frame_start:frame_end, :]
            dropped_mask = ~other_frame_kept_mask
            k_dropped = k_frame[:, :, dropped_mask, :]
            v_dropped = v_frame[:, :, dropped_mask, :]
            k_mean = k_dropped.mean(dim=2, keepdim=True)
            v_mean = v_dropped.mean(dim=2, keepdim=True)
            k_mean_list.append(k_mean)
            v_mean_list.append(v_mean)
            del k_frame, v_frame, k_dropped, v_dropped

        del k_patch, v_patch  # 现在可以删除了

        if k_mean_list:
            k_mean = torch.cat(k_mean_list, dim=2)
            v_mean = torch.cat(v_mean_list, dim=2)
            del k_mean_list, v_mean_list
        else:
            k_mean = torch.zeros(B, self.num_heads, 0, self.head_dim, device=x.device, dtype=k.dtype)
            v_mean = torch.zeros(B, self.num_heads, 0, self.head_dim, device=x.device, dtype=v.dtype)

        N_mean = k_mean.shape[2]  # 保存均值token的数量

        # 使用 chunked computation 来避免显式创建巨大的注意力矩阵
        # 关键修改：分块计算scores，但全局进行softmax以保持keys之间的竞争

        N_sub = k_subsampled_no_mean.shape[2]
        chunk_size = 256  # 每256个key为一块进行计算

        # 1. 分块计算attention scores（但不在chunk内做softmax）
        attn_scores_list = []
        for start_idx in range(0, N_sub, chunk_size):
            end_idx = min(start_idx + chunk_size, N_sub)
            k_chunk = k_subsampled_no_mean[:, :, start_idx:end_idx, :]

            # 计算 attention scores for this chunk: (B, num_heads, N, chunk_size)
            attn_scores_chunk = (q * self.scale) @ k_chunk.transpose(-2, -1)
            attn_scores_list.append(attn_scores_chunk)
            del k_chunk

        # 2. 拼接所有scores并全局softmax
        attn_scores_sub = torch.cat(attn_scores_list, dim=-1)  # (B, num_heads, N, N_sub)
        attn_weights_sub = attn_scores_sub.softmax(dim=-1)  # 全局softmax！
        del attn_scores_list, attn_scores_sub

        # 3. 分块应用注意力权重到values（节省内存）
        x_output = torch.zeros_like(q)  # (B, num_heads, N, head_dim)
        for start_idx in range(0, N_sub, chunk_size):
            end_idx = min(start_idx + chunk_size, N_sub)
            v_chunk = v_subsampled_no_mean[:, :, start_idx:end_idx, :]
            attn_weights_chunk = attn_weights_sub[:, :, :, start_idx:end_idx]

            # (B, num_heads, N, chunk_size) @ (B, num_heads, chunk_size, head_dim)
            x_output[:, :, :, :] += attn_weights_chunk @ v_chunk
            del v_chunk, attn_weights_chunk

        # 4. 添加 mean token 的贡献（需要重新计算subsampled的scores以正确处理）
        if N_mean > 0:
            # 重新计算subsampled的scores（因为我们之前删掉了）
            attn_scores_list = []
            for start_idx in range(0, N_sub, chunk_size):
                end_idx = min(start_idx + chunk_size, N_sub)
                k_chunk = k_subsampled_no_mean[:, :, start_idx:end_idx, :]
                attn_scores_chunk = (q * self.scale) @ k_chunk.transpose(-2, -1)
                attn_scores_list.append(attn_scores_chunk)
                del k_chunk
            attn_scores_sub = torch.cat(attn_scores_list, dim=-1)
            del attn_scores_list

            # 计算mean token的scores
            attn_scores_mean = (q * self.scale) @ k_mean.transpose(-2, -1)

            # 拼接所有scores并全局softmax
            attn_scores_all = torch.cat([attn_scores_sub, attn_scores_mean], dim=-1)
            attn_weights_all = attn_scores_all.softmax(dim=-1)
            del attn_scores_sub, attn_scores_mean, attn_scores_all

            # 应用到values
            x_output = torch.zeros_like(q)
            # subsampled values
            for start_idx in range(0, N_sub, chunk_size):
                end_idx = min(start_idx + chunk_size, N_sub)
                v_chunk = v_subsampled_no_mean[:, :, start_idx:end_idx, :]
                attn_weights_chunk = attn_weights_all[:, :, :, start_idx:end_idx]
                x_output[:, :, :, :] += attn_weights_chunk @ v_chunk
                del v_chunk, attn_weights_chunk
            # mean values
            attn_weights_mean = attn_weights_all[:, :, :, N_sub:N_sub + N_mean]
            x_mean_contrib = attn_weights_mean @ v_mean
            x_output = x_output + x_mean_contrib
            del attn_weights_all, attn_weights_mean, x_mean_contrib
        else:
            # 没有mean token的情况，直接使用之前计算的attn_weights_sub
            pass

        del k_subsampled_no_mean, v_subsampled_no_mean, k_mean, v_mean, attn_weights_sub

        # 3. 添加 diagonal attention（每个query attend to自己的key）
        # diagonal_scores 是 (B, N, num_heads)，需要reshape
        diagonal_expanded = diagonal_scores.unsqueeze(-1)  # (B, N, num_heads, 1)
        diagonal_weight = diagonal_expanded.softmax(dim=-1)  # 只有一个元素，softmax后为1
        x_diagonal = diagonal_weight * v.transpose(1, 2)  # (B, N, num_heads, head_dim)
        x_output = x_output + x_diagonal.transpose(1, 2)  # 转回 (B, num_heads, N, head_dim)
        del diagonal_scores, diagonal_expanded, diagonal_weight, x_diagonal, v

        x = x_output.transpose(1, 2).reshape(B, N, C)  # (B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x