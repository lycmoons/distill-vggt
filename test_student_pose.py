# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
混合模型可视化脚本：
- 使用学生模型预测相机位姿
- 使用教师模型预测深度图
- 组合预测结果进行可视化
"""

import os
import glob
import time
import threading
import argparse
from typing import List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm
import viser
import viser.transforms as viser_tf
import cv2


try:
    import onnxruntime
except ImportError:
    print("onnxruntime not found. Sky segmentation may not work.")

from visual_util import segment_sky, download_file_from_url
from vggt.models.vggt import VGGT
from vggt.models.vggt_student import VGGTStudent
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def viser_wrapper(
    pred_dict: dict,
    port: int = 8080,
    init_conf_threshold: float = 50.0,
    background_mode: bool = False,
    mask_sky: bool = False,
    image_folder: str = None,
):
    """
    Visualize predicted 3D points and camera poses with viser.

    Args:
        pred_dict (dict):
            {
                "images": (S, 3, H, W)   - Input images,
                "depth": (S, H, W, 1),
                "depth_conf": (S, H, W),
                "extrinsic": (S, 3, 4),
                "intrinsic": (S, 3, 3),
            }
        port (int): Port number for the viser server.
        init_conf_threshold (float): Initial percentage of low-confidence points to filter out.
        background_mode (bool): Whether to run the server in background thread.
        mask_sky (bool): Whether to apply sky segmentation to filter out sky points.
        image_folder (str): Path to the folder containing input images.
    """
    print(f"Starting viser server on port {port}")

    server = viser.ViserServer(host="0.0.0.0", port=port)
    server.gui.configure_theme(titlebar_content=None, control_layout="collapsible")

    # Unpack prediction dict
    images = pred_dict["images"]  # (S, 3, H, W)
    depth_map = pred_dict["depth"]  # (S, H, W, 1)
    depth_conf = pred_dict["depth_conf"]  # (S, H, W)
    extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
    intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)

    # Compute world points from depth
    world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)
    conf = depth_conf

    # Apply sky segmentation if enabled
    if mask_sky and image_folder is not None:
        conf = apply_sky_segmentation(conf, image_folder)

    # Convert images from (S, 3, H, W) to (S, H, W, 3)
    colors = images.transpose(0, 2, 3, 1)  # now (S, H, W, 3)
    S, H, W, _ = world_points.shape

    # Flatten
    points = world_points.reshape(-1, 3)
    colors_flat = (colors.reshape(-1, 3) * 255).astype(np.uint8)
    conf_flat = conf.reshape(-1)

    cam_to_world_mat = closed_form_inverse_se3(extrinsics_cam)  # shape (S, 4, 4)
    cam_to_world = cam_to_world_mat[:, :3, :]

    # Compute scene center and recenter
    scene_center = np.mean(points, axis=0)
    points_centered = points - scene_center
    cam_to_world[..., -1] -= scene_center

    # Store frame indices
    frame_indices = np.repeat(np.arange(S), H * W)

    # Build the viser GUI
    gui_show_frames = server.gui.add_checkbox("Show Cameras", initial_value=True)

    gui_points_conf = server.gui.add_slider(
        "Confidence Percent", min=0, max=100, step=0.1, initial_value=init_conf_threshold
    )

    gui_frame_selector = server.gui.add_dropdown(
        "Show Points from Frames", options=["All"] + [str(i) for i in range(S)], initial_value="All"
    )

    # Create the main point cloud handle
    init_threshold_val = np.percentile(conf_flat, init_conf_threshold)
    init_conf_mask = (conf_flat >= init_threshold_val) & (conf_flat > 0.1)
    point_cloud = server.scene.add_point_cloud(
        name="viser_pcd",
        points=points_centered[init_conf_mask],
        colors=colors_flat[init_conf_mask],
        point_size=0.001,
        point_shape="circle",
    )

    # Store references to frames & frustums
    frames: List[viser.FrameHandle] = []
    frustums: List[viser.CameraFrustumHandle] = []

    def visualize_frames(extrinsics: np.ndarray, images_: np.ndarray) -> None:
        """Add camera frames and frustums to the scene."""
        for f in frames:
            f.remove()
        frames.clear()
        for fr in frustums:
            fr.remove()
        frustums.clear()

        def attach_callback(frustum: viser.CameraFrustumHandle, frame: viser.FrameHandle) -> None:
            @frustum.on_click
            def _(_) -> None:
                for client in server.get_clients().values():
                    client.camera.wxyz = frame.wxyz
                    client.camera.position = frame.position

        img_ids = range(S)
        for img_id in tqdm(img_ids):
            cam2world_3x4 = extrinsics[img_id]
            T_world_camera = viser_tf.SE3.from_matrix(cam2world_3x4)

            frame_axis = server.scene.add_frame(
                f"frame_{img_id}",
                wxyz=T_world_camera.rotation().wxyz,
                position=T_world_camera.translation(),
                axes_length=0.05,
                axes_radius=0.002,
                origin_radius=0.002,
            )
            frames.append(frame_axis)

            img = images_[img_id]
            img = (img.transpose(1, 2, 0) * 255).astype(np.uint8)
            h, w = img.shape[:2]

            fy = 1.1 * h
            fov = 2 * np.arctan2(h / 2, fy)

            frustum_cam = server.scene.add_camera_frustum(
                f"frame_{img_id}/frustum", fov=fov, aspect=w / h, scale=0.05, image=img, line_width=1.0
            )
            frustums.append(frustum_cam)
            attach_callback(frustum_cam, frame_axis)

    def update_point_cloud() -> None:
        """Update the point cloud based on current GUI selections."""
        current_percentage = gui_points_conf.value
        threshold_val = np.percentile(conf_flat, current_percentage)

        print(f"Threshold absolute value: {threshold_val}, percentage: {current_percentage}%")

        conf_mask = (conf_flat >= threshold_val) & (conf_flat > 1e-5)

        if gui_frame_selector.value == "All":
            frame_mask = np.ones_like(conf_mask, dtype=bool)
        else:
            selected_idx = int(gui_frame_selector.value)
            frame_mask = frame_indices == selected_idx

        combined_mask = conf_mask & frame_mask
        point_cloud.points = points_centered[combined_mask]
        point_cloud.colors = colors_flat[combined_mask]

    @gui_points_conf.on_update
    def _(_) -> None:
        update_point_cloud()

    @gui_frame_selector.on_update
    def _(_) -> None:
        update_point_cloud()

    @gui_show_frames.on_update
    def _(_) -> None:
        for f in frames:
            f.visible = gui_show_frames.value
        for fr in frustums:
            fr.visible = gui_show_frames.value

    visualize_frames(cam_to_world, images)

    print("Starting viser server...")
    if background_mode:
        def server_loop():
            while True:
                time.sleep(0.001)
        thread = threading.Thread(target=server_loop, daemon=True)
        thread.start()
    else:
        while True:
            time.sleep(0.01)

    return server


def apply_sky_segmentation(conf: np.ndarray, image_folder: str) -> np.ndarray:
    """Apply sky segmentation to confidence scores."""
    S, H, W = conf.shape
    sky_masks_dir = image_folder.rstrip("/") + "_sky_masks"
    os.makedirs(sky_masks_dir, exist_ok=True)

    if not os.path.exists("skyseg.onnx"):
        print("Downloading skyseg.onnx...")
        download_file_from_url("https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx", "skyseg.onnx")

    skyseg_session = onnxruntime.InferenceSession("skyseg.onnx")
    image_files = sorted(glob.glob(os.path.join(image_folder, "*")))
    sky_mask_list = []

    print("Generating sky masks...")
    for i, image_path in enumerate(tqdm(image_files[:S])):
        image_name = os.path.basename(image_path)
        mask_filepath = os.path.join(sky_masks_dir, image_name)

        if os.path.exists(mask_filepath):
            sky_mask = cv2.imread(mask_filepath, cv2.IMREAD_GRAYSCALE)
        else:
            sky_mask = segment_sky(image_path, skyseg_session, mask_filepath)

        if sky_mask.shape[0] != H or sky_mask.shape[1] != W:
            sky_mask = cv2.resize(sky_mask, (W, H))

        sky_mask_list.append(sky_mask)

    sky_mask_array = np.array(sky_mask_list)
    sky_mask_binary = (sky_mask_array > 0.1).astype(np.float32)
    conf = conf * sky_mask_binary

    print("Sky segmentation applied successfully")
    return conf


parser = argparse.ArgumentParser(description="Mixed model visualization: Student pose + Teacher depth")
parser.add_argument("--teacher_model", type=str, default="/data/model", help="Path to teacher model")
parser.add_argument("--student_model", type=str, default="/data/vggt-main/checkpoints_/student_epoch_024.pt", help="Path to student checkpoint")
parser.add_argument("--teacher_device", type=str, default="cuda:0", help="Device for teacher model")
parser.add_argument("--student_device", type=str, default="cuda:1", help="Device for student model")
parser.add_argument("--image_folder", type=str, default="examples/kitchen/images/", help="Path to folder containing images")
parser.add_argument("--background_mode", action="store_true", help="Run the viser server in background mode")
parser.add_argument("--port", type=int, default=8080, help="Port number for the viser server")
parser.add_argument("--conf_threshold", type=float, default=25.0, help="Initial percentage of low-confidence points to filter out")
parser.add_argument("--mask_sky", action="store_true", help="Apply sky segmentation to filter out sky points")


def main():
    """
    混合模型可视化主函数：
    1. 加载教师模型（用于深度预测）
    2. 加载学生模型（用于位姿预测）
    3. 运行推理并组合预测结果
    4. 使用Viser进行可视化
    """
    args = parser.parse_args()

    print("=" * 60)
    print("混合模型可视化")
    print("=" * 60)
    print(f"教师模型: {args.teacher_model}")
    print(f"教师设备: {args.teacher_device}")
    print(f"学生模型: {args.student_model}")
    print(f"学生设备: {args.student_device}")
    print(f"图片文件夹: {args.image_folder}")
    print("=" * 60)

    # 加载图片
    print(f"\n加载图片从 {args.image_folder}...")
    image_names = glob.glob(os.path.join(args.image_folder, "*"))
    print(f"找到 {len(image_names)} 张图片")

    images = load_and_preprocess_images(image_names)
    print(f"预处理后图片形状: {images.shape}")

    # ========== 加载教师模型（深度预测）==========
    print(f"\n[1/2] 加载教师模型到 {args.teacher_device}...")
    teacher_model = VGGT.from_pretrained(args.teacher_model)
    teacher_model.eval()
    teacher_model = teacher_model.to(args.teacher_device)
    print("教师模型加载完成")

    # ========== 加载学生模型（位姿预测）==========
    print(f"\n[2/2] 加载学生模型到 {args.student_device}...")
    checkpoint = torch.load(args.student_model, map_location=args.student_device)
    student_model = VGGTStudent(
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        enable_camera=True,
        enable_point=True,
        enable_depth=True,
        enable_track=True
    )
    student_model.load_state_dict(checkpoint['student_state_dict'])
    student_model.eval()
    student_model = student_model.to(args.student_device)
    print("学生模型加载完成")

    # ========== 运行推理 ==========
    print("\n运行混合推理...")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            # 学生模型：预测位姿
            print(f"  -> 学生模型 ({args.student_device}) 预测位姿...")
            images_student = images.to(args.student_device)
            student_predictions = student_model(images_student)
            student_pose_enc = student_predictions["pose_enc"]  # 保留在GPU上用于转换

            # 教师模型：预测深度
            print(f"  -> 教师模型 ({args.teacher_device}) 预测深度...")
            images_teacher = images.to(args.teacher_device)
            teacher_predictions = teacher_model(images_teacher)
            teacher_depth = teacher_predictions["depth"]
            teacher_depth_conf = teacher_predictions["depth_conf"]

    # ========== 处理预测结果 ==========
    print("\n处理预测结果...")

    # 转换位姿编码为相机矩阵（在student device上）
    student_extrinsic, student_intrinsic = pose_encoding_to_extri_intri(
        student_pose_enc, images.shape[-2:]
    )

    # 将结果移到CPU并转换为numpy
    student_extrinsic = student_extrinsic.cpu().numpy().squeeze(0)
    student_intrinsic = student_intrinsic.cpu().numpy().squeeze(0)

    teacher_depth = teacher_depth.cpu().numpy().squeeze(0)
    teacher_depth_conf = teacher_depth_conf.cpu().numpy().squeeze(0)

    # 处理images的批次维度：如果形状是(1, S, 3, H, W)则squeeze掉batch维度
    if images.dim() == 5:  # (B, S, 3, H, W)
        images_np = images.cpu().numpy().squeeze(0)  # 去掉B维度
    else:  # (S, 3, H, W)
        images_np = images.cpu().numpy()

    # 组合预测结果
    mixed_predictions = {
        "images": images_np,
        "depth": teacher_depth,           # 来自教师模型
        "depth_conf": teacher_depth_conf, # 来自教师模型
        "extrinsic": student_extrinsic,    # 来自学生模型
        "intrinsic": student_intrinsic,    # 来自学生模型
    }

    print("\n" + "=" * 60)
    print("预测结果组成:")
    print("  - 相机位姿 (extrinsic/intrinsic): 学生模型")
    print("  - 深度图 (depth): 教师模型")
    print("  - 深度置信度 (depth_conf): 教师模型")
    print("=" * 60)

    print(f"\n启动Viser可视化 (端口 {args.port})...")
    viser_server = viser_wrapper(
        mixed_predictions,
        port=args.port,
        init_conf_threshold=args.conf_threshold,
        background_mode=args.background_mode,
        mask_sky=args.mask_sky,
        image_folder=args.image_folder,
    )
    print("可视化完成")


if __name__ == "__main__":
    main()
