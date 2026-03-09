# ScanNet 2D Dataset for VGGT Distillation

import os
import os.path as osp
import logging
import random
import json
import glob

import cv2
import numpy as np
from PIL import Image

from training.data.dataset_util import *
from training.data.base_dataset import BaseDataset


class ScanNet2DDataset(BaseDataset):
    """
    ScanNet 2D dataset for VGGT knowledge distillation.

    This dataset loads RGB images from scannet_2d scenes for distillation training.
    Since scannet_2d only contains RGB images (no depth or camera parameters),
    this dataset provides placeholder depth/camera data that is not used in distillation.

    Key features:
    - Randomly selects 1-20 images per scene
    - Ensures the same images are used for both teacher and student models
    - Uses scene split files for train/test division
    """

    def __init__(
        self,
        common_conf,
        split: str = "train",
        data_root: str = "/data/vggt-main/scannet_2d",
        split_dir: str = "/data/vggt-main/data_splits",
        min_images_per_scene: int = 4,
        max_images_per_scene: int = 20,
        len_train: int = 100000,
        len_test: int = 10000,
    ):
        """
        Initialize the ScanNet2DDataset.

        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            data_root (str): Directory path to scannet_2d data.
            split_dir (str): Directory containing train/test split JSON files.
            min_images_per_scene (int): Minimum images to sample per scene.
            max_images_per_scene (int): Maximum images to sample per scene.
            len_train (int): Length of the training dataset.
            len_test (int): Length of the test dataset.
        """
        super().__init__(common_conf=common_conf)

        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.data_root = data_root
        self.split_dir = split_dir
        self.min_images_per_scene = min_images_per_scene
        self.max_images_per_scene = max_images_per_scene

        if split == "train":
            self.len_train = len_train
            split_file = osp.join(split_dir, "scannet_train_scenes.json")
        elif split == "test":
            self.len_train = len_test
            split_file = osp.join(split_dir, "scannet_test_scenes.json")
        elif split == "val":
            self.len_train = len_test
            split_file = osp.join(split_dir, "scannet_test_scenes.json")
        else:
            raise ValueError(f"Invalid split: {split}")

        logging.info(f"data_root is {self.data_root}")
        logging.info(f"Loading {split} split from {split_file}")

        # Load scene list from split file
        if not osp.exists(split_file):
            raise FileNotFoundError(f"Split file not found: {split_file}. "
                                    f"Please run split_scannet_dataset.py first.")

        with open(split_file, 'r') as f:
            self.scene_list = json.load(f)

        self.scene_list_len = len(self.scene_list)

        # Precompute image counts and available images for each scene
        self.scene_image_counts = {}
        self.scene_image_files = {}

        for scene_name in self.scene_list:
            scene_path = osp.join(self.data_root, scene_name)
            if osp.exists(scene_path):
                # Find all jpg files in the scene folder
                image_files = sorted(glob.glob(osp.join(scene_path, "*.jpg")))
                self.scene_image_files[scene_name] = image_files
                self.scene_image_counts[scene_name] = len(image_files)
            else:
                logging.warning(f"Scene path not found: {scene_path}")
                self.scene_image_files[scene_name] = []
                self.scene_image_counts[scene_name] = 0

        status = "Training" if self.training else "Testing"
        logging.info(f"{status}: ScanNet2D number of scenes: {self.scene_list_len}")
        logging.info(f"{status}: ScanNet2D dataset length: {len(self)}")

    def __len__(self):
        return self.len_train

    def get_num_images_for_scene(self, scene_name: str) -> int:
        """
        Get the number of images to sample for a scene.

        Randomly selects between min_images_per_scene and max_images_per_scene,
        but cannot exceed the total number of images in the scene.

        Args:
            scene_name: Name of the scene

        Returns:
            Number of images to sample
        """
        total_images = self.scene_image_counts.get(scene_name, 0)
        max_possible = min(self.max_images_per_scene, total_images)
        min_possible = min(self.min_images_per_scene, total_images)

        if max_possible <= min_possible:
            return min_possible

        return random.randint(min_possible, max_possible)

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """
        Retrieve data for a specific scene.

        Args:
            seq_index (int): Index of the scene to retrieve.
            img_per_seq (int): Number of images per scene (ignored, uses random sampling).
            seq_name (str): Name of the scene.
            ids (list): Specific image indices to retrieve (optional).
            aspect_ratio (float): Aspect ratio for image processing.

        Returns:
            dict: A batch of data including images and placeholder depth/camera data.
        """
        if self.inside_random and self.training:
            seq_index = random.randint(0, self.scene_list_len - 1)

        if seq_name is None:
            seq_name = self.scene_list[seq_index]

        # Get the number of images to use for this scene
        if img_per_seq is None:
            num_images = self.get_num_images_for_scene(seq_name)
        else:
            num_images = min(img_per_seq, self.scene_image_counts.get(seq_name, 1))

        # Get image files for this scene
        image_files = self.scene_image_files.get(seq_name, [])
        if len(image_files) == 0:
            logging.warning(f"No images found for scene: {seq_name}")
            # Return empty batch with correct structure
            return self._create_empty_batch(seq_name, num_images)

        # Select image indices
        if ids is None:
            ids = np.random.choice(len(image_files), num_images, replace=self.allow_duplicate_img)

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        intrinsics = []
        original_sizes = []

        for image_idx in ids:
            if image_idx >= len(image_files):
                logging.warning(f"Image index {image_idx} out of range for scene {seq_name}")
                continue

            image_filepath = image_files[image_idx]

            # Load RGB image
            image = read_image_cv2(image_filepath)
            if image is None:
                logging.warning(f"Failed to load image: {image_filepath}")
                continue

            original_size = np.array(image.shape[:2])

            # Create placeholder depth map (all zeros - not used in distillation)
            depth_map = np.zeros(original_size, dtype=np.float32)

            # Create placeholder camera intrinsics (identity - not used in distillation)
            intri_opencv = np.eye(3, dtype=np.float32)
            # Set reasonable focal length and principal point based on image size
            intri_opencv[0, 0] = original_size[1] * 0.8  # fx ~ width
            intri_opencv[1, 1] = original_size[0] * 0.8  # fy ~ height
            intri_opencv[0, 2] = original_size[1] / 2    # cx = center
            intri_opencv[1, 2] = original_size[0] / 2    # cy = center

            # Create placeholder extrinsics (identity - not used in distillation)
            extri_opencv = np.eye(3, 4, dtype=np.float32)

            # Process image (resize, crop, etc.)
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                filepath=image_filepath,
            )

            if (image.shape[:2] != target_image_shape).any():
                logging.error(f"Wrong shape for {seq_name}: expected {target_image_shape}, got {image.shape[:2]}")
                continue

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            original_sizes.append(original_size)

        set_name = "scannet_2d"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        return batch

    def _create_empty_batch(self, seq_name: str, num_images: int) -> dict:
        """Create an empty batch with correct structure (fallback)."""
        target_image_shape = self.get_target_shape(1.0)

        return {
            "seq_name": "scannet_2d_" + seq_name,
            "ids": np.array([], dtype=int),
            "frame_num": 0,
            "images": [],
            "depths": [],
            "extrinsics": [],
            "intrinsics": [],
            "cam_points": [],
            "world_points": [],
            "point_masks": [],
            "original_sizes": [],
        }
