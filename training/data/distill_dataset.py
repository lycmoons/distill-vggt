import os
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms as TF


class ScannetDistillDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split_file: str,
        num_images_range: Tuple[int, int] = (2, 20),
        img_size: int = 518,
        mode: str = "crop"
    ):
        self.data_root = Path(data_root)             # 整个数据集所在目录
        self.img_size = img_size                     # 最终需要的图片大小
        self.mode = mode                             # 图片处理方式
        self.num_images_range = num_images_range     # 选取图片数量范围

        # split_file 用于划分训练集和测试集
        with open(split_file, 'r') as f:
            self.scenes = json.load(f)

        # 获取所有场景的图片集的路径
        self.scene_images = {}
        for scene in self.scenes:
            scene_path = self.data_root / scene
            if scene_path.exists():
                images = sorted([str(p) for p in scene_path.glob("*.jpg")])
                if len(images) > 0:
                    self.scene_images[scene] = images

        self.scene_names = list(self.scene_images.keys())
        print(f"Loaded {len(self.scene_names)} scenes from {split_file}")


    # 返回数据集的总长度
    def __len__(self) -> int:
        return len(self.scene_names)


    # 对于一个场景，随机筛选出随机数量的图片，进行预处理后返回
    def __getitem__(self, idx: int) -> Dict:
        scene_name = self.scene_names[idx]
        all_images = self.scene_images[scene_name]
        num_images = random.randint(self.num_images_range[0], self.num_images_range[1])
        if num_images > len(all_images):
            num_images = len(all_images)
        sampled_images = random.sample(all_images, num_images)
        images = self._load_and_preprocess_images(sampled_images)
        return {
            'images': images,
            'scene_name': scene_name
        }


    # 对采样出来的图片进行预处理
    def _load_and_preprocess_images(self, image_paths: List[str]) -> torch.Tensor:
        images = []
        to_tensor = TF.ToTensor()
        for img_path in image_paths:
            # 加载图片，将图片转换为 RGB 格式
            img = Image.open(img_path)
            if img.mode == "RGBA":
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            img = img.convert("RGB")
            width, height = img.size

            # 根据选择的 "crop" | "pad" 来获取处理后新的图像分辨率
            if self.mode == "crop":
                new_width = self.img_size
                new_height = round(height * (new_width / width) / 14) * 14
            else:
                if width >= height:
                    new_width = self.img_size
                    new_height = round(height * (new_width / width) / 14) * 14
                else:
                    new_height = self.img_size
                    new_width = round(width * (new_height / height) / 14) * 14

            # 使用新分辨率对图像进行 resize，并转成 Tensor 数据类型
            img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
            img = to_tensor(img)

            # TODO 再进行后续处理
            if self.mode == "crop" and new_height > self.img_size:
                start_y = (new_height - self.img_size) // 2
                img = img[:, start_y:start_y + self.img_size, :]
            if self.mode == "pad":
                h_padding = self.img_size - img.shape[1]
                w_padding = self.img_size - img.shape[2]
                if h_padding > 0 or w_padding > 0:
                    pad_top = h_padding // 2
                    pad_bottom = h_padding - pad_top
                    pad_left = w_padding // 2
                    pad_right = w_padding - pad_left
                    img = torch.nn.functional.pad(
                        img, (pad_left, pad_right, pad_top, pad_bottom),
                        mode="constant", value=1.0
                    )
            images.append(img)
        images = torch.stack(images)
        return images


# 用于 DataLoader 中多批次数据的合并
def collate_fn(batch: List[Dict]) -> Dict:
    images_list = [item['images'] for item in batch]
    scene_names = [item['scene_name'] for item in batch]
    return {
        'images': images_list,
        'scene_names': scene_names
    }
