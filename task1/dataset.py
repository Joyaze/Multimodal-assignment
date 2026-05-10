import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class COCORetrievalData:
    """
    生成数据索引。

    - caption_to_image: List[int]，每条 caption 对应的 image index
    - image_to_captions: Dict[int, List[int]]，每张图对应的 caption indices
    """

    def __init__(
        self,
        image_root: str,
        ann_file: str,
        max_images: Optional[int] = None,
        check_exists: bool = True,
    ):
        self.image_root = Path(image_root)
        self.ann_file = Path(ann_file)

        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        id_to_filename = {
            img["id"]: img["file_name"]
            for img in coco["images"]
        }

        image_id_to_caps = {}
        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            caption = ann["caption"].strip()
            image_id_to_caps.setdefault(image_id, []).append(caption)

        image_ids = sorted(id_to_filename.keys())

        self.images: List[str] = []
        self.image_ids: List[int] = []
        self.captions: List[str] = []
        self.caption_to_image: List[int] = []
        self.image_to_captions: Dict[int, List[int]] = {}

        for image_id in image_ids:
            if image_id not in image_id_to_caps:
                continue

            img_path = self.image_root / id_to_filename[image_id]
            if check_exists and not img_path.exists():
                continue

            img_idx = len(self.images)
            self.images.append(str(img_path))
            self.image_ids.append(image_id)
            self.image_to_captions[img_idx] = []

            for cap in image_id_to_caps[image_id]:
                cap_idx = len(self.captions)
                self.captions.append(cap)
                self.caption_to_image.append(img_idx)
                self.image_to_captions[img_idx].append(cap_idx)

            if max_images is not None and len(self.images) >= max_images:
                break

    def summary(self):
        print(f"Images: {len(self.images)}")
        print(f"Captions: {len(self.captions)}")
        print(f"Avg captions / image: {len(self.captions) / len(self.images):.2f}")

    def dump_index(self, save_path: str):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "images": self.images,
            "image_ids": self.image_ids,
            "captions": self.captions,
            "caption_to_image": self.caption_to_image,
            "image_to_captions": self.image_to_captions,
        }

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Saved index to {save_path}")


class COCOImageDataset(Dataset):
    """
    给模型提取 image embedding 用。
    """

    def __init__(self, data: COCORetrievalData):
        self.data = data

    def __len__(self):
        return len(self.data.images)

    def __getitem__(self, idx):
        path = self.data.images[idx]
        image = Image.open(path).convert("RGB")

        return {
            "image_idx": idx,
            "image_id": self.data.image_ids[idx],
            "image_path": path,
            "image": image,
        }


class COCaptionDataset(Dataset):
    """
    给模型提取 text embedding 用。
    """

    def __init__(self, data: COCORetrievalData):
        self.data = data

    def __len__(self):
        return len(self.data.captions)

    def __getitem__(self, idx):
        return {
            "caption_idx": idx,
            "caption": self.data.captions[idx],
            "image_idx": self.data.caption_to_image[idx],
        }


def image_collate_fn(batch):
    return {
        "image_idx": [x["image_idx"] for x in batch],
        "image_id": [x["image_id"] for x in batch],
        "image_path": [x["image_path"] for x in batch],
        "image": [x["image"] for x in batch],
    }


def caption_collate_fn(batch):
    return {
        "caption_idx": [x["caption_idx"] for x in batch],
        "caption": [x["caption"] for x in batch],
        "image_idx": [x["image_idx"] for x in batch],
    }


def build_dataloaders(
    image_root: str,
    ann_file: str,
    image_batch_size: int = 64,
    text_batch_size: int = 256,
    max_images: Optional[int] = None,
    num_workers: int = 4,
):
    data = COCORetrievalData(
        image_root=image_root,
        ann_file=ann_file,
        max_images=max_images,
    )

    image_dataset = COCOImageDataset(data)
    caption_dataset = COCaptionDataset(data)

    image_loader = DataLoader(
        image_dataset,
        batch_size=image_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=image_collate_fn,
    )

    caption_loader = DataLoader(
        caption_dataset,
        batch_size=text_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=caption_collate_fn,
    )

    return data, image_loader, caption_loader