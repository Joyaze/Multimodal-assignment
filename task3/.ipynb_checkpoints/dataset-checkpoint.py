import json
from pathlib import Path
from typing import Optional, List, Dict

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class COCOVisualizationData:
    """
    数据索引。
    """

    def __init__(
        self,
        image_root: str,
        ann_file: str,
        max_images: Optional[int] = 300,
        caption_per_image: int = 1,
        check_exists: bool = True,
    ):
        self.image_root = Path(image_root)
        self.ann_file = Path(ann_file)
        self.max_images = max_images
        self.caption_per_image = caption_per_image

        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        id_to_filename = {
            img["id"]: img["file_name"]
            for img in coco["images"]
        }

        image_id_to_caps: Dict[int, List[str]] = {}

        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            caption = ann["caption"].strip()
            image_id_to_caps.setdefault(image_id, []).append(caption)

        image_ids = sorted(id_to_filename.keys())

        self.images = []
        self.image_ids = []
        self.captions = []
        self.caption_to_image = []
        self.image_to_caption = {}

        for image_id in image_ids:
            if image_id not in image_id_to_caps:
                continue

            img_path = self.image_root / id_to_filename[image_id]

            if check_exists and not img_path.exists():
                continue

            img_idx = len(self.images)

            self.images.append(str(img_path))
            self.image_ids.append(image_id)

            caps = image_id_to_caps[image_id][:caption_per_image]

            for cap in caps:
                cap_idx = len(self.captions)
                self.captions.append(cap)
                self.caption_to_image.append(img_idx)

                self.image_to_caption[img_idx] = cap_idx

            if self.max_images is not None and len(self.images) >= self.max_images:
                break

        if len(self.images) == 0:
            raise ValueError(
                f"No images loaded. Please check image_root={self.image_root} "
                f"and ann_file={self.ann_file}"
            )

    def summary(self):
        print(f"Images: {len(self.images)}")
        print(f"Captions: {len(self.captions)}")
        print(f"Caption per image: {len(self.captions) / len(self.images):.2f}")


class COCOImageDataset(Dataset):

    def __init__(self, data: COCOVisualizationData):
        self.data = data

    def __len__(self):
        return len(self.data.images)

    def __getitem__(self, idx):
        image_path = self.data.images[idx]
        image = Image.open(image_path).convert("RGB")

        return {
            "image_idx": idx,
            "image_id": self.data.image_ids[idx],
            "image_path": image_path,
            "image": image,
        }


class COCaptionDataset(Dataset):

    def __init__(self, data: COCOVisualizationData):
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
    image_batch_size: int = 32,
    text_batch_size: int = 128,
    max_images: Optional[int] = 300,
    caption_per_image: int = 1,
    num_workers: int = 2,
):
    data = COCOVisualizationData(
        image_root=image_root,
        ann_file=ann_file,
        max_images=max_images,
        caption_per_image=caption_per_image,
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