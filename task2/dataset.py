import json
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset, DataLoader


class COCOCaptionData:
    """
    数据索引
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

        if not self.ann_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.ann_file}")

        if not self.image_root.exists():
            raise FileNotFoundError(f"Image root not found: {self.image_root}")

        with open(self.ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        id_to_filename: Dict[int, str] = {
            img["id"]: img["file_name"]
            for img in coco["images"]
        }

        image_id_to_captions: Dict[int, List[str]] = {}
        for ann in coco["annotations"]:
            image_id = ann["image_id"]
            caption = ann["caption"].strip()
            image_id_to_captions.setdefault(image_id, []).append(caption)

        image_ids = sorted(id_to_filename.keys())

        self.images: List[str] = []
        self.image_ids: List[int] = []
        self.file_names: List[str] = []
        self.image_to_captions: Dict[int, List[str]] = {}
        self.image_id_to_captions: Dict[int, List[str]] = {}

        for image_id in image_ids:
            if image_id not in image_id_to_captions:
                continue

            file_name = id_to_filename[image_id]
            img_path = self.image_root / file_name

            if check_exists and not img_path.exists():
                continue

            image_idx = len(self.images)

            self.images.append(str(img_path))
            self.image_ids.append(image_id)
            self.file_names.append(file_name)

            captions = image_id_to_captions[image_id]
            self.image_to_captions[image_idx] = captions
            self.image_id_to_captions[image_id] = captions

            if max_images is not None and len(self.images) >= max_images:
                break

        if len(self.images) == 0:
            raise ValueError(
                f"No images loaded. Please check image_root={image_root} "
                f"and ann_file={ann_file}"
            )

    def __len__(self):
        return len(self.images)

    def summary(self):
        num_images = len(self.images)
        num_captions = sum(len(v) for v in self.image_to_captions.values())

        print(f"Images: {num_images}")
        print(f"Ground-truth captions: {num_captions}")
        print(f"Avg captions / image: {num_captions / num_images:.2f}")

    def get_gt_captions_by_image_id(self, image_id: int) -> List[str]:
        return self.image_id_to_captions[image_id]

    def dump_subset_image_ids(self, save_path: str):
        """
        可选：保存当前使用的 image_id 列表，方便检查 max_images 子集。
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(self.image_ids, f, ensure_ascii=False, indent=2)

        print(f"Saved subset image ids to {save_path}")


class COCOCaptionImageDataset(Dataset):
    """
    每次返回一张 PIL 图片，以及它的 COCO image_id。
    """

    def __init__(self, data: COCOCaptionData):
        self.data = data

    def __len__(self):
        return len(self.data.images)

    def __getitem__(self, idx):
        image_path = self.data.images[idx]
        image = Image.open(image_path).convert("RGB")

        return {
            "image_idx": idx,
            "image_id": self.data.image_ids[idx],
            "file_name": self.data.file_names[idx],
            "image_path": image_path,
            "image": image,
            "gt_captions": self.data.image_to_captions[idx],
        }


def image_collate_fn(batch):
    return {
        "image_idx": [x["image_idx"] for x in batch],
        "image_id": [x["image_id"] for x in batch],
        "file_name": [x["file_name"] for x in batch],
        "image_path": [x["image_path"] for x in batch],
        "image": [x["image"] for x in batch],
        "gt_captions": [x["gt_captions"] for x in batch],
    }


def build_caption_dataloader(
    image_root: str,
    ann_file: str,
    batch_size: int = 8,
    max_images: Optional[int] = None,
    num_workers: int = 2,
):
    """
    返回：
    - data: 保存图片和caption 索引
    - image_loader: 只遍历图片，用于生成 caption
    """
    data = COCOCaptionData(
        image_root=image_root,
        ann_file=ann_file,
        max_images=max_images,
    )

    dataset = COCOCaptionImageDataset(data)

    image_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=image_collate_fn,
    )

    return data, image_loader