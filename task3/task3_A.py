from pathlib import Path

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from dataset import build_dataloaders
from model import (
    load_model,
    encode_images,
    encode_texts,
)


# 路径设置
Image_root = "../task1/data/val2017"
Caption_root = "../task1/data/annotations/captions_val2017.json"

CLIP_DIR = "../task1/models/clip-vit-base-patch32"
BLIP_DIR = "../task1/models/blip-itm-base-coco"
BLIP2_DIR = "../task1/models/blip2-itm-vit-g-coco"

OUTPUT_DIR = "outputs_task3"
MAX_IMAGES = 1000

NUM_WORKERS = 2


MODEL_CONFIGS = {
    "CLIP": {
        "model_type": "clip",
        "model_dir": CLIP_DIR,
        "image_batch_size": 32,
        "text_batch_size": 128,
    },
    "BLIP": {
        "model_type": "blip",
        "model_dir": BLIP_DIR,
        "image_batch_size": 16,
        "text_batch_size": 128,
    },
    "BLIP2": {
        "model_type": "blip2",
        "model_dir": BLIP2_DIR,
        "image_batch_size": 2,
        "text_batch_size": 64,
    },
}


def prepare_image_embeds(image_embeds):
    if image_embeds.dim() == 3:
        image_embeds = image_embeds.mean(dim=1)

    image_embeds = F.normalize(image_embeds, dim=-1)
    return image_embeds


def plot_pca(model_name, image_embeds, text_embeds):
    """
    对 image/text embedding 一起做 PCA，并画二维散点图。
    """
    image_embeds = F.normalize(image_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)

    all_embeds = torch.cat([image_embeds, text_embeds], dim=0)
    all_embeds = all_embeds.float().cpu().numpy()

    pca = PCA(n_components=2)
    coords = pca.fit_transform(all_embeds)

    num_images = image_embeds.shape[0]

    image_coords = coords[:num_images]
    text_coords = coords[num_images:]

    plt.figure(figsize=(8, 7))

    plt.scatter(
        image_coords[:, 0],
        image_coords[:, 1],
        marker="o",
        s=25,
        alpha=0.7,
        label="Image",
    )

    plt.scatter(
        text_coords[:, 0],
        text_coords[:, 1],
        marker="x",
        s=25,
        alpha=0.7,
        label="Text",
    )

    # 画前 60 对图文连线，太多会乱
    for i in range(min(num_images, 60)):
        plt.plot(
            [image_coords[i, 0], text_coords[i, 0]],
            [image_coords[i, 1], text_coords[i, 1]],
            linewidth=0.4,
            alpha=0.25,
        )

    plt.title(f"{model_name} Image-Text Embedding PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_path = output_dir / f"{model_name}_pca.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved figure: {save_path}")

    return coords


def run_one_model(model_name, cfg):
    print(f"\n========== Running {model_name} ==========")

    data, image_loader, caption_loader = build_dataloaders(
        image_root=Image_root,
        ann_file=Caption_root,
        image_batch_size=cfg["image_batch_size"],
        text_batch_size=cfg["text_batch_size"],
        max_images=MAX_IMAGES,
        caption_per_image=1,
        num_workers=NUM_WORKERS,
    )

    data.summary()

    model, processor, device = load_model(
        model_type=cfg["model_type"],
        model_dir=cfg["model_dir"],
    )

    image_embeds = encode_images(
        cfg["model_type"],
        model,
        processor,
        image_loader,
        device,
    )

    text_embeds = encode_texts(
        cfg["model_type"],
        model,
        processor,
        caption_loader,
        device,
    )

    image_embeds = prepare_image_embeds(image_embeds)

    coords = plot_pca(
        model_name=model_name,
        image_embeds=image_embeds,
        text_embeds=text_embeds,
    )

    save_path = Path(OUTPUT_DIR) / f"{model_name}_embeddings.pt"

    torch.save(
        {
            "model_name": model_name,
            "image_embeds": image_embeds.cpu(),
            "text_embeds": text_embeds.cpu(),
            "coords": torch.tensor(coords).float(),
            "images": data.images,
            "captions": data.captions,
            "image_ids": data.image_ids,
        },
        save_path,
    )

    print(f"Saved embeddings: {save_path}")

    del model, processor, image_embeds, text_embeds

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    all_models = ["CLIP", "BLIP", "BLIP2"]

    for model_name in all_models:
        run_one_model(model_name, MODEL_CONFIGS[model_name])


if __name__ == "__main__":
    main()