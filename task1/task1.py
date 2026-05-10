import csv
from pathlib import Path

import torch

try:
    import torch_npu
except Exception:
    torch_npu = None

from dataset import build_dataloaders
from model import (
    load_model,
    encode_images,
    encode_texts,
    compute_similarity,
)


# 路径设置
Image_root = "data/val2017"
Caption_root = "data/annotations/captions_val2017.json"

CLIP_DIR = "models/clip-vit-base-patch32"
BLIP_DIR = "models/blip-itm-base-coco"
BLIP2_DIR = "models/blip2-itm-vit-g-coco"

OUTPUT_DIR = "outputs"
OUTPUT_NAME = "task1_results"

MAX_IMAGES = None

NUM_WORKERS = 2

MODEL_CONFIGS = {
    "CLIP": {
        "model_type": "clip",
        "model_dir": CLIP_DIR,
        "image_batch_size": 32,
        "text_batch_size": 128,
        "sim_chunk_size": 512,
    },
    "BLIP": {
        "model_type": "blip",
        "model_dir": BLIP_DIR,
        "image_batch_size": 16,
        "text_batch_size": 128,
        "sim_chunk_size": 512,
    },
    "BLIP2": {
        "model_type": "blip2",
        "model_dir": BLIP2_DIR,
        "image_batch_size": 2,
        "text_batch_size": 64,
        "sim_chunk_size": 256,
    },
}


def recall_at_k(sim, caption_to_image, image_to_captions, ks=(1, 5, 10)):
    results = {}

    # Text -> Image
    max_k_img = min(max(ks), sim.size(1))
    topk_images = sim.topk(max_k_img, dim=1).indices
    gt_images = torch.tensor(caption_to_image).view(-1, 1)

    for k in ks:
        kk = min(k, sim.size(1))
        hit = (topk_images[:, :kk] == gt_images).any(dim=1).float().mean().item()
        results[f"T2I_R@{k}"] = hit * 100

    # Image -> Text
    sim_i2t = sim.t()
    max_k_cap = min(max(ks), sim_i2t.size(1))
    topk_caps = sim_i2t.topk(max_k_cap, dim=1).indices

    for k in ks:
        kk = min(k, sim_i2t.size(1))
        hit = 0

        for img_idx in range(sim_i2t.size(0)):
            pred_caps = set(topk_caps[img_idx, :kk].tolist())
            gt_caps = set(image_to_captions[img_idx])
            if pred_caps & gt_caps:
                hit += 1

        results[f"I2T_R@{k}"] = hit / sim_i2t.size(0) * 100

    return results


def run_one_model(model_name, cfg):
    print(f"\n========== Running {model_name} ==========")

    data, image_loader, caption_loader = build_dataloaders(
        image_root=Image_root,
        ann_file=Caption_root,
        image_batch_size=cfg["image_batch_size"],
        text_batch_size=cfg["text_batch_size"],
        max_images=MAX_IMAGES,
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

    sim = compute_similarity(
        text_embeds=text_embeds,
        image_embeds=image_embeds,
        device=device,
        chunk_size=cfg.get("sim_chunk_size", 512),
    )

    results = recall_at_k(
        sim,
        data.caption_to_image,
        data.image_to_captions,
    )

    del model, processor, image_embeds, text_embeds, sim

    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def print_results_table(all_results):
    headers = [
        "Model",
        "T2I_R@1",
        "T2I_R@5",
        "T2I_R@10",
        "I2T_R@1",
        "I2T_R@5",
        "I2T_R@10",
    ]

    print("\n" + "=" * 90)
    print("{:<10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}".format(*headers))
    print("-" * 90)

    for model_name, r in all_results.items():
        print(
            "{:<10} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f}".format(
                model_name,
                r["T2I_R@1"],
                r["T2I_R@5"],
                r["T2I_R@10"],
                r["I2T_R@1"],
                r["I2T_R@5"],
                r["I2T_R@10"],
            )
        )

    print("=" * 90)


def save_results(all_results):
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{OUTPUT_NAME}.csv"

    headers = [
        "Model",
        "T2I_R@1",
        "T2I_R@5",
        "T2I_R@10",
        "I2T_R@1",
        "I2T_R@5",
        "I2T_R@10",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for model_name, r in all_results.items():
            writer.writerow([
                model_name,
                f"{r['T2I_R@1']:.2f}",
                f"{r['T2I_R@5']:.2f}",
                f"{r['T2I_R@10']:.2f}",
                f"{r['I2T_R@1']:.2f}",
                f"{r['I2T_R@5']:.2f}",
                f"{r['I2T_R@10']:.2f}",
            ])

    print(f"\nSaved CSV: {csv_path}")


def main():
    all_results = {}

    for model_name, cfg in MODEL_CONFIGS.items():
        all_results[model_name] = run_one_model(model_name, cfg)

    print_results_table(all_results)
    save_results(all_results)


if __name__ == "__main__":
    main()