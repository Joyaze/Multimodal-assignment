import csv
from pathlib import Path

from dataset import build_caption_dataloader
from caption_model import (
    load_caption_model,
    generate_captions,
    clear_device_cache,
)
from caption_eval import (
    save_coco_result_json,
    evaluate_caption_file,
    print_eval_table,
    save_eval_results_csv,
)


# 路径设置
Image_root = "../task1/data/val2017"
Caption_root = "../task1/data/annotations/captions_val2017.json"

BLIP_DIR = "../task1/models/blip-image-captioning-base"
BLIP2_DIR = "../task1/models/blip2-opt-2.7b-coco"

OUTPUT_DIR = "outputs"
OUTPUT_NAME = "task2_results"

# 测试用，全部样本改成None
MAX_IMAGES = None

NUM_WORKERS = 2

MODEL_CONFIGS = {
    "BLIP": {
        "model_type": "blip",
        "model_dir": BLIP_DIR,
        "batch_size": 8,
        "max_new_tokens": 30,
        "num_beams": 3,
        "result_file": "blip_captions.json",
    },
    "BLIP2": {
        "model_type": "blip2",
        "model_dir": BLIP2_DIR,
        "batch_size": 8,
        "max_new_tokens": 30,
        "num_beams": 3,
        "result_file": "blip2_captions.json",
    },
}


def run_one_model(model_name, cfg):
    print(f"\n========== Running {model_name} ==========")

    data, image_loader = build_caption_dataloader(
        image_root=Image_root,
        ann_file=Caption_root,
        batch_size=cfg["batch_size"],
        max_images=MAX_IMAGES,
        num_workers=NUM_WORKERS,
    )

    data.summary()

    model, processor, device = load_caption_model(
        model_type=cfg["model_type"],
        model_dir=cfg["model_dir"],
    )

    results = generate_captions(
        model_type=cfg["model_type"],
        model=model,
        processor=processor,
        image_loader=image_loader,
        device=device,
        max_new_tokens=cfg["max_new_tokens"],
        num_beams=cfg["num_beams"],
    )

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_path = output_dir / cfg["result_file"]

    save_coco_result_json(
        results=results,
        save_path=str(result_path),
    )

    scores = evaluate_caption_file(
        ann_file=Caption_root,
        result_file=str(result_path),
    )

    del model, processor
    clear_device_cache()

    return scores, results


def save_qualitative_cases(all_generated):
    """
    保存前20张图片做具体分析：
    """
    save_path = Path(OUTPUT_DIR) / "cases.csv"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    blip_results = all_generated["BLIP"]
    blip2_results = all_generated["BLIP2"]

    blip_map = {item["image_id"]: item for item in blip_results}
    blip2_map = {item["image_id"]: item for item in blip2_results}

    image_ids = list(blip_map.keys())[:20]

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "image_id",
            "image_path",
            "gt_captions",
            "BLIP_caption",
            "BLIP2_caption",
        ])

        for image_id in image_ids:
            blip_item = blip_map[image_id]
            blip2_item = blip2_map[image_id]

            writer.writerow([
                image_id,
                blip_item["image_path"],
                " || ".join(blip_item["gt_captions"]),
                blip_item["caption"],
                blip2_item["caption"],
            ])

    print(f"Saved qualitative cases to {save_path}")


def main():
    all_results = {}
    all_generated = {}

    for model_name, cfg in MODEL_CONFIGS.items():
        scores, results = run_one_model(model_name, cfg)

        all_results[model_name] = scores
        all_generated[model_name] = results

    print_eval_table(all_results)

    save_eval_results_csv(
        all_results=all_results,
        save_path=str(Path(OUTPUT_DIR) / f"{OUTPUT_NAME}.csv"),
    )

    save_qualitative_cases(all_generated)


if __name__ == "__main__":
    main()