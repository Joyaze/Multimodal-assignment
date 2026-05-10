import csv
import json
from pathlib import Path
from typing import Dict, List

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider


METRIC_ORDER = ["Bleu_4", "CIDEr"]


def save_coco_result_json(results: List[Dict], save_path: str):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    coco_results = []

    for item in results:
        coco_results.append({
            "image_id": int(item["image_id"]),
            "caption": str(item["caption"]).strip(),
        })

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(coco_results, f, ensure_ascii=False, indent=2)

    print(f"Saved generated captions to {save_path}")


def simple_tokenize(text: str) -> str:
    return text.lower().strip()


def evaluate_caption_file(ann_file: str, result_file: str) -> Dict[str, float]:
    with open(ann_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    with open(result_file, "r", encoding="utf-8") as f:
        results = json.load(f)

    # image_id -> list[str]
    gts = {}
    for ann in coco["annotations"]:
        image_id = int(ann["image_id"])
        caption = simple_tokenize(ann["caption"])
        gts.setdefault(image_id, []).append(caption)

    # image_id -> list[str]
    res = {}
    for item in results:
        image_id = int(item["image_id"])
        caption = simple_tokenize(item["caption"])
        res[image_id] = [caption]

    # 只评估生成结果里有的 image_id
    valid_image_ids = [image_id for image_id in res.keys() if image_id in gts]

    gts = {image_id: gts[image_id] for image_id in valid_image_ids}
    res = {image_id: res[image_id] for image_id in valid_image_ids}

    print(f"Evaluating {len(res)} images...")

    bleu_scorer = Bleu(4)
    bleu_score, _ = bleu_scorer.compute_score(gts, res)

    cider_scorer = Cider()
    cider_score, _ = cider_scorer.compute_score(gts, res)

    scores = {
        "Bleu_4": float(bleu_score[3]),
        "CIDEr": float(cider_score),
    }

    print(f"Bleu_4: {scores['Bleu_4']:.4f}")
    print(f"CIDEr: {scores['CIDEr']:.4f}")

    return scores


def print_eval_table(all_results: Dict[str, Dict[str, float]]):
    print("\n" + "=" * 42)
    print("{:<12} {:>12} {:>12}".format("Model", "Bleu_4", "CIDEr"))
    print("-" * 42)

    for model_name, scores in all_results.items():
        print(
            "{:<12} {:>12.4f} {:>12.4f}".format(
                model_name,
                scores["Bleu_4"],
                scores["CIDEr"],
            )
        )

    print("=" * 42)


def save_eval_results_csv(all_results: Dict[str, Dict[str, float]], save_path: str):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Bleu_4", "CIDEr"])

        for model_name, scores in all_results.items():
            writer.writerow([
                model_name,
                f"{scores['Bleu_4']:.6f}",
                f"{scores['CIDEr']:.6f}",
            ])

    print(f"Saved evaluation CSV to {save_path}")