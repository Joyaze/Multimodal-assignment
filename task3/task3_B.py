import json
from pathlib import Path

import torch
import torch.nn.functional as F


INPUT_DIR = "outputs_task3"
OUTPUT_DIR = "outputs_task3b"

TOP_K = 5
NUM_CASES = 20

MODEL_NAMES = ["CLIP", "BLIP", "BLIP2"]


def get_case_indices(num_samples, num_cases=20):
    if num_samples <= num_cases:
        return list(range(num_samples))

    indices = torch.linspace(
        0,
        num_samples - 1,
        steps=num_cases,
    ).long().tolist()

    return indices


def load_embeddings(model_name):
    path = Path(INPUT_DIR) / f"{model_name}_embeddings.pt"
    data = torch.load(path, map_location="cpu")

    image_embeds = data["image_embeds"]
    text_embeds = data["text_embeds"]

    image_embeds = F.normalize(image_embeds.float(), dim=-1)
    text_embeds = F.normalize(text_embeds.float(), dim=-1)

    data["image_embeds"] = image_embeds
    data["text_embeds"] = text_embeds

    return data


def image_to_text_cases(model_name, data):
    image_embeds = data["image_embeds"]
    text_embeds = data["text_embeds"]
    images = data["images"]
    captions = data["captions"]

    sim = image_embeds @ text_embeds.T

    case_indices = get_case_indices(len(images), NUM_CASES)
    results = []

    for case_id, image_idx in enumerate(case_indices):
        scores, top_indices = sim[image_idx].topk(TOP_K)

        item = {
            "case_id": case_id,
            "model": model_name,
            "query": {
                "type": "image",
                "image_idx": image_idx,
                "image_path": images[image_idx],
                "ground_truth_caption": captions[image_idx],
            },
            "top5": [],
        }

        for rank, (score, text_idx) in enumerate(zip(scores, top_indices), start=1):
            text_idx = int(text_idx)

            item["top5"].append({
                "rank": rank,
                "caption": captions[text_idx],
                "similarity": round(float(score), 6),
                "is_correct_pair": text_idx == image_idx,
            })

        results.append(item)

    return results


def text_to_image_cases(model_name, data):
    image_embeds = data["image_embeds"]
    text_embeds = data["text_embeds"]
    images = data["images"]
    captions = data["captions"]

    sim = text_embeds @ image_embeds.T

    case_indices = get_case_indices(len(captions), NUM_CASES)
    results = []

    for case_id, text_idx in enumerate(case_indices):
        scores, top_indices = sim[text_idx].topk(TOP_K)

        item = {
            "case_id": case_id,
            "model": model_name,
            "query": {
                "type": "text",
                "caption": captions[text_idx],
                "ground_truth_image_idx": text_idx,
                "ground_truth_image_path": images[text_idx],
            },
            "top5": [],
        }

        for rank, (score, image_idx) in enumerate(zip(scores, top_indices), start=1):
            image_idx = int(image_idx)

            item["top5"].append({
                "rank": rank,
                "image_idx": image_idx,
                "image_path": images[image_idx],
                "image_caption": captions[image_idx],
                "similarity": round(float(score), 6),
                "is_correct_pair": image_idx == text_idx,
            })

        results.append(item)

    return results


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Saved: {path}")


def run_one_model(model_name):
    print(f"\n========== Task 3B: {model_name} ==========")

    data = load_embeddings(model_name)

    i2t_results = image_to_text_cases(model_name, data)
    t2i_results = text_to_image_cases(model_name, data)

    save_json(
        i2t_results,
        Path(OUTPUT_DIR) / f"{model_name}_image_to_text_top5.json",
    )

    save_json(
        t2i_results,
        Path(OUTPUT_DIR) / f"{model_name}_text_to_image_top5.json",
    )


def main():
    for model_name in MODEL_NAMES:
        run_one_model(model_name)

    print("\nTask 3B finished.")


if __name__ == "__main__":
    main()