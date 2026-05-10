import torch
from tqdm import tqdm
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    Blip2Processor,
    Blip2ForConditionalGeneration,
)

try:
    import torch_npu
except Exception:
    torch_npu = None


def get_best_device(device=None):
    if device is not None:
        return torch.device(device)

    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device("npu:0")
        torch.npu.set_device(device)
        return device

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def get_model_kwargs(device):
    if device.type in ["npu", "cuda"]:
        return {"torch_dtype": torch.float16}
    return {}


def move_inputs_to_device(inputs, device, model):
    inputs = inputs.to(device)

    if "pixel_values" in inputs:
        model_dtype = next(model.parameters()).dtype
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model_dtype)

    return inputs


def load_caption_model(model_type, model_dir, device=None):
    """
    加载caption generation 模型
    """
    device = get_best_device(device)
    model_type = model_type.lower()
    model_kwargs = get_model_kwargs(device)

    if model_type == "blip":
        processor = BlipProcessor.from_pretrained(model_dir)
        model = BlipForConditionalGeneration.from_pretrained(
            model_dir,
            **model_kwargs,
        ).to(device).eval()

    elif model_type == "blip2":
        processor = Blip2Processor.from_pretrained(model_dir)
        model = Blip2ForConditionalGeneration.from_pretrained(
            model_dir,
            **model_kwargs,
        ).to(device).eval()

    else:
        raise ValueError(f"Unknown caption model_type: {model_type}")

    print(f"Using device: {device}")
    return model, processor, device


@torch.no_grad()
def generate_captions(
    model_type,
    model,
    processor,
    image_loader,
    device,
    max_new_tokens=30,
    num_beams=3,
):
    """
    对 image_loader 中的所有图片生成 caption。
    """
    model_type = model_type.lower()
    results = []

    for batch in tqdm(image_loader, desc=f"{model_type} generate captions"):
        images = batch["image"]

        inputs = processor(
            images=images,
            return_tensors="pt",
        )

        inputs = move_inputs_to_device(inputs, device, model)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )

        captions = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )

        captions = [cap.strip() for cap in captions]

        for image_id, caption, image_path, file_name, gt_captions in zip(
            batch["image_id"],
            captions,
            batch["image_path"],
            batch["file_name"],
            batch["gt_captions"],
        ):
            results.append({
                "image_id": int(image_id),
                "caption": caption,
                "image_path": image_path,
                "file_name": file_name,
                "gt_captions": gt_captions,
            })

    return results


def clear_device_cache():
    """
    清理 NPU 显存。
    """
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()