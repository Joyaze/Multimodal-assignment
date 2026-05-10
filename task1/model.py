import torch

try:
    import torch_npu
except Exception:
    torch_npu = None

import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    CLIPModel, CLIPProcessor,
    BlipProcessor, BlipForImageTextRetrieval,
    Blip2Processor, Blip2ForImageTextRetrieval,
)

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
    if device.type == "npu":
        return {"torch_dtype": torch.float16}
    return {}


def cast_pixel_values_to_model_dtype(inputs, model):
    if "pixel_values" in inputs:
        dtype = next(model.parameters()).dtype
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)
    return inputs


def load_model(model_type, model_dir, device=None):
    device = get_best_device(device)
    model_type = model_type.lower()
    model_kwargs = get_model_kwargs(device)

    if model_type == "clip":
        processor = CLIPProcessor.from_pretrained(model_dir)
        model = CLIPModel.from_pretrained(model_dir, **model_kwargs).to(device).eval()

    elif model_type == "blip":
        processor = BlipProcessor.from_pretrained(model_dir)
        model = BlipForImageTextRetrieval.from_pretrained(model_dir, **model_kwargs).to(device).eval()

    elif model_type == "blip2":
        processor = Blip2Processor.from_pretrained(model_dir)
        model = Blip2ForImageTextRetrieval.from_pretrained(model_dir, **model_kwargs).to(device).eval()

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"Using device: {device}")
    return model, processor, device


def _proj(model, name1, name2, x):
    if hasattr(model, name1):
        return getattr(model, name1)(x)
    if hasattr(model, name2):
        return getattr(model, name2)(x)
    raise AttributeError(f"Cannot find projection layer: {name1} / {name2}")


@torch.no_grad()
def encode_images(model_type, model, processor, image_loader, device):
    feats = []
    model_type = model_type.lower()

    for batch in tqdm(image_loader, desc=f"{model_type} encode images"):
        images = batch["image"]

        inputs = processor(images=images, return_tensors="pt").to(device)
        inputs = cast_pixel_values_to_model_dtype(inputs, model)

        if model_type == "clip":
            feat = model.get_image_features(**inputs)
            feat = F.normalize(feat, dim=-1)

        elif model_type == "blip":
            out = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True,
            )
            img = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
            feat = _proj(model, "vision_proj", "visual_projection", img)
            feat = F.normalize(feat, dim=-1)

        elif model_type == "blip2":
            vision_out = model.vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True,
            )

            image_embeds = vision_out.last_hidden_state
            image_mask = torch.ones(
                image_embeds.size()[:-1],
                dtype=torch.long,
                device=device,
            )

            query_tokens = model.query_tokens.expand(
                image_embeds.shape[0],
                -1,
                -1,
            )

            q_out = model.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_mask,
                return_dict=True,
            )

            feat = _proj(model, "vision_projection", "visual_projection", q_out.last_hidden_state)
            feat = F.normalize(feat, dim=-1)

        feats.append(feat.cpu())

    return torch.cat(feats, dim=0)


@torch.no_grad()
def encode_texts(model_type, model, processor, caption_loader, device):
    feats = []
    model_type = model_type.lower()

    for batch in tqdm(caption_loader, desc=f"{model_type} encode texts"):
        captions = batch["caption"]

        inputs = processor(
            text=captions,
            padding=True,
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(device)

        if model_type == "clip":
            feat = model.get_text_features(**inputs)
            feat = F.normalize(feat, dim=-1)

        elif model_type == "blip":
            out = model.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                return_dict=True,
            )
            txt = out.last_hidden_state[:, 0]
            feat = _proj(model, "text_proj", "text_projection", txt)
            feat = F.normalize(feat, dim=-1)

        elif model_type == "blip2":
            text_embeds = model.embeddings(input_ids=inputs["input_ids"], )

            out = model.qformer(
                query_embeds=text_embeds,
                query_length=0,
                attention_mask=inputs["attention_mask"],
                return_dict=True,
            )

            txt = out.last_hidden_state[:, 0, :]
            feat = _proj(model, "text_proj", "text_projection", txt)
            feat = F.normalize(feat, dim=-1)

        feats.append(feat.cpu())

    return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_similarity(text_embeds, image_embeds, device=None, chunk_size=512):
    """
    返回 similarity matrix: [num_captions, num_images]
    """
    device = get_best_device(device)

    image_embeds = image_embeds.to(device)
    sims = []

    for i in tqdm(range(0, len(text_embeds), chunk_size), desc="compute similarity"):
        text = text_embeds[i:i + chunk_size].to(device)

        if image_embeds.dim() == 2:
            sim = text @ image_embeds.T
        else:
            n, q, d = image_embeds.shape
            sim = text @ image_embeds.reshape(n * q, d).T
            sim = sim.view(text.size(0), n, q).max(dim=-1).values

        sims.append(sim.cpu())

    return torch.cat(sims, dim=0)