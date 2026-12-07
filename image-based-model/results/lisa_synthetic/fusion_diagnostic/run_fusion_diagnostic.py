
import shutil
import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from model.LISA import LISAForCausalLM

checkpoint = "xinlai/LISA-7B-v1"

free_gb = shutil.disk_usage("/content").free / 1024**3
print(f"Free disk space: {free_gb:.1f} GB", flush=True)
assert free_gb >= 20, "At least 20 GB free disk space needed for this loading attempt."

print("Loading tokenizer:", checkpoint, flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    checkpoint,
    use_fast=False,
    model_max_length=512,
    padding_side="right",
)
tokenizer.pad_token = tokenizer.unk_token

seg_ids = tokenizer("[SEG]", add_special_tokens=False).input_ids
assert len(seg_ids) == 1, f"Unexpected SEG token IDs: {seg_ids}"
print("SEG token ID:", seg_ids[0], flush=True)

quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    llm_int8_skip_modules=["visual_model"],
)

print("Downloading/loading LISA weights...", flush=True)
model = LISAForCausalLM.from_pretrained(
    checkpoint,
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16,
    quantization_config=quantization,
    device_map={"": 0},
    vision_tower="openai/clip-vit-large-patch14",
    seg_token_idx=seg_ids[0],
)

model.config.eos_token_id = tokenizer.eos_token_id
model.config.bos_token_id = tokenizer.bos_token_id
model.config.pad_token_id = tokenizer.pad_token_id

model.get_model().initialize_vision_modules(model.get_model().config)
vision_tower = model.get_model().get_vision_tower()
vision_tower.to(device="cuda:0", dtype=torch.float16)
model.eval()





import os
import json
import numpy as np
from PIL import Image, ImageDraw
from transformers import CLIPImageProcessor
from chat import preprocess
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import (
    DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX,
)

output_root = "/content/lisa_fusion_diagnostic"
os.makedirs(output_root, exist_ok=True)

sam = model.get_model().visual_model
sam.float()
model.eval()

processor = CLIPImageProcessor.from_pretrained(
    model.config.vision_tower
)

def square_image(box, color):
    image = Image.new("RGB", (256, 256), "black")
    if box is not None:
        ImageDraw.Draw(image).rectangle(box, fill=color)
    return image

reference_a = square_image((32, 96, 79, 159), "red")
normal_b = square_image((176, 96, 223, 159), "blue")
moved_b = square_image((128, 96, 175, 159), "blue")
blank_b = square_image(None, "blue")

between_query = (
    "Both images use the same map grid. "
    "Please segment the region between LOCATION_1 and LOCATION_2."
)

cases = [
    {
        "name": "between_original",
        "b": normal_b,
        "query": between_query,
        "target_box": (80, 96, 175, 159),
    },
    {
        "name": "between_moved_reference",
        "b": moved_b,
        "query": between_query,
        "target_box": (80, 96, 127, 159),
    },
    {
        "name": "between_missing_reference",
        "b": blank_b,
        "query": between_query,
        "target_box": None,
    },
    {
        "name": "select_reference_a",
        "b": normal_b,
        "query": (
            "Both images use the same map grid. "
            "Please segment the red square in LOCATION_1."
        ),
        "target_box": (32, 96, 79, 159),
    },
]

def run_case(case):
    reference_b = case["b"]
    folder = os.path.join(output_root, case["name"])
    os.makedirs(folder, exist_ok=True)

    reference_a.save(folder + "/reference_a.png")
    reference_b.save(folder + "/reference_b.png")

    images_clip = processor(
        images=[reference_a, reference_b],
        return_tensors="pt",
    )["pixel_values"].to(device="cuda", dtype=torch.float16)

    image_token = (
        DEFAULT_IM_START_TOKEN
        + DEFAULT_IMAGE_TOKEN
        + DEFAULT_IM_END_TOKEN
    )

    query = (
        "LOCATION_1:\n" + image_token
        + "\nLOCATION_2:\n" + image_token
        + "\n" + case["query"]
    )

    conv = conversation_lib.conv_templates["llava_v1"].copy()
    conv.messages = []
    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], "")

    input_ids = tokenizer_image_token(
        conv.get_prompt(), tokenizer, return_tensors="pt"
    ).unsqueeze(0).cuda()

    assert int((input_ids == IMAGE_TOKEN_INDEX).sum()) == 2

    with torch.inference_mode():
        # Determine actual patch count rather than assuming one-image offsets.
        image_features = model.encode_images(images_clip)
        patches_per_image = image_features.shape[1]
        assert bool(torch.isfinite(image_features).all())

        print("Generating response with TWO images...", flush=True)
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            images=images_clip,
            max_new_tokens=64,
            num_beams=1,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=False,
        )

        response_ids = output_ids[0, input_ids.shape[1]:]
        response = tokenizer.decode(
            response_ids, skip_special_tokens=False
        )
        print("Generated response:", response, flush=True)

        # Select the first generated SEG token.
        seg_positions = torch.where(
            output_ids[0] == model.seg_token_idx
        )[0]
        seg_positions = seg_positions[
            seg_positions >= input_ids.shape[1]
        ]
        if seg_positions.numel() == 0:
            raise RuntimeError(
                "No generated SEG token. No mask will be fabricated."
            )

        seg_position = int(seg_positions[0])

        # Recompute hidden states deterministically for the generated sequence.
        # Follow the official decoder's next-token alignment convention.
        replay_ids = output_ids[:, :-1]
        replay = model(
            input_ids=replay_ids,
            attention_mask=torch.ones_like(replay_ids),
            images=images_clip,
            past_key_values=None,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden = replay.hidden_states
        assert isinstance(hidden, torch.Tensor), type(hidden)

        preceding_position = seg_position - 1
        preceding_images = int(
            (replay_ids[0, :preceding_position] == IMAGE_TOKEN_INDEX).sum()
        )
        expanded_position = (
            preceding_position
            + preceding_images * (patches_per_image - 1)
        )
        expected_length = (
            replay_ids.shape[1]
            + int((replay_ids == IMAGE_TOKEN_INDEX).sum())
            * (patches_per_image - 1)
        )
        assert hidden.shape[1] == expected_length
        assert 0 <= expanded_position < hidden.shape[1]

        seg_hidden = hidden[:, expanded_position, :]
        assert bool(torch.isfinite(seg_hidden).all())

        projection = model.get_model().text_hidden_fcs[0]
        projection_dtype = next(projection.parameters()).dtype
        text_embedding = projection(
            seg_hidden.to(projection_dtype)
        ).float()
        assert bool(torch.isfinite(text_embedding).all())

        # Encode each reference separately with SAM.
        transform = ResizeLongestSide(1024)
        sam_embeddings = []
        resize_shape = None

        for reference in [reference_a, reference_b]:
            array = np.array(reference)
            resized = transform.apply_image(array)
            resize_shape = resized.shape[:2]

            tensor = preprocess(
                torch.from_numpy(resized)
                .permute(2, 0, 1)
                .contiguous()
            ).unsqueeze(0).to(device="cuda", dtype=torch.float32)

            embedding = model.get_visual_embs(tensor)
            assert bool(torch.isfinite(embedding).all())
            sam_embeddings.append(embedding)

        # Experimental, untrained fusion at corresponding map-grid locations.
        fused_embedding = {
            "mean": torch.stack(sam_embeddings, dim=0).mean(dim=0),
            "a_only": sam_embeddings[0],
            "b_only": sam_embeddings[1],
        }[case["fusion"]]

        sparse, dense = sam.prompt_encoder(
            points=None,
            boxes=None,
            masks=None,
            text_embeds=text_embedding.unsqueeze(1),
        )

        low_res_masks, _ = sam.mask_decoder(
            image_embeddings=fused_embedding,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse.float(),
            dense_prompt_embeddings=dense.float(),
            multimask_output=False,
        )

        logits = sam.postprocess_masks(
            low_res_masks,
            input_size=resize_shape,
            original_size=(256, 256),
        )[0, 0].float()

        assert bool(torch.isfinite(logits).all()), "Non-finite mask scores."

        prediction = logits.cpu().numpy() > 0



    probabilities = logits.sigmoid().cpu().numpy()
    np.save(folder + "/probabilities.npy", probabilities)
    np.save(folder + "/mask_logits.npy", logits.cpu().numpy())

    Image.fromarray(prediction.astype(np.uint8) * 255).save(
        folder + "/prediction.png"
    )

    result = {
        "case": case["name"],
        "query": case["query"],
        "predicted_pixels": int(prediction.sum()),
        "all_scores_finite": True,
        "iou": None,
        "response": response,
    }

    if case["target_box"] is not None:
        target_image = Image.new("L", (256, 256), 0)
        ImageDraw.Draw(target_image).rectangle(
            case["target_box"], fill=255
        )
        target_image.save(folder + "/ground_truth.png")
        truth = np.array(target_image) > 0

        intersection = np.logical_and(prediction, truth).sum()
        union = np.logical_or(prediction, truth).sum()
        result["iou"] = (
            float(intersection / union) if union else 1.0
        )
        result["target_pixels"] = int(truth.sum())

    with open(folder + "/metrics.json", "w") as handle:
        json.dump(result, handle, indent=2)

    print("CASE RESULT:", json.dumps(result), flush=True)
    return result


cases = [
    {
        "name": "select_a_mean",
        "fusion": "mean",
        "b": normal_b,
        "query": "Please segment the red square in LOCATION_1.",
        "target_box": (32, 96, 79, 159),
    },
    {
        "name": "select_a_a_only",
        "fusion": "a_only",
        "b": normal_b,
        "query": "Please segment the red square in LOCATION_1.",
        "target_box": (32, 96, 79, 159),
    },
    {
        "name": "select_a_b_only",
        "fusion": "b_only",
        "b": normal_b,
        "query": "Please segment the red square in LOCATION_1.",
        "target_box": (32, 96, 79, 159),
    },
]
results = []

for case in cases:
    print("\nSTARTING:", case["name"], flush=True)
    try:
        results.append(run_case(case))
    except Exception as error:
        import traceback
        traceback.print_exc()
        results.append({
            "case": case["name"],
            "error": str(error),
            "iou": None,
        })
    torch.cuda.empty_cache()

comparisons = {}
base_path = output_root + "/between_original/probabilities.npy"

if os.path.exists(base_path):
    base = np.load(base_path)

    for name in [
        "between_moved_reference",
        "between_missing_reference",
        "select_reference_a",
    ]:
        path = output_root + "/" + name + "/probabilities.npy"
        if os.path.exists(path):
            other = np.load(path)
            comparisons[name] = {
                "mean_absolute_probability_change":
                    float(np.abs(base - other).mean()),
                "fraction_of_binary_pixels_changed":
                    float(np.mean((base > 0.5) != (other > 0.5))),
            }

report = {
    "model": "xinlai/LISA-7B-v1",
    "language_model": "4-bit",
    "sam_precision": "float32",
    "inputs": "two separate images aligned to one map grid, plus text",
    "fusion": "mean versus A-only versus B-only SAM features",
    "training_performed": False,
    "target_definition":
        "reference A red square in all three cases",
    "results": results,
    "sensitivity_comparisons": comparisons,
    "limitations": [
        "Synthetic diagnostic cases, not dataset-wide evaluation.",
        "Mean feature fusion has not been trained.",
        "Output changes alone do not prove correct spatial reasoning.",
        "The missing-reference case has no defined target or IoU.",
    ],
}

with open(output_root + "/report.json", "w") as handle:
    json.dump(report, handle, indent=2)

print("\nFINAL REPORT", flush=True)
print(json.dumps(report, indent=2), flush=True)
