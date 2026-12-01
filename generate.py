"""Generate structured prompts, optional Ideogram 4 images and degraded JPEGs.

Prompt-only (standard library):
  python generate.py --out_dir outputs/preview --num_per_behavior 2

Render originals and automatically save degraded JPEGs (install render dependencies):
  python generate.py --out_dir outputs/images --render --cuda_visible_devices 0

Templates were restored from the saved Attribute-Synthetic prompts.
See README.md for setup, outputs, and the scope of reproducibility.
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# 1) Behavior labels
# -----------------------------
BEHAVIORS = [
    "Smoking",
    "Drinking Alcohol",
    "Fighting",
    "Holding Knife",
    "Holding Gun",
    "Lying on Ground",
    "Climbing Fence",
    "Riding Bicycle",
    "Holding Cane",
    "Holding Child",
    "Using Wheelchair",
    "Using Crutches",
]

ADULT_ONLY = {
    "Drinking Alcohol",
    "Fighting",
    "Holding Gun",
    "Holding Knife",
    "Smoking",
}

MULTI_PERSON_BEHAVIORS = {
    "Fighting",
}

ACTION_SUMMARY = {
    "Smoking": "smoking a cigarette",
    "Drinking Alcohol": "drinking alcohol from a bottle or can",
    "Fighting": "in a street fight",
    "Holding Knife": "holding a knife",
    "Holding Gun": "holding a gun",
    "Lying on Ground": "lying on the ground",
    "Climbing Fence": "climbing a fence",
    "Riding Bicycle": "riding a bicycle",
    "Holding Cane": "holding a walking cane",
    "Holding Child": "holding a child in their arms",
    "Using Wheelchair": "using a wheelchair",
    "Using Crutches": "using crutches",
}


# -----------------------------
# 2) Attribute pools
# -----------------------------
GENDERS = ["man", "woman"]
ADULT_AGES = ["young adult", "middle-aged adult", "older adult"]
GENERAL_AGES = ["teenager", "young adult", "middle-aged adult", "older adult"]
BODY_TYPES = ["slim build", "average build", "heavy build"]
HEIGHTS = ["short", "average height", "tall"]

HAIR = [
    "short black hair",
    "short brown hair",
    "short dark blond hair",
    "curly black hair",
    "shoulder-length black hair",
    "shoulder-length brown hair",
    "long black hair tied back",
    "long dark brown hair",
    "short gray hair",
]

UPPER_CLOTHES = [
    "hoodie",
    "jacket",
    "trench coat",
    "denim jacket",
    "sweatshirt",
    "T-shirt",
    "polo shirt",
    "blazer",
    "winter coat",
]

UPPER_COLORS = ["black", "gray", "navy", "brown", "beige", "green", "white", "red", "blue"]
LOWER_CLOTHES = ["jeans", "slacks", "cargo pants", "shorts", "jogger pants", "skirt"]
LOWER_COLORS = ["black", "gray", "blue", "brown", "beige", "green"]
SHOES = ["dark sneakers", "white sneakers", "black shoes", "brown boots", "running shoes"]
ACCESSORIES = [
    "none",
    "backpack",
    "shoulder bag",
    "tote bag",
    "briefcase",
    "cap",
    "glasses",
    "face mask",
]

# Side/back-biased viewpoints work better for CCTV-like examples.
VIEWPOINTS = [
    "left-side view",
    "right-side view",
    "back view",
    "rear three-quarter view",
    "side view",
]

SCENES = [
    "sidewalk beside a road",
    "quiet residential street",
    "crosswalk area",
    "subway station entrance",
    "convenience store frontage",
    "parking lot walkway",
    "fenced alleyway",
    "public park pathway",
    "campus walkway",
    "building entrance area",
]

LIGHTING = [
    "overcast daylight",
    "soft daylight",
    "dim evening light",
    "harsh noon light",
    "nighttime under streetlights",
]

CAMERA_STYLES = [
    "CCTV-style photograph",
    "surveillance-style photograph",
    "pedestrian monitoring image",
]

VISUAL_QUALITY = [
    "slightly grainy",
    "slightly blurry",
    "low-resolution",
    "compressed",
]


# -----------------------------
# 3) Utilities
# -----------------------------
def validate_resolution(width: int, height: int) -> None:
    if width < 256 or width > 2048 or height < 256 or height > 2048:
        raise ValueError(
            f"Ideogram4 resolution should be between 256 and 2048. Got {width}x{height}."
        )
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(
            f"Ideogram4 width/height must be multiples of 16. Got {width}x{height}."
        )


def sample_person_attrs(behavior: str) -> Dict[str, str]:
    age_pool = ADULT_AGES if behavior in ADULT_ONLY else GENERAL_AGES
    return {
        "gender": random.choice(GENDERS),
        "age": random.choice(age_pool),
        "body_type": random.choice(BODY_TYPES),
        "height": random.choice(HEIGHTS),
        "hair": random.choice(HAIR),
        "upper_color": random.choice(UPPER_COLORS),
        "upper_clothes": random.choice(UPPER_CLOTHES),
        "lower_color": random.choice(LOWER_COLORS),
        "lower_clothes": random.choice(LOWER_CLOTHES),
        "shoes": random.choice(SHOES),
        "accessory": random.choice(ACCESSORIES),
        "viewpoint": random.choice(VIEWPOINTS),
    }


def person_base_desc(attrs: Dict[str, str]) -> str:
    desc = (
        f"A {attrs['age']} {attrs['gender']} with {attrs['hair']}. "
        f"The person is {attrs['height']} with {attrs['body_type']}. "
        f"The person is wearing a {attrs['upper_color']} {attrs['upper_clothes']}, "
        f"{attrs['lower_color']} {attrs['lower_clothes']}, and {attrs['shoes']}. "
        f"The subject is shown in {attrs['viewpoint']}. "
        "The full body is visible, including the full head, face, torso, arms, legs, and feet. "
        "Do not crop the top of the head or the face. "
        "The pedestrian appears large in the frame."
    )
    if attrs["accessory"] != "none":
        desc += f" The person has {attrs['accessory']}."
    return desc


def second_person_desc() -> str:
    gender = random.choice(GENDERS)
    age = random.choice(["young adult", "middle-aged adult"])
    upper_color = random.choice(UPPER_COLORS)
    upper_clothes = random.choice(["hoodie", "jacket", "sweatshirt", "coat"])
    lower_color = random.choice(LOWER_COLORS)
    lower_clothes = random.choice(["jeans", "slacks", "cargo pants", "jogger pants"])
    return (
        f"Another {age} {gender} wearing a {upper_color} {upper_clothes} and "
        f"{lower_color} {lower_clothes}."
    )


def pick_background(behavior: str, scene: str) -> str:
    if behavior == "Riding Bicycle":
        return f"A sidewalk, bike lane, or quiet street area near a {scene}."
    if behavior in ["Holding Cane", "Using Crutches"]:
        return f"A sidewalk or pedestrian walkway near a {scene}."
    if behavior == "Holding Child":
        return f"A public sidewalk or pedestrian area near a {scene}."
    if behavior == "Using Wheelchair":
        return f"An accessible sidewalk or building entrance area near a {scene}."
    if behavior == "Climbing Fence":
        return f"A fenced or restricted area near a {scene}."
    return f"A public outdoor area near a {scene}."


def sample_bboxes(
    width: int,
    height: int,
    multi_person: bool = False,
    lying: bool = False,
) -> Tuple[List[int], Optional[List[int]], List[int]]:
    W, H = width, height

    if lying:
        main_bbox = [int(0.08 * W), int(0.50 * H), int(0.94 * W), int(0.92 * H)]
        second_bbox = None
        object_bbox = [int(0.60 * W), int(0.72 * H), int(0.88 * W), int(0.91 * H)]
        return main_bbox, second_bbox, object_bbox

    if not multi_person:
        # Large pedestrian but with extra headroom to avoid face cropping.
        x1 = int(random.uniform(0.16, 0.22) * W)
        y1 = int(random.uniform(0.01, 0.05) * H)
        x2 = int(random.uniform(0.68, 0.80) * W)
        y2 = int(random.uniform(0.92, 0.98) * H)
        main_bbox = [x1, y1, x2, y2]
        second_bbox = None
    else:
        main_bbox = [int(0.05 * W), int(0.06 * H), int(0.56 * W), int(0.96 * H)]
        second_bbox = [int(0.44 * W), int(0.12 * H), int(0.94 * W), int(0.96 * H)]

    object_bbox = [int(0.56 * W), int(0.66 * H), int(0.86 * W), int(0.92 * H)]
    return main_bbox, second_bbox, object_bbox


def build_elements(
    behavior: str,
    attrs: Dict[str, str],
    width: int,
    height: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    W, H = width, height
    multi_person = behavior in MULTI_PERSON_BEHAVIORS
    lying = behavior == "Lying on Ground"

    main_bbox, second_bbox, object_bbox = sample_bboxes(W, H, multi_person=multi_person, lying=lying)
    base = person_base_desc(attrs)
    elements: List[Dict[str, Any]] = []
    behavior_variant: Optional[str] = None

    def add_main(desc: str, bbox: Optional[List[int]] = None) -> None:
        elements.append({"type": "obj", "bbox": bbox or main_bbox, "desc": desc})

    def add_second(desc: str) -> None:
        if second_bbox is not None:
            elements.append({"type": "obj", "bbox": second_bbox, "desc": desc})

    def add_object(desc: str, bbox: Optional[List[int]] = None) -> None:
        elements.append({"type": "obj", "bbox": bbox or object_bbox, "desc": desc})

    if behavior == "Smoking":
        add_main(base + " The person is smoking a cigarette with faint smoke visible.")
    elif behavior == "Drinking Alcohol":
        behavior_variant = random.choice(["a beer can", "a brown alcohol bottle"])
        add_main(
            base + f" The person is actively drinking from {behavior_variant} held to the mouth. "
            "The full head and face remain visible inside the frame."
        )
    elif behavior == "Fighting":
        add_main(base + " The person is fighting and throwing or blocking a punch.")
        add_second(second_person_desc() + " This person is fighting with the main subject.")
    elif behavior == "Holding Knife":
        add_main(base + " The person is holding a knife in one hand.")
    elif behavior == "Holding Gun":
        add_main(base + random.choice([
            " The person is holding a gun in one hand.",
            " The person is holding a gun in one hand and taking a shooting stance, "
            "with the arm extended forward as if preparing to shoot.",
        ]))
    elif behavior == "Lying on Ground":
        lying_bbox = [int(0.06 * W), int(0.50 * H), int(0.96 * W), int(0.92 * H)]
        add_main(base + " The person is lying horizontally on the ground.", bbox=lying_bbox)
    elif behavior == "Climbing Fence":
        add_main(
            base + " The person is climbing over a fence. Both hands are gripping the top of the fence, "
            "and one leg is lifted over it while the other leg remains on the original side. "
            "The posture clearly shows the person crossing to the other side of the fence."
        )
    elif behavior == "Riding Bicycle":
        behavior_variant = "bicycle"
        add_main(base + " The person is riding a bicycle.")
        add_object(
            "A clearly visible bicycle under the person",
            [int(0.05 * W), int(0.48 * H), int(0.95 * W), int(0.98 * H)],
        )
    elif behavior == "Holding Cane":
        behavior_variant = "walking cane"
        add_main(
            base + " The person is clearly holding a walking cane in one hand. "
            "The cane is long and clearly visible, extending from the person's hand down to the ground. "
            "The tip of the cane touches the ground, and the person is standing or walking while lightly leaning on it."
        )
        add_object(
            "A clearly visible long walking cane held in one hand, extending vertically down to the ground.",
            [int(0.50 * W), int(0.24 * H), int(0.82 * W), int(0.98 * H)],
        )
    elif behavior == "Holding Child":
        behavior_variant = random.choice(["an infant", "a toddler", "a young child", "a school-age kid"])
        add_main(
            base + f" The person is carrying {behavior_variant} in both arms against the chest and torso. "
            "The child is visibly smaller than the adult, held close to the adult's body, "
            "with the adult's arms wrapped around the child. "
            "The child is not standing separately; the child is being carried in the adult's arms."
        )
        add_object(
            f"{behavior_variant.capitalize()} being carried in the adult's arms, "
            "small body close to the adult's chest, clearly younger than the main person.",
            [int(0.30 * W), int(0.24 * H), int(0.76 * W), int(0.62 * H)],
        )
    elif behavior == "Using Wheelchair":
        behavior_variant = "wheelchair"
        add_main(
            base + " The person is seated in a clearly visible wheelchair, not standing and not walking. "
            "The wheelchair surrounds the seated person's lower body. "
            "Two large side wheels, a seat, armrests, and footrests are visible. "
            "The person's legs are positioned forward on the wheelchair footrests."
        )
        add_object(
            "A clearly visible wheelchair around and under the seated person, "
            "with two large side wheels, a seat, armrests, and footrests.",
            [int(0.06 * W), int(0.42 * H), int(0.94 * W), int(0.98 * H)],
        )
    elif behavior == "Using Crutches":
        behavior_variant = "pair of crutches"
        add_main(
            base + " The person is using a pair of crutches while standing or walking. "
            "There is one crutch under each arm, and both crutches extend from the armpits down to the ground. "
            "The crutch tips touch the pavement, and the person is leaning slightly on the crutches for support. "
            "The two crutches are clearly visible on both sides of the body."
        )
        add_object(
            "A pair of clearly visible crutches under the person's arms, "
            "one on each side of the body, extending down to the ground.",
            [int(0.08 * W), int(0.22 * H), int(0.92 * W), int(0.98 * H)],
        )
    else:
        raise ValueError(f"Unsupported behavior: {behavior}")

    bbox_meta = {
        "main_bbox": main_bbox,
        "second_bbox": second_bbox,
        "object_bbox": object_bbox,
        "multi_person": multi_person,
        "lying": lying,
        "behavior_variant": behavior_variant,
    }
    return elements, bbox_meta


def build_prompt(
    behavior: str,
    attrs: Dict[str, str],
    width: int = 256,
    height: int = 512,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    scene = random.choice(SCENES)
    lighting = random.choice(LIGHTING)
    camera_style = random.choice(CAMERA_STYLES)
    visual_quality = random.choice(VISUAL_QUALITY)

    person_summary = (
        f"a {attrs['age']} {attrs['gender']} with {attrs['hair']}, "
        f"wearing a {attrs['upper_color']} {attrs['upper_clothes']}, "
        f"{attrs['lower_color']} {attrs['lower_clothes']}, and {attrs['shoes']}"
    )

    high_level_description = (
        f"A realistic, muted, CCTV-style photograph of {person_summary} "
        f"{ACTION_SUMMARY[behavior]} in a public outdoor area."
    )

    style_description = {
        "aesthetics": f"realistic, muted, CCTV-like, {visual_quality}",
        "lighting": lighting,
        "photo": (
            "captured by a fixed surveillance camera mounted high above the scene, "
            "vertical full-body framing, centered subject, natural perspective, slightly soft background focus"
        ),
        "medium": "photograph",
    }

    background = pick_background(behavior, scene)
    elements, bbox_meta = build_elements(behavior, attrs, width, height)

    prompt = {
        "high_level_description": high_level_description,
        "style_description": style_description,
        "compositional_deconstruction": {
            "background": f"{background} The background is simple and secondary.",
            "elements": elements,
        },
    }

    prompt_meta = {
        "scene": scene,
        "lighting": lighting,
        "camera_style": camera_style,
        "visual_quality": visual_quality,
        **bbox_meta,
    }
    return prompt, prompt_meta


# -----------------------------
# 4) Runtime / rendering
# -----------------------------
def setup_runtime_env(cuda_visible_devices: str = "0", scratch_root: str = ".cache/runtime") -> None:
    """Configure local runtime caches while preserving Hugging Face authentication."""
    scratch = Path(scratch_root).expanduser().resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    cache_paths = {
        "TRITON_CACHE_DIR": scratch / "triton_cache",
        "TORCH_EXTENSIONS_DIR": scratch / "torch_extensions",
        "TMPDIR": scratch / "tmp",
    }
    for key, path in cache_paths.items():
        os.environ.setdefault(key, str(path))
        Path(os.environ[key]).expanduser().mkdir(parents=True, exist_ok=True)


def render_all_with_one_pipeline(render_jobs: List[Tuple[Path, Path, int]], args: argparse.Namespace) -> None:
    setup_runtime_env(args.cuda_visible_devices, args.scratch_root)

    import torch
    from ideogram4 import Ideogram4Pipeline, Ideogram4PipelineConfig, PRESETS

    QUANTIZATION_REPOS = {
        "nf4": "ideogram-ai/ideogram-4-nf4",
        "fp8": "ideogram-ai/ideogram-4-fp8",
    }

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = "cuda:0"
    preset = PRESETS[args.sampler_preset]

    print(f"[Load once] Loading Ideogram4 pipeline on {device}...")
    pipe = Ideogram4Pipeline.from_pretrained(
        config=Ideogram4PipelineConfig(weights_repo=QUANTIZATION_REPOS[args.quantization]),
        device=device,
        dtype=torch.bfloat16,
    )
    print("[Load once] Pipeline loaded.")

    for i, (prompt_path, image_path, seed) in enumerate(render_jobs):
        with open(prompt_path, "r", encoding="utf-8") as f:
            prompt_obj = json.load(f)

        prompt_str = json.dumps(prompt_obj, ensure_ascii=False, separators=(",", ":"))
        print(f"[Render {i+1}/{len(render_jobs)}] {image_path}")

        images = pipe(
            prompt_str,
            height=args.height,
            width=args.width,
            num_steps=preset.num_steps,
            guidance_schedule=preset.guidance_schedule,
            mu=preset.mu,
            std=preset.std,
            seed=seed,
            raise_on_caption_issues=False,
        )
        images[0].save(image_path)


# -----------------------------
# 5) Main
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/attribute-synthetic")
    parser.add_argument("--num_per_behavior", type=int, default=200)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--degradation_severity", choices=["light", "medium", "strong"], default="medium",
        help="Degradation strength applied automatically after image rendering",
    )
    parser.add_argument("--quantization", type=str, default="nf4", choices=["nf4", "fp8"])
    parser.add_argument("--sampler_preset", type=str, default="V4_TURBO_12")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--cuda_visible_devices", type=str, default="0")
    parser.add_argument("--scratch_root", type=str, default=".cache/runtime")
    parser.add_argument(
        "--behavior_subset",
        type=str,
        default="",
        help='Comma-separated subset of behaviors, e.g. "Smoking,Drinking Alcohol,Fighting"',
    )
    args = parser.parse_args()
    if args.num_per_behavior <= 0:
        parser.error("--num_per_behavior must be positive")
    if args.start_index < 0:
        parser.error("--start_index must be nonnegative")

    validate_resolution(args.width, args.height)
    if args.render:
        # Check CPU postprocessing dependencies before writing prompts or loading a model.
        try:
            from degraded import degrade_directory
        except ImportError as error:
            parser.error(
                f"Automatic degradation dependencies are unavailable ({error}). "
                'Install them with: python -m pip install -e ".[render]"'
            )
    random.seed(args.seed)

    behaviors = BEHAVIORS
    if args.behavior_subset.strip():
        requested = [b.strip() for b in args.behavior_subset.split(",") if b.strip()]
        unknown = [b for b in requested if b not in BEHAVIORS]
        if unknown:
            raise ValueError(f"Unknown behaviors in --behavior_subset: {unknown}")
        behaviors = requested

    out_dir = Path(args.out_dir)
    prompt_dir = out_dir / "prompts"
    prompt_string_dir = out_dir / "prompt_strings"
    image_dir = out_dir / "images"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt_string_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.csv"
    prompt_log_path = out_dir / "prompt_log.jsonl"
    if prompt_log_path.exists():
        prompt_log_path.unlink()

    fieldnames = [
        "image_id",
        "behavior",
        "age",
        "gender",
        "body_type",
        "height_attr",
        "hair",
        "upper_color",
        "upper_clothes",
        "lower_color",
        "lower_clothes",
        "shoes",
        "accessory",
        "viewpoint",
        "scene",
        "lighting",
        "camera_style",
        "visual_quality",
        "prompt_path",
        "prompt_string_path",
        "image_path",
    ]

    rows: List[Dict[str, Any]] = []
    render_jobs: List[Tuple[Path, Path, int]] = []
    idx = args.start_index

    for behavior in behaviors:
        for _ in range(args.num_per_behavior):
            attrs = sample_person_attrs(behavior)
            prompt, prompt_meta = build_prompt(behavior=behavior, attrs=attrs, width=args.width, height=args.height)

            image_id = f"{behavior.replace(' ', '_').lower()}_{idx:06d}"
            prompt_path = prompt_dir / f"{image_id}.json"
            prompt_string_path = prompt_string_dir / f"{image_id}.txt"
            image_path = image_dir / f"{image_id}.png"

            with open(prompt_path, "w", encoding="utf-8") as f:
                json.dump(prompt, f, ensure_ascii=False, indent=2)

            prompt_string = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
            with open(prompt_string_path, "w", encoding="utf-8") as f:
                f.write(prompt_string)

            row = {
                "image_id": image_id,
                "behavior": behavior,
                "age": attrs["age"],
                "gender": attrs["gender"],
                "body_type": attrs["body_type"],
                "height_attr": attrs["height"],
                "hair": attrs["hair"],
                "upper_color": attrs["upper_color"],
                "upper_clothes": attrs["upper_clothes"],
                "lower_color": attrs["lower_color"],
                "lower_clothes": attrs["lower_clothes"],
                "shoes": attrs["shoes"],
                "accessory": attrs["accessory"],
                "viewpoint": attrs["viewpoint"],
                "scene": prompt_meta["scene"],
                "lighting": prompt_meta["lighting"],
                "camera_style": prompt_meta["camera_style"],
                "visual_quality": prompt_meta["visual_quality"],
                "prompt_path": str(prompt_path),
                "prompt_string_path": str(prompt_string_path),
                "image_path": str(image_path),
            }
            rows.append(row)

            log_item = {
                "image_id": image_id,
                "behavior": behavior,
                "attrs": attrs,
                "prompt_meta": prompt_meta,
                "prompt": prompt,
                "prompt_string": prompt_string,
                "seed": args.seed + idx,
                "width": args.width,
                "height": args.height,
                "prompt_path": str(prompt_path),
                "prompt_string_path": str(prompt_string_path),
                "image_path": str(image_path),
            }
            with open(prompt_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_item, ensure_ascii=False) + "\n")

            if args.render:
                render_jobs.append((prompt_path, image_path, args.seed + idx))
                print(f"[Queue render] {image_id}")
            else:
                print(f"[Prompt only] {image_id}")

            idx += 1

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved manifest to: {manifest_path}")
    print(f"Saved prompts to:  {prompt_dir}")
    print(f"Saved prompt strings to: {prompt_string_dir}")
    print(f"Saved prompt log to: {prompt_log_path}")

    if args.render:
        render_all_with_one_pipeline(render_jobs, args)
        print(f"Saved images to:   {image_dir}")
        result = degrade_directory(
            image_dir, severity=args.degradation_severity, seed=args.seed, overwrite=True
        )
        print(f'Saved {result["processed"]} degraded JPEG images to: {image_dir}')


if __name__ == "__main__":
    main()
