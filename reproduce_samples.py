"""Render recorded prompts with their original seeds and compare saved images."""

import argparse
import csv
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from generate import render_all_with_one_pipeline, setup_runtime_env


def select_records(path, image_ids=None, samples_per_behavior=1):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if image_ids:
        lookup = {record["image_id"]: record for record in records}
        unknown = [image_id for image_id in image_ids if image_id not in lookup]
        if unknown:
            raise ValueError(f"Image IDs missing from prompt log: {unknown}")
        return [lookup[image_id] for image_id in image_ids]
    selected = []
    counts = {}
    for record in records:
        behavior = record["behavior"]
        if counts.get(behavior, 0) < samples_per_behavior:
            selected.append(record)
            counts[behavior] = counts.get(behavior, 0) + 1
    if not selected:
        raise ValueError("The prompt log contains no samples")
    return selected


def compare_images(records, out_dir):
    from PIL import Image, ImageChops, ImageStat

    rows = []
    for record in records:
        image_id = record["image_id"]
        original_path = out_dir / "originals" / f"{image_id}.png"
        generated_path = out_dir / "images" / f"{image_id}.png"
        with Image.open(original_path) as original, Image.open(generated_path) as generated:
            expected_size = (record["width"], record["height"])
            if original.size != expected_size or generated.size != expected_size:
                raise ValueError(f"Unexpected image size: {image_id}")
            diff = ImageChops.difference(original.convert("RGB"), generated.convert("RGB"))
            exact_pixels = diff.getbbox() is None
            mean_abs_difference = sum(ImageStat.Stat(diff).mean) / 3
        rows.append({
            "image_id": image_id,
            "behavior": record["behavior"],
            "seed": record["seed"],
            "exact_pixels": exact_pixels,
            "mean_absolute_difference_0_255": mean_abs_difference,
            "original_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
            "generated_sha256": hashlib.sha256(generated_path.read_bytes()).hexdigest(),
            "original_image": f"originals/{image_id}.png",
            "generated_image": f"images/{image_id}.png",
        })
    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    panels = []
    for row in rows:
        panels.append(
            f'<section><h2>{html.escape(row["behavior"])} · seed {row["seed"]}</h2>'
            f'<p>Identical pixels: {row["exact_pixels"]}; '
            f'MAE: {row["mean_absolute_difference_0_255"]:.4f}</p>'
            '<div class="pair">'
            f'<figure><img src="{row["original_image"]}"><figcaption>Original</figcaption></figure>'
            f'<figure><img src="{row["generated_image"]}"><figcaption>Regenerated</figcaption></figure>'
            '</div></section>'
        )
    (out_dir / "comparison.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Attribute-Synthetic reproduction samples</title>'
        '<style>body{font-family:system-ui;margin:24px}main{display:flex;flex-wrap:wrap;gap:24px}'
        '.pair{display:flex;gap:8px}figure{margin:0}img{width:256px;max-width:44vw}'
        'figcaption{text-align:center}h2{font-size:18px}</style>'
        '<h1>Original and regenerated images</h1><main>' + ''.join(panels) + '</main></html>',
        encoding="utf-8",
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt_log", type=Path, required=True)
    parser.add_argument("--original_images", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("../reproduction_samples"))
    parser.add_argument("--image_ids", default="", help="Comma-separated IDs; otherwise select the first sample of each behavior")
    parser.add_argument("--samples_per_behavior", type=int, default=1)
    parser.add_argument("--quantization", choices=["nf4", "fp8"], default="nf4")
    parser.add_argument("--sampler_preset", choices=["V4_TURBO_12", "V4_DEFAULT_20", "V4_QUALITY_48"], default="V4_TURBO_12")
    parser.add_argument("--cuda_visible_devices", default="0")
    parser.add_argument("--scratch_root", default=".cache/runtime")
    parser.add_argument("--prepare_only", action="store_true", help="Save exact inputs and original copies without loading a model")
    args = parser.parse_args()
    if args.samples_per_behavior < 1:
        parser.error("--samples_per_behavior must be positive")

    requested = [value.strip() for value in args.image_ids.split(",") if value.strip()]
    records = select_records(args.prompt_log, requested, args.samples_per_behavior)
    dimensions = {(record["width"], record["height"]) for record in records}
    if len(dimensions) != 1:
        parser.error("Selected samples must have the same dimensions")
    width, height = dimensions.pop()
    for record in records:
        image_id = record["image_id"]
        if Path(image_id).name != image_id:
            raise ValueError(f"Invalid image ID: {image_id}")
        if not (args.original_images / f"{image_id}.png").is_file():
            raise FileNotFoundError(args.original_images / f"{image_id}.png")
        prompt_string = json.dumps(record["prompt"], ensure_ascii=False, separators=(",", ":"))
        if record["prompt_string"] != prompt_string:
            raise ValueError(f"Recorded prompt JSON and string disagree: {image_id}")

    out_dir = args.out_dir.resolve()
    for name in ["prompts", "originals", "images"]:
        (out_dir / name).mkdir(parents=True, exist_ok=True)
    jobs = []
    for record in records:
        image_id = record["image_id"]
        prompt_path = out_dir / "prompts" / f"{image_id}.json"
        prompt_path.write_text(json.dumps(record["prompt"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        shutil.copy2(args.original_images / f"{image_id}.png", out_dir / "originals" / f"{image_id}.png")
        jobs.append((prompt_path, out_dir / "images" / f"{image_id}.png", record["seed"]))
    (out_dir / "selected_records.jsonl").write_text(
        ''.join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8"
    )
    report = {
        "status": "prepared",
        "source_prompt_log": str(args.prompt_log.resolve()),
        "source_images": str(args.original_images.resolve()),
        "quantization": args.quantization,
        "weights_repo": f"ideogram-ai/ideogram-4-{args.quantization}",
        "sampler_preset": args.sampler_preset,
        "width": width,
        "height": height,
        "sample_count": len(records),
        "cuda_visible_devices": args.cuda_visible_devices,
        "samples": [{"image_id": r["image_id"], "seed": r["seed"]} for r in records],
    }

    def write_report():
        (out_dir / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_report()
    print(f"Prepared {len(records)} recorded prompts and seeds in {out_dir}", flush=True)
    if args.prepare_only:
        return
    try:
        setup_runtime_env(args.cuda_visible_devices, args.scratch_root)
        import torch
        from ideogram4 import PRESETS
        from huggingface_hub.constants import HF_HUB_CACHE

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; rendering requires GPU access")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["torch_build"] = torch.__version__
        report["cuda_runtime"] = torch.version.cuda
        report["render_dtype"] = "bfloat16"
        report["tf32_matmul"] = True
        report["versions"] = {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "bitsandbytes", "huggingface_hub", "Pillow"]
        }
        preset = PRESETS[args.sampler_preset]
        report["sampler"] = {
            "num_steps": preset.num_steps,
            "guidance_schedule": list(preset.guidance_schedule),
            "mu": preset.mu,
            "std": preset.std,
        }
        ref = Path(HF_HUB_CACHE) / f"models--ideogram-ai--ideogram-4-{args.quantization}" / "refs/main"
        if ref.is_file():
            report["model_cache_revision"] = ref.read_text().strip()
        report["status"] = "rendering"
        write_report()
        render_all_with_one_pipeline(jobs, SimpleNamespace(
            width=width, height=height, quantization=args.quantization,
            sampler_preset=args.sampler_preset, cuda_visible_devices=args.cuda_visible_devices,
            scratch_root=args.scratch_root,
        ))
        report["comparisons"] = compare_images(records, out_dir)
        report["exact_pixel_matches"] = sum(row["exact_pixels"] for row in report["comparisons"])
        report["status"] = "complete"
        write_report()
        print(f'Complete: {report["exact_pixel_matches"]}/{len(records)} exact pixel matches; {out_dir / "comparison.html"}', flush=True)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        write_report()
        raise


if __name__ == "__main__":
    main()
