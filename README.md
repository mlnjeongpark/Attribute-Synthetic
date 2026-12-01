# Attribute-Synthetic Generation
![text](assets/synthetic-samples.png)
Generate CCTV-like synthetic pedestrian images for
12 attributes based on [Ideogram 4](https://github.com/ideogram-oss/ideogram4). The attribute templates were reconstructed from the saved Attribute-Synthetic
prompts, including detailed fence climbing, alcohol containers, gun poses, child
age variants, and mobility aids.

## Files

```text
Attribute-Synthetic/
├── generate.py                 # Prompts, optional rendering, automatic degradation
├── reproduce_samples.py        # Replay recorded prompts/seeds and compare images
├── degraded.py                 # Batch CCTV degradation with *_degraded.jpg outputs
├── pyproject.toml              # Installation and optional rendering dependencies
├── src/ideogram4/              # Bundled Ideogram 4 inference package
├── LICENSE.md                 # Upstream Apache 2.0 code license
├── THIRD_PARTY_NOTICES.md      # Attribution and modifications
└── model_licenses/             # Upstream model license
```

## 1. Generate prompts without a GPU

Python **3.10 or newer** is required. Run these commands from this directory.
Prompt generation uses only the Python standard library; no installation, model
download, or GPU is required.

For a quick preview, generate two samples per attribute:

```bash
python3 generate.py \
  --out_dir outputs/prompt-preview \
  --num_per_behavior 2
```

To generate the full set of 2,400 prompts:

```bash
python3 generate.py \
  --out_dir outputs/prompts-2400 \
  --num_per_behavior 200 \
  --width 256 \
  --height 512 \
  --seed 0
```

## 2. Install image rendering dependencies

Image rendering uses an NVIDIA CUDA GPU and the bundled Ideogram 4 inference
package. Create an environment and install the `render` extra, which also includes
the OpenCV and NumPy dependencies for automatic degradation:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[render]"
```

The rendering dependencies include `torch>=2.11`, `bitsandbytes>=0.49.2`, and
`transformers>=5.16,<6`. The Transformers range matches the Qwen3-VL text
encoder and causal-mask API used by the bundled inference code. The tokenizer
loads with the text encoder configuration explicitly supplied.
Use a CUDA-enabled PyTorch installation compatible with your machine.

Sample replay was tested on an NVIDIA RTX A5000 with PyTorch `2.13.0+cu130`,
Transformers `5.16.1`, bitsandbytes `0.50.2`, and Hugging Face Hub `1.29.0`.

The model weights require Hugging Face access. Accept the access conditions for
[ideogram-ai/ideogram-4-nf4](https://huggingface.co/ideogram-ai/ideogram-4-nf4)
or [ideogram-ai/ideogram-4-fp8](https://huggingface.co/ideogram-ai/ideogram-4-fp8),
then authenticate:

```bash
hf auth login
```

The generator preserves the existing Hugging Face authentication and cache
settings. To use a project-local model cache, set `HF_HOME` **before** logging in:

```bash
export HF_HOME="$PWD/.cache/huggingface"
hf auth login
```

## 3. Generate images

The following command writes the prompts, renders all 2,400 original PNG images,
then automatically applies `degraded.py` to save 2,400 `*_degraded.jpg` images
beside them. The model is loaded once, and images are rendered sequentially.
The default degradation severity is `medium`, using `--seed` as the base seed.

```bash
python generate.py \
  --out_dir outputs/attribute-synthetic \
  --num_per_behavior 200 \
  --width 256 \
  --height 512 \
  --seed 0 \
  --render \
  --quantization nf4 \
  --sampler_preset V4_TURBO_12 \
  --cuda_visible_devices 0
```

No separate degradation command is needed for this workflow. To change the
strength, pass `--degradation_severity light` or `--degradation_severity strong`.

For a small run of selected attributes,:

```bash
python generate.py \
  --out_dir outputs/selected-preview \
  --behavior_subset "Climbing Fence,Holding Child,Using Wheelchair" \
  --num_per_behavior 2 \
  --render \
```

After installation, `attribute-synthetic` accepts the same arguments as
`python generate.py`. Run `python3 generate.py --help` for all options.

## Attributes and indexing

The default generation order is:

| Attribute | Filename prefix | Indices with 200 samples per attribute |
| --- | --- | --- |
| Smoking | `smoking` | 000000–000199 |
| Drinking Alcohol | `drinking_alcohol` | 000200–000399 |
| Fighting | `fighting` | 000400–000599 |
| Holding Knife | `holding_knife` | 000600–000799 |
| Holding Gun | `holding_gun` | 000800–000999 |
| Lying on Ground | `lying_on_ground` | 001000–001199 |
| Climbing Fence | `climbing_fence` | 001200–001399 |
| Riding Bicycle | `riding_bicycle` | 001400–001599 |
| Holding Cane | `holding_cane` | 001600–001799 |
| Holding Child | `holding_child` | 001800–001999 |
| Using Wheelchair | `using_wheelchair` | 002000–002199 |
| Using Crutches | `using_crutches` | 002200–002399 |

The index is global across attributes. `--behavior_subset` uses the supplied
order, and `--start_index` changes the initial index. The image seed is
`--seed + global_index`; `--seed` also initializes Python's prompt sampling.

## Outputs

```text
outputs/attribute-synthetic/
├── manifest.csv
├── prompt_log.jsonl
├── prompts/
│   └── climbing_fence_001200.json
├── prompt_strings/
│   └── climbing_fence_001200.txt
└── images/
    ├── climbing_fence_001200.png
    └── climbing_fence_001200_degraded.jpg
```

- `prompts/*.json`: readable structured prompts with descriptions and boxes.
- `prompt_strings/*.txt`: minified JSON strings passed to the image model.
- `prompt_log.jsonl`: prompts, sampled person attributes, scene and box metadata,
  behavior variants, image seeds, dimensions, and output paths.
- `manifest.csv`: sample identifiers, attributes, scene information, and paths.
- `images/*.png`: generated only when `--render` is supplied.
- `images/*_degraded.jpg`: saved automatically after rendering; the original
  dimensions are preserved.

Use a separate output directory for each run. Running again in the same
directory rewrites the manifest, prompt log, and matching prompt/image files.
After rendering, degradation refreshes the JPEG variants in that image directory
so they match the current originals and severity. The command does not resume
an earlier run or remove unrelated old files.

## Main options

| Option | Default | Meaning |
| --- | --- | --- |
| `--out_dir` | `outputs/attribute-synthetic` | Output directory |
| `--num_per_behavior` | `200` | Samples per selected attribute |
| `--width`, `--height` | `256`, `512` | Dimensions; multiples of 16 within 256–2048 |
| `--seed` | `0` | Prompt sampling seed and image seed base |
| `--start_index` | `0` | Initial global filename index |
| `--behavior_subset` | all 12 attributes | Comma-separated, case-sensitive attribute names |
| `--render` | disabled | Render originals and automatically save degraded JPEGs |
| `--degradation_severity` | `medium` | Automatic degradation strength: `light`, `medium`, or `strong` |
| `--quantization` | `nf4` | Model weights: `nf4` or `fp8` |
| `--sampler_preset` | `V4_TURBO_12` | Also supports `V4_DEFAULT_20` and `V4_QUALITY_48` |
| `--cuda_visible_devices` | `0` | GPU visibility for rendering |
| `--scratch_root` | `.cache/runtime` | Runtime temporary and compilation caches |

## CCTV degradation

`generate.py --render` already applies this step automatically, using
`--degradation_severity` and `--seed`. The `render` extra includes its dependencies.
The replay helper saves its original comparisons; use the commands below to
degrade replay samples or other existing images separately.

For standalone CPU degradation, install only the `degrade` extra:

```bash
python -m pip install -e ".[degrade]"
```

From this directory, process every image under the sibling
`../reproduction_samples/` folder, including `images/` and `originals/`:

```bash
python degraded.py \
  --input_dir <generated_images_dir>
```

Each output is saved beside its source with the suffix `_degraded.jpg`, for
example `images/climbing_fence_001200_degraded.jpg`. Source images are preserved,
and existing degraded images are excluded from the input scan. The default
severity is `medium`; resolution is preserved while downsampling, blur, noise,
JPEG artifacts, brightness/contrast changes, gamma, and desaturation are applied.

To change the severity and seed:

```bash
python degraded.py \
  --input_dir <<generated_images_dir>> \
  --severity strong \
  --seed 0
```

An image's degradation is reproducible for a fixed seed and path relative to the
input directory. The standalone command skips existing outputs; add `--overwrite`
to regenerate them. To reproduce `generate.py` postprocessing separately, use
`--input_dir <out_dir>/images` with the same seed and severity. After installation,
`attribute-synthetic-degrade` accepts the same options. Standalone degradation
uses CPU OpenCV and NumPy and does not require the rendering dependencies.

## Attribution and licenses

The bundled inference code is based on
[Ideogram 4](https://github.com/ideogram-oss/ideogram4). See
[LICENSE.md](LICENSE.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and the
[upstream model license](model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL).
Model weights are downloaded separately.

## Teaser figure

The repository cover uses the supplied original/degraded pairs in `assets/`.
`assets/teaser.png` is the README preview, and `assets/teaser.svg` is the
self-contained vector version with editable text. To rebuild the cover:

```bash
python -m pip install matplotlib Pillow
python assets/make_teaser.py
```

## Citation

Please cite our paper when using this pipeline:

```bibtex
@article{park2025open,
  title={Open-Attribute Recognition for Person Retrieval: Finding People Through Distinctive and Novel Attributes},
  author={Park, Minjeong and Park, Hongbeen and Lee, Sangwon and Jang, Yoonha and Kim, Jinkyu},
  journal={arXiv preprint arXiv:2508.01389},
  year={2025}
}
```
