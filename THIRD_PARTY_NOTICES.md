# Third-party notices

The inference package under `src/ideogram4/` is adapted from the local Ideogram
repository at revision
`27ae4029a7f98ede54d7b3b226aa24cb01420142`.
The upstream project is [Ideogram 4](https://github.com/ideogram-oss/ideogram4).
Its Apache License 2.0 is preserved in [LICENSE.md](LICENSE.md).

`generate.py` is adapted from the custom
`make_behavior_dataset_simple_prompt_2.py` generator in that repository.
The release restores the observed attribute descriptions and variants from the
saved Attribute-Synthetic prompts, limits the default behavior list to the
12 dataset attributes, and uses portable runtime cache paths.
The rendering dependency ranges constrain Transformers and Hugging Face Hub to
versions compatible with the bundled model-loading code. In
`src/ideogram4/pipeline_ideogram4.py`, the tokenizer receives the text encoder
configuration explicitly because the tokenizer subfolder has no model config;
this supports the Transformers 5 tokenizer-loading API without modifying the
saved tokenizer or model weights.

The upstream runtime package is kept intact, including modules imported by its
package initializer and its bundled system-prompt text file.

Model weights are downloaded separately and are not included in this repository.
The upstream model license is preserved in
[model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL](model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL).
