# Models

Free Geometry needs no weights of its own: it adapts each released model at test time and restores the released weights
after every scene. All five models are downloaded from their official Hugging Face repositories:

```bash
python scripts/fetch_weights.py                        # all five -> weights/ (or --weights DIR, env FG_WEIGHTS)
python scripts/fetch_weights.py --models vggt,da3      # only the ones you need (same names as --model)
```

The script checks every file against the sha256 of the file used for the paper and stops on a mismatch.

| Model | `--model` | Hugging Face repository | File | Size | Where it goes |
|---|---|---|---|---|---|
| VGGT | `vggt` | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) | `model.pt` | 5.0 GB | `weights/VGGT-1B/` |
| Depth Anything 3-Giant | `da3` | [`depth-anything/DA3-GIANT-1.1`](https://huggingface.co/depth-anything/DA3-GIANT-1.1) | `model.safetensors` | 5.4 GB | Hugging Face cache |
| VGGT-Ω | `vggt_omega` | [`facebook/VGGT-Omega`](https://huggingface.co/facebook/VGGT-Omega) (gated) | `vggt_omega_1b_416_reproduce.pt` | 4.6 GB | `weights/VGGT-Omega/` |
| π³ | `pi3` | [`yyfz233/Pi3`](https://huggingface.co/yyfz233/Pi3) | `model.safetensors` | 3.8 GB | `weights/Pi3/` |
| DVLT | `dvlt` | [`nvidia/dvlt`](https://huggingface.co/nvidia/dvlt) | `model.safetensors` | 0.5 GB | `weights/DVLT/` |

Notes:
- **VGGT-Ω is gated.** Accept its licence on its Hugging Face page, then run `hf auth login` before
  `fetch_weights.py`.
- **Depth Anything 3-Giant** is loaded by DVLT through its Hugging Face id, so it stays in the Hugging Face cache
  (`HF_HOME`, default `~/.cache/huggingface`) instead of `weights/`.
- For VGGT, π³ and DVLT the script also fetches `config.json`, which DVLT's loaders read next to the weights.
- Each model has its own licence (see its model card). Check it before any commercial use.

## Baselines

The test-time adaptation baselines use the same weights. They need nothing else, with two exceptions:
- **TCO** uses its official code, cloned by `setup_third_party.sh`.
- **Self-Geometry** uses SuperPoint + LightGlue matches. LightGlue downloads its two small weight files on first use.

## How a model is wired in

Each model has a config file `configs/models/<model>.yaml` and an adapter `free_geometry/models/<model>.py`:
- **The config file** gives DVLT's model config and checkpoint, plus the few settings in which the model differs from the
  default protocol.
- **The adapter** exposes the same small interface for every model (`free_geometry/models/base.py`): a frozen prediction,
  a differentiable forward pass that returns cameras and depth, the network whose normalization layers are trained, and
  the final prediction after adaptation.

| Model | What differs from the default protocol |
|---|---|
| VGGT | two memory options (`slim_tokens`, `fp16_frozen_weights`), used for the paper's runs |
| Depth Anything 3-Giant | cameras from its camera decoder (DA3's own default); reference view `first`, from DVLT's config |
| VGGT-Ω | none |
| π³ | no reference view, so the 15 extra consensus members are all near-full subsets (`rand30:1;rand28:2;rand26:3;rand24:9`) |
| DVLT | cameras from its ray map; the pose loss is split into a rotation and a translation-direction term, each ×3 |

To add another model, write an adapter with this interface and a config file. The method code (`free_geometry/method/`)
does not change.
