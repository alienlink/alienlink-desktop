# Image models AlienLink could add

Research of 15 December 2026, for the Images page's model bundles. The installed image engine
(stable-diffusion.cpp `sd-server`, commit 1f84309) has 50 text-to-image recipes; these were checked against
the engine's own docs (`docs/models/*.md`), the Hugging Face API (exact file names, sizes, gating, licence)
and published reviews and leaderboards. Target: the office laptop (Core Ultra 7 155U, Intel Arc integrated
graphics on Vulkan, about 36 GB of the 64 GB RAM usable by the GPU), so few sampling steps and downloads
under ~20 GB matter most.

Already in AlienLink: **Z-Image Turbo** (Apache-2.0, 9 steps, ~10.4 GB), **Z-Image Turbo small** (~6.2 GB) and
**Qwen-Image 2.1 Turbo** (non-commercial, 8 steps, ~12 GB, best text inside the scene).

## Recommended

| Model | Best at | Steps | Download | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| **ERNIE Image Turbo** (Baidu, 8B) | text, posters, layouts (English and Chinese) | 8 | 7.5–11.2 GB | Apache-2.0 | commercial use OK; the free alternative to Qwen-Image for text |
| **FLUX.2 Klein 4B** (Black Forest Labs, 3.9B) | speed: quick photos and drafts | 4 | 5.3–8.9 GB | Apache-2.0 | fastest good model; quality below Z-Image, weak hands and text |
| **Iris-3B Turbo** (speridlabs, 3B, pixel-space) | small and fast, good prompt following | 4 | 8.5–10.3 GB | Apache-2.0 | the engine's docs don't mention the Turbo file: load-test before shipping |

### Optional, with licence limits

| Model | Best at | Steps | Download | Licence |
| --- | --- | --- | --- | --- |
| **FLUX.3 Image Klein** (5.6B, Oct 2026) | best quality of the FLUX family; short text | 16 | 6.3–10.8 GB | FLUX Kommunity v1.0: commercial use only under US$5M yearly revenue, output filtering, no training competitors |
| **Chroma1-HD Flash** (8.9B) | art styles, anatomy; no safety tuning (Uncensored) | ~8–16 (community settings) | 8.8–15 GB | Apache-2.0 |
| **HiDream-O1 Image Dev** (8B, pixel-space) | top quality, excellent text | 28 (LCM) | 7.0 GB | MIT; very slow here, needs non-default sampler settings, one-off GGUF publisher |

### Not recommended for this laptop

- **FLUX.2 Klein 9B**: FLUX Non-Commercial licence; FLUX.3 Klein is better anyway.
- **Krea 2 Turbo** (12B, best photorealism): commercial use only under US$1M revenue, content-filter and
  redistribution duties, no GGUF from a well-known publisher, heaviest per step.
- **Ideogram 4.6 dev** (best typography): non-commercial / under US$1M, gated, slowest (12 steps × 9.3B).
- **MiniMax H3 Image / P-H3 Image** (top of the open-weights leaderboard): licence excludes the **EU, UK, US
  and South Korea**; 17–20 GB; very slow here.
- **SeFi Image 5B**: CC-BY-NC-4.0, gated, needs a manual conversion; only unofficial Turbo GGUFs.
- **LLaDA-Image Turbo** (Apache, 4 steps): good, but 17.6 GB, mostly a 16B text encoder from one community
  uploader.
- **Lens Turbo / Mage Flow Turbo** (MIT): Microsoft withdrew both from Hugging Face; Lens needs an 11.6 GB
  GPT-OSS-20B text encoder.
- **Ming Image 0.1**: the documented text encoder is 36.7 GB.
- **FLUX.1 schnell**: 2024 quality, 12–18 GB.
- **SDXL Turbo**: 512 px only, 2023 quality, registration with Stability for commercial use.
- **LongCat Image, Ovis Image** (Apache, strong text): 20–50 steps, slow here; ERNIE Turbo covers text faster.

## Files for the recommended and optional models

Sizes in bytes from the Hugging Face API. The recipes for FLUX.2/FLUX.3 Klein, ERNIE and Chroma need a VAE
(`required_any: [vae|tae]`); Iris and HiDream don't. Use the ungated Apache copies of the VAEs below, not the
gated FLUX.1-dev / FLUX.2-dev ones the docs link.

Shared VAEs:
- FLUX.2 VAE: `Comfy-Org/flux2-klein-4B` `split_files/vae/flux2-vae.safetensors` (336,211,292), or
  `Comfy-Org/ERNIE-Image` `vae/flux2-vae.safetensors` (336,213,556)
- FLUX.1 VAE: `ATH-MaaS/Ovis-Image-7B` `ae.safetensors` (335,304,388; Apache-2.0, ungated)

**ERNIE Image Turbo** (recipe `ernie-image-turbo`, 8 steps, cfg 1, size multiple 16)
- diffusion_model: `unsloth/ERNIE-Image-Turbo-GGUF` `ernie-image-turbo-Q8_0.gguf` (8,694,907,584) or `-Q4_K_M.gguf` (5,019,124,416)
- llm: `unsloth/Ministral-3-3B-Instruct-2512-GGUF` `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` (2,146,497,824) or `-Q8_0.gguf` (3,651,679,520)
- vae: FLUX.2 VAE (`Comfy-Org/ERNIE-Image` copy)

**FLUX.2 Klein 4B** (recipe `flux2-klein-4b`, 4 steps, cfg 1, size multiple 16)
- diffusion_model: `leejet/FLUX.2-klein-4B-GGUF` `flux-2-klein-4b-Q8_0.gguf` (4,300,629,440) or `-Q4_0.gguf` (2,460,378,560)
- llm: `unsloth/Qwen3-4B-GGUF` `Qwen3-4B-Q8_0.gguf` (4,280,405,792) or `Qwen3-4B-Q4_K_M.gguf` (2,497,281,312)
- vae: FLUX.2 VAE (`Comfy-Org/flux2-klein-4B` copy)

**Iris-3B Turbo** (recipe `iris-3b`; Turbo: 4 steps, cfg 1, no negative prompt; sides multiples of 16; prompts ≤ 300 tokens)
- diffusion_model: `speridlabs/iris-3b` `turbo/model.safetensors` (5,975,089,200, bf16)
- llm: `Qwen/Qwen3-VL-4B-Instruct-GGUF` `Qwen3VL-4B-Instruct-Q8_0.gguf` (4,280,406,144) or `-Q4_K_M.gguf` (2,497,281,664)
- no VAE (pixel-space). Untested in sd.cpp: the docs only cover the base model.

**FLUX.3 Image Klein** (recipe `flux3-klein`, 16 steps, cfg 1, flow-shift 6.93)
- diffusion_model: `leejet/flux-3-image-klein-GGUF` `flux3-image-klein-Q4_K.gguf` (3,514,023,104) or `-Q8_0.gguf` (6,151,716,032)
- llm: `Qwen/Qwen3-VL-4B-Instruct-GGUF` (same files as Iris)
- vae: FLUX.2 VAE
- Licence: FLUX Kommunity v1.0; redistributing requires "This FLUX Model is licensed by Black Forest Labs Inc."

**Chroma1-HD Flash** (recipe `chroma`, CFG 1, ~8–16 steps with heun; settings from the community; needs `--model-args chroma_use_dit_mask=false`)
- diffusion_model: `silveroxides/Chroma1-Flash-GGUF` `Chroma1-HD-Flash-Q4_K_M.gguf` (5,566,533,792) or `-Q8_0.gguf` (9,735,409,824)
- t5xxl: `city96/t5-v1_1-xxl-encoder-gguf` `t5-v1_1-xxl-encoder-Q4_K_M.gguf` (2,896,123,072) or `-Q8_0.gguf` (5,061,584,064)
- vae: FLUX.1 VAE (`ATH-MaaS/Ovis-Image-7B` copy)

**HiDream-O1 Image Dev** (recipe `hidream-o1-dev`; 28 steps, cfg 1, `lcm` sampler and
`noise_scale_start=7.5,noise_scale_end=7.5,noise_clip_std=2.5`; the recipe's euler default gives white speckles)
- model: `Solictous/HiDream-O1-Image-GGUF` `hidream_o1_image_dev_q5_0_akv.gguf` (6,980,825,216)

## Sources

stable-diffusion.cpp docs: https://github.com/leejet/stable-diffusion.cpp/tree/master/docs/models (flux2.md,
flux3.md, ernie_image.md, iris.md, chroma.md, hidream_o1_image.md, krea2.md, ideogram4.md, minimax_h3_image.md,
p_h3_image.md, llada_image.md, ming_image.md, mage_flow.md, lens.md, sefi_image.md, longcat_image.md,
ovis_image.md, sd.md) and docs/guides/int8_convrot.md. Hugging Face API trees and model metadata for every repo
named above. Licences: FLUX Kommunity v1.0 (unsloth/flux-3-image-klein-GGUF LICENSE.md), FLUX Non-Commercial
(bfl.ai/legal/non-commercial-license-terms), Krea 2 Community (krea.ai/krea-2-licensing), MiniMax H3 Community
(MiniMaxAI/MiniMax-H3-Image LICENSE), Stability Community (stabilityai/sdxl-turbo LICENSE.md). Quality:
artificialanalysis.ai open-weights leaderboard, arena.ai image boards, makers' model cards and blogs.
