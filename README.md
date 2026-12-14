# H3 LiteCa Preview · 0.1.0

An experimental ComfyUI node for faster **MiniMax H3 Ref2VA** previews. Keep your existing 20-step workflow. The standard preset runs 15 full transformer passes and predicts the other five from cached features.

This independent adapter uses [LiteCa by Mian-Heng Shan and collaborators](https://github.com/samynhn/LiteCa). The upstream project provides the caching method. This repository adds a native ComfyUI H3 sampler wrapper, audio and video handling, and preview presets.

![Connect H3 LiteCa Preview to both the guider and scheduler](examples/wiring.png)

## Install

1. Start with a working native H3 Ref2VA workflow. Check it runs before adding this node. The integration was developed against ComfyUI 0.45.3 and the W4A8 mixed single-head Ref2VA model. Other builds and checkpoints are unverified.
2. If **H3 LiteCa Preview** is listed in ComfyUI Manager, install it there. For a manual installation, close ComfyUI and run the following command from its `custom_nodes` folder. Choose just one installation method.

   ```sh
   git clone https://github.com/JonnyBeerain/ComfyUI-H3-LiteCa.git h3_liteca_preview
   ```

3. Restart ComfyUI, refresh the browser and search for **H3 LiteCa Preview (Ref2VA)**. If your launcher restricts custom nodes, allow the actual folder name created by your installer. The required LiteCa code is bundled and uses ComfyUI's existing PyTorch installation. Supply your own H3 model and inputs.

## Connect it

[View the wiring screenshot](examples/wiring.png) or open [the six-node example](examples/wiring.json) in a separate ComfyUI tab. This example shows just the model and sampler connections. It needs your existing conditioning, noise, latent, decoding and output branches to render. Select your local checkpoint if the name differs.

Save a copy of your existing workflow. Insert the node immediately after the diffusion model loader. Connect its MODEL output to **both** BasicGuider and BasicScheduler. Leave the reference pictures, motion guide, text and audio nodes, VAE and seed unchanged.

```text
Load Diffusion Model → H3 LiteCa Preview ┬→ BasicGuider.model
                                        └→ BasicScheduler.model
```

Use **20 steps**, **simple**, **denoise 1.0**, **res_multistep**, **BasicGuider** and **SamplerCustomAdvanced**. The node only changes transformer evaluation. Keep the sampler at 20 even when using fast. No Turbo LoRA is needed.

| Preset | Full passes | Initial / interval / final | Suggested use |
|---|---:|---|---|
| standard | 15 | 8 / 2 / 2 | Start here for most previews |
| fast | 12 | 6 / 3 / 2 | Simple inserts or blocking |
| careful | 17 | 10 / 2 / 4 | Check complex motion |
| off | 20 | Bypass | Original output and finals |

For an A/B test use a short shot, fixed seed and identical inputs. Run off, then standard with a new output name. Watch both clips with sound. The server log should show **H3 LiteCa standard** and **15/20 full passes** after sampling. Check the face, hands, background details, action timing and sound. Outputs can change even with the same seed. Results and speed depend on the shot, hardware and memory pressure.

## What we tested

The experimental lab wrapper used the same cache calculations on one RTX 4070 Ti SUPER with 16 GB of VRAM. The figures below compare whole-job time with the standard preset against uncached 20-pass renders.

| Test | Original | Standard | Time saved |
|---|---:|---:|---:|
| Three 416p previews, previously encoded references | 12m 59s | 9m 57s | 23.3% |
| One 10-second 720p delivery, archived control | 5h 42m 06s | 3h 39m 51s | 35.7% |

The longer job used a 1280 × 736 generation trimmed and scaled to 720p. Full-pass times also varied between runs. Treat these numbers as observations on this hardware. Background details and audio can change.

**Packaged build check** · On the same GPU, the 0.1.0 node completed a short Ref2VA render with three reference images and a Blender motion guide. ComfyUI logged 15 full passes across 20 steps in standard mode. The 448 × 256 generation exported to 426 × 240 with 39 video frames and stereo audio. This single run checked functionality. The timing comparisons above come from the lab wrapper.

## Limits and removal

Use one sampler at a time. Use native Ref2VA with image or motion references. Other samplers, PDD, image-only models, CFG workflows, masks, block replacements and stacking cache nodes are unsupported. Large histories use system RAM. This is a speed experiment and may increase memory usage. If a run fails, set the preset to off or reconnect the loader directly to both consumers. To uninstall, close ComfyUI and remove only this folder. Workflows containing the removed node will need rewiring.

This version uses the rank-1 forecast with separate corrections for picture and sound. It keeps no persistent cache or logs of prompts. See the [upstream notices](NOTICE), [Apache 2.0 license](LICENSE) and [changes](CHANGES.md) for provenance. Model weights, ComfyUI and their licenses are separate.

## Developer check

From this repository, use ComfyUI's Python interpreter to run `python tests/smoke_cpu.py PATH_TO_COMFYUI`. This checks the presets, repeated calls and cleanup after a simulated interruption on a small CPU H3 model. It requires no model downloads.
