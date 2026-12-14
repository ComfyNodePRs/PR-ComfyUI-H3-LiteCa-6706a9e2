# H3 LiteCa Preview 0.1.0

Independent ComfyUI integration. The bundled LiteCa subset is from Mian-Heng Shan's [LiteCa commit 1dc8211c685fe6e179313e502573eb12b397dfa5](https://github.com/samynhn/LiteCa/tree/1dc8211c685fe6e179313e502573eb12b397dfa5). Its Apache 2.0 license and NOTICE are included. No Diffusers patch is bundled.

The vendor folder contains the selected core, forecaster, schedule and error modules. Package initializers are local and empty. Files with adapted imports have a change header. The adapter adds native H3 model wrapping, target-stream caching, separate readout corrections, large tensor transfers to host memory and named presets. It does not bundle ComfyUI or model weights.
