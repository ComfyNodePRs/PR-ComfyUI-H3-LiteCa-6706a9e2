"""H3 LiteCa Preview, experimental native ComfyUI Ref2VA adapter."""
import logging
import threading
import time
from .vendor.schedules.fixed import AnchorSchedule

PRESETS = {"standard": (8, 2, 2), "fast": (6, 3, 2), "careful": (10, 2, 4), "off": None}
KEY = "h3_liteca_preview"
_LOCK = threading.Lock()
LOG = logging.getLogger(__name__)


class H3LiteCaPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "preset": (list(PRESETS), {
            "default": "standard",
            "tooltip": "Keep 20 steps. Standard runs 15 full passes, fast 12, careful 17. Off passes the original model through."
        })}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/MiniMax H3"
    DESCRIPTION = "Experimental Ref2VA preview caching. Use BasicGuider, simple scheduler, res_multistep and 20 steps."

    def patch(self, model, preset):
        if preset not in PRESETS:
            raise ValueError("Unknown H3 LiteCa preset")
        if preset == "off":
            return (model,)
        try:
            from comfy.patcher_extension import WrappersMP
            from comfy.k_diffusion.sampling import sample_res_multistep
            from comfy.ldm.minimax.model import MiniMaxH3Model
            from .engine import StreamCache
            import torch
        except ImportError as err:
            raise RuntimeError("H3 LiteCa requires native ComfyUI MiniMax H3 and the bundled vendor folder.") from err
        m = model.get_model_object("diffusion_model")
        if (type(m) is not MiniMaxH3Model or getattr(m.final_layer, "pdd_steps", None) != 1
                or not callable(getattr(m, "_run_blocks", None))):
            raise ValueError("H3 LiteCa needs the native single-head Ref2VA model.")
        kind = WrappersMP.SAMPLER_SAMPLE
        if any(model.get_wrappers(kind, k) for k in (KEY, "h3_liteca_lab")):
            raise ValueError("Connect only one H3 LiteCa node per model.")
        wrapped = model.clone()
        warmup, interval, tail = PRESETS[preset]
        schedule = AnchorSchedule(warmup, interval)

        def sample(executor, guider, sigmas, extra_args, callback, noise, latent_image=None,
                   denoise_mask=None, disable_pbar=False):
            if (executor.class_obj.sampler_function is not sample_res_multistep
                    or guider.inner_model.diffusion_model is not m or getattr(guider, "cfg", 1) != 1
                    or denoise_mask is not None or len(sigmas) != 21):
                raise ValueError("Use 20 steps, BasicGuider, res_multistep and no denoise mask, or set H3 LiteCa to off.")
            if not _LOCK.acquire(blocking=False):
                raise RuntimeError("Only one H3 LiteCa sampler may run at a time in this process.")
            try:
                if "_run_blocks" in vars(m):
                    raise RuntimeError("Another patch is active on the H3 transformer. Remove other caches.")
                original = m._run_blocks
                state = None
                signature = None
                calls = 0
                count = 0
                start = time.perf_counter()

                def blocks(h, t_emb, mod_segments, layout, transformer_options):
                    nonlocal calls, count, state, signature
                    i = calls
                    shape = (tuple(h.shape), h.dtype, h.device, tuple(layout.segments))
                    if i >= 20 or (signature is not None and signature != shape):
                        raise RuntimeError("Unexpected H3 steps or conditioning changes.")
                    if i == 0:
                        if not any(k == "ref_img" for _, _, k in layout.segments):
                            raise ValueError("H3 LiteCa requires reference conditioning.")
                        if transformer_options.get("patches_replace", {}).get("dit"):
                            raise ValueError("Remove other transformer block replacements before caching.")
                        signature = shape
                    full = i >= 20-tail or schedule.is_anchor(i)
                    calls += 1
                    count += int(full)
                    if i < warmup-2 or i >= 20-tail:
                        state = None
                        return original(h, t_emb, mod_segments, layout, transformer_options)
                    if state is None:
                        state = StreamCache(m, sigmas, "rank1_ttc", warmup)
                    return state.forward(i, full, original, h, t_emb, mod_segments, layout, transformer_options, {})

                try:
                    m._run_blocks = blocks
                    result = executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
                    if calls != 20 or count != {"standard": 15, "fast": 12, "careful": 17}[preset]:
                        raise RuntimeError("Unexpected H3 model evaluation count.")
                    if not torch.isfinite(result).all().item():
                        raise RuntimeError("H3 LiteCa produced nonfinite latents. Try off.")
                    LOG.info("H3 LiteCa %s | %d/20 full passes | %.1f s sampling", preset, count, time.perf_counter()-start)
                    return result
                finally:
                    state = None
                    if vars(m).get("_run_blocks") is blocks:
                        del m._run_blocks
            finally:
                _LOCK.release()

        wrapped.add_wrapper_with_key(kind, KEY, sample)
        return (wrapped,)


NODE_CLASS_MAPPINGS = {"H3LiteCaPreview": H3LiteCaPreview}
NODE_DISPLAY_NAME_MAPPINGS = {"H3LiteCaPreview": "H3 LiteCa Preview (Ref2VA)"}
