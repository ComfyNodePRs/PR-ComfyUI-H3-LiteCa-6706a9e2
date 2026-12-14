"""LiteCa on native ComfyUI Ref2VA. All state lives for one sampler call."""
from contextlib import ExitStack
import torch
from .vendor.core.basis import build_basis
from .vendor.core.calibration import TTCCalibrator
from .vendor.core.forecast import forecast_weights
from .vendor.core.types import AnchorObservation, CacheNode, Prediction


class NativeReadout:
    """Directional derivative at sampled rows of the native output head."""
    def __init__(self, layer, scale, head):
        self.norm = layer.norm
        self.gain = 1 + scale.float()
        self.head = head

    def jvp_at(self, hidden, direction):
        x = hidden.float()
        rms = (x.square().mean(-1, keepdim=True) + self.norm.eps).sqrt()
        unit = x / rms
        tangent = (direction - unit * (direction * unit).mean(-1, keepdim=True)) / rms
        # Use the module forward so Comfy handles weight casting and offloading.
        # norm(tangent) would renormalize. Recover the affine gain from norm(ones).
        gain = self.norm(torch.ones_like(x[:1])) * (1 + self.norm.eps)**0.5
        delta = tangent * gain * self.gain
        return (self.head(delta) - self.head(torch.zeros_like(delta[:1]))).flatten()


def gate_basis(model, sigmas, h, options):
    """Project each target's actual time curve onto a shared temporal axis."""
    from comfy.ldm.minimax.model import time_shift_sigma
    v = sigmas[:-1].float().clamp(min=1e-6)
    a = time_shift_sigma(v, options.get('minimax_h3_sigma_shift_video',model.sigma_shift_video),
                         options.get('minimax_h3_sigma_shift_audio',model.sigma_shift_audio))
    # Packed target order is audio, video. Distinct tags in each timestep.
    times = (1 - torch.stack((a,v),dim=1)).flatten().tolist()
    table = model._time_embedding(times,h.device,h.dtype)
    curves = []
    for block in model.blocks:
        gates = block.adaln_proj(table)
        for k in (2,5):
            curves.append(torch.stack((gates[k][2::6],gates[k][3::6]),dim=1).float())
    return build_basis(curves,gate_rank=1,rank_scope='global',compute_dtype=torch.float32)


class StreamCache:
    # Long 720p shots can require several GiB just for two past anchors.
    # Keep their original dtype on the host and fetch only the rows in use.
    host_threshold = 256 * 1024**2

    def __init__(self, model, sigmas, mode, warmup):
        self.model, self.sigmas = model, sigmas
        self.mode, self.warmup = mode, warmup
        self.history = []
        self.basis = None
        self.coeff = [1.,1.]
        self.calibrator = TTCCalibrator(gram_dtype=torch.float32)

    def predict(self, step, current, start, split, indices=None):
        # LiteCa-TS order 1. Combine anchor weights in FP32 a chunk at a time.
        steps = [node.step for node in self.history]
        weights = forecast_weights(steps,step,max_order=1,warmup_steps=self.warmup)
        local_indices = indices
        if indices is not None and self.history:
            local_indices = indices.to(self.history[0].residual.device)
        def pick(x):
            selected = x.index_select(0,local_indices) if local_indices is not None else x[start:split]
            return selected.to(current.device)
        base = current.float().clone()
        direction = torch.zeros_like(base) if self.basis is not None else None
        for weight,node in zip(weights,self.history):
            base.add_(pick(node.residual).float(),alpha=weight)
            if direction is not None:
                delta = self.basis.coordinates[step,0] - node.alpha[0]
                direction.add_(pick(node.banks[0]).float() * (delta * weight))
        return Prediction(base,() if direction is None else (direction,))

    def forward(self, i, full, original, h, emb, mods, layout, options, row):
        (a,b,kind_a),(c,d,kind_v) = layout.segments[-2:]
        if (kind_a,kind_v)!=('audio','video') or b!=c or d!=len(h) or a>=b or c>=d:
            raise ValueError('Expected contiguous H3 target streams')
        if not any(t=='ref_img' for _,_,t in layout.segments):
            raise ValueError('Expected Ref2VA references')
        if any(not isinstance(idx,int) for _,_,idx in mods[-2:]):
            raise ValueError('Masked rows are unsupported')
        if options.get('patches_replace',{}).get('dit'):
            raise ValueError('Block replacements are unsupported')
        if self.mode!='residual' and self.basis is None:
            self.basis = gate_basis(self.model,self.sigmas,h,options)
        target = h[a:d]
        spans = [(0,b-a),(b-a,d-a)]
        if not full:
            for stream,(lo,hi) in enumerate(spans):
                for start in range(lo,hi,1024):
                    end = min(start+1024,hi)
                    pred = self.predict(i,target[start:end],start,end)
                    coefs = (self.coeff[stream],) if pred.directions else ()
                    target[start:end].copy_(pred.reconstruct(coefs))
            row['coefficients'] = self.coeff.copy() if self.basis else []
            return h

        # Native H3 updates the input tensor in place. Save just target rows
        # before the block loop. Never replace or discard reference inputs.
        before = target.clone()
        bank = torch.zeros_like(before) if self.basis else None
        with ExitStack() as hooks:
            if self.basis:
                count = 0
                def collect(module, args, output):
                    nonlocal count
                    w = self.basis.module_weights[count][0]
                    for stream,(lo,hi) in enumerate(spans):
                        bank[lo:hi].addcmul_(output[a+lo:a+hi],w[stream].to(output.dtype))
                    count += 1
                for block in self.model.blocks:
                    for module in (block.attn,block.mlp):
                        hooks.callback(module.register_forward_hook(collect).remove)
            result = original(h,emb,mods,layout,options)
            if self.basis and count!=len(self.basis.module_weights):
                raise RuntimeError('Missing native H3 feature taps')
        full_target = result[a:d]
        coords = self.basis.coordinates[i] if self.basis else h.new_empty(0)
        node = CacheNode(i,coords,full_target-before,() if bank is None else (bank,))
        if self.mode=='rank1_ttc' and len(self.history)==2:
            layer = self.model.final_layer
            scale = layer.adaln_proj(emb)[1]
            for stream,(lo,hi) in enumerate(spans):
                idx = torch.linspace(lo,hi-1,min(256,hi-lo),device=h.device).long()
                pred = self.predict(i,before.index_select(0,idx),lo,hi,idx)
                obs = AnchorObservation(full_target.index_select(0,idx),node)
                head = layer.audio_out if stream==0 else layer.video_out
                readout = NativeReadout(layer,scale[mods[stream-2][2]//3],head)
                system = self.calibrator.build_system(pred,obs,readout)
                self.coeff[stream] = self.calibrator.solve_prefixes(system).values[1][0]
            row['fit_audio_video'] = self.coeff.copy()
        if before.numel()*before.element_size() >= self.host_threshold:
            # Drop the oldest node before allocating another pair of CPU buffers.
            self.history = self.history[-1:]
            node = CacheNode(node.step, node.alpha, node.residual.cpu(),
                             tuple(t.cpu() for t in node.banks))
            row['cache_device'] = str(node.residual.device)
        self.history = [*self.history[-1:],node]
        row['cache_mib'] = round(sum(t.numel()*t.element_size() for item in self.history
                                      for t in (item.residual,*item.banks))/2**20,2)
        return result
