"""Run with the ComfyUI Python environment and pass the path to its source root."""
import os,sys
from pathlib import Path
from types import SimpleNamespace
if len(sys.argv)!=2:
    raise SystemExit('Usage: python tests/smoke_cpu.py PATH_TO_COMFYUI')
root=Path(sys.argv[1]).resolve()
package=Path(__file__).resolve().parents[1]
if not (root/'comfy/ldm/minimax/model.py').is_file():
    raise SystemExit('Expected a native ComfyUI installation with MiniMax H3')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(root),str(root/'isolated_packages'),str(package.parent)]
sys.argv=[sys.argv[0],'--cpu']
import comfy.options
comfy.options.enable_args_parsing()
import torch, torch.nn as nn
import comfy.model_management
from comfy.ldm.minimax.model import MiniMaxH3Model, time_shift_sigma
from comfy.k_diffusion.sampling import sample_res_multistep
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
import importlib
preview=importlib.import_module(package.name)
assert Path(preview.__file__).resolve()==package/'__init__.py'
H3LiteCaPreview=preview.NODE_CLASS_MAPPINGS['H3LiteCaPreview']
torch.manual_seed(42)
torch.set_num_threads(1)
m=MiniMaxH3Model(hidden_size=16,num_layers=2,token_refiner_num_layers=0,
  num_attention_heads=1,attention_head_dim=16,ffn_hidden_size=24,latents_dim=2,audio_latents_dim=3,
  text_dim=8,timestep_input_dim=8,time_embed_hidden_size=16,time_embed_dim=16,rope_inv_freq_len=2,
  dtype=torch.float32,device='cpu',operations=nn)
m.rope.inv_freq.zero_()
m.requires_grad_(False)
base=nn.Module()
base.diffusion_model=m
model=ModelPatcher(base,torch.device('cpu'),torch.device('cpu'))
node=H3LiteCaPreview()
layout=SimpleNamespace(segments=[(0,2,'text'),(2,5,'ref_img'),(5,6,'ref_audio'),(6,9,'ref_img'),(9,12,'audio'),(12,23,'video')],position_ids=torch.zeros(23,3))
mods=[(0,2,1),(2,5,6),(5,6,11),(6,9,6),(9,12,5),(12,23,0)]
class Execute:
    class_obj=SimpleNamespace(sampler_function=sample_res_multistep)
    def __call__(self,guider,sigmas,*args):
        for i in range(20):
            if i==10 and self.cancel:raise InterruptedError
            times=[1-float(sigmas[i]),1-float(time_shift_sigma(sigmas[i],12,3)),.999,1.]
            emb=m._time_embedding(times,'cpu',torch.float32)
            x=m._run_blocks(torch.randn(23,16),emb,mods,layout,{})
            assert torch.isfinite(x).all()
        return x
@torch.inference_mode()
def test():
    assert node.patch(model,'off')[0] is model
    for key,total in [('standard',15),('careful',17),('fast',12)]:
        patched,=node.patch(model,key)
        wrap,=patched.get_wrappers(WrappersMP.SAMPLER_SAMPLE,'h3_liteca_preview')
        calls=[]
        hook=m.blocks[0].register_forward_hook(lambda *a:calls.append(1))
        e=Execute()
        def go(n):
            return wrap(e,SimpleNamespace(inner_model=base),torch.linspace(1,0,n+1),{},None,torch.zeros(1))
        e.cancel=False
        try:go(12)
        except ValueError:pass
        else:raise AssertionError('steps not guarded')
        e.cancel=True
        try:go(20)
        except InterruptedError:pass
        else:raise AssertionError('cancel')
        assert '_run_blocks' not in vars(m)
        e.cancel=False
        for i in range(2):
            calls.clear()
            go(20)
            assert len(calls)==total and '_run_blocks' not in vars(m)
        hook.remove()
        assert not any(x._forward_hooks for x in m.modules())
        print(key,total,'ok')
    assert 'liteca' not in sys.modules
test()
del model
