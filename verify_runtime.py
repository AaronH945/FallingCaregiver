"""Compare copied runtime with independently executed original notebook definitions."""
import ast
import json
from pathlib import Path
import numpy as np
import torch
from external_uagf.my_uagf_adapter import ROOT, Runtime, original_le2i_preprocess
from external_uagf.configs.constants import *

torch.set_num_threads(2)
nb = json.loads((ROOT / 'reference/uagf_motion_se_scratch_le2i_ur_up.ipynb').read_text())
source = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
tree = ast.parse(source)
names = {'normalize_digraph','coco17_adjacency_subsets','person_average','UnitTCN',
         'UnitAdaptiveGCN','TCN_GCN_Unit','AGCNStreamEncoder','TwoStreamAGCNBackbone',
         'BoneTransformer','SEBlock1D','MotionGraphTCN','Adapter','uncertainty','UAGF',
         'choose_array','canonical_pose','select_primary_track','pad_or_reduce_300',
         'normalize_joint','streams_and_masks'}
ns = globals().copy()
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                             and n.name in names], type_ignores=[]), '<original notebook>', 'exec'), ns)
with np.load(ROOT / 'verification/sample.npz', allow_pickle=False) as z:
    raw, _ = ns['choose_array'](z)
x = ns['canonical_pose'](raw.copy())
x = ns['select_primary_track'](x)
x, _ = ns['pad_or_reduce_300'](x)
streams, mask = ns['streams_and_masks'](x)
new_streams, new_mask = original_le2i_preprocess(raw)
assert all(torch.equal(a,b) for a,b in zip(streams,new_streams))
assert torch.equal(mask,new_mask)
config = json.loads((ROOT / 'configs/runtime.json').read_text())
# Strictly load every retained fold and validate its threshold.
for e in config['checkpoints']:
    r = Runtime(e['seed'], e['fold'])
    del r
r = Runtime()
state = torch.load(ROOT / r.entry['checkpoint'], map_location='cpu', weights_only=False)
original = ns['UAGF']()
original.load_state_dict(state['model'], strict=True)
original.eval()
with torch.inference_mode():
    p = original(tuple(s.unsqueeze(0) for s in streams), mask.unsqueeze(0))['logits'].softmax(-1)[0].numpy()
actual = r.predict(raw)
np.testing.assert_allclose([actual['adl_probability'],actual['fall_probability']],p,rtol=1e-6,atol=1e-7)
# Explicitly check the Web (T,17,3) interface against canonical input.
canonical = ns['canonical_pose'](raw.copy())
assert canonical.shape[3] == 1
web = canonical[:,:,:,0].transpose(1,2,0)
web_result = r.predict(web)
np.testing.assert_allclose(web_result['fall_probability'],actual['fall_probability'],atol=1e-7)
result = {'passed':True,'strict_checkpoints_loaded':len(config['checkpoints']),
          'preprocessing_exact_match':True,'original_probabilities':p.tolist(),
          'runtime_result':actual,'tolerance':{'rtol':1e-6,'atol':1e-7},'device':'cpu'}
(ROOT / 'verification/expected_output.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
