"""Thin adapter around verbatim notebook model and preprocessing definitions."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from .model.uagf import UAGF
from .preprocessing.le2i import (choose_array, canonical_pose, select_primary_track,
                                  pad_or_reduce_300, streams_and_masks)

ROOT = Path(__file__).resolve().parent


def original_le2i_preprocess(raw_window):
    if isinstance(raw_window, torch.Tensor):
        raw = raw_window.detach().cpu().numpy().astype(np.float32)
    else:
        raw = np.asarray(raw_window, dtype=np.float32)
    if raw.ndim not in (3, 4) or not np.isfinite(raw).all():
        raise ValueError('Expected a finite COCO-17 pose array (T,17,3) or original canonical array')
    x = canonical_pose(raw.copy())
    if x.shape[1] == 0:
        raise ValueError('Empty pose sequence')
    x = select_primary_track(x)
    x, _ = pad_or_reduce_300(x)
    return streams_and_masks(x)


class Runtime:
    def __init__(self, seed=42, fold=1, device='cpu'):
        self.seed = int(seed)
        self.fold = int(fold)
        self.device = torch.device(device)
        config = json.loads((ROOT / 'configs/runtime.json').read_text(encoding='utf-8'))
        self.entry = next(e for e in config['checkpoints'] if e['seed'] == self.seed and e['fold'] == self.fold)
        state = torch.load(ROOT / self.entry['checkpoint'], map_location='cpu', weights_only=False)
        if not np.isclose(float(state['threshold']), self.entry['threshold'], atol=1e-7):
            raise ValueError('Checkpoint and recorded validation threshold disagree')
        self.model = UAGF(use_motion_se=True)
        self.model.load_state_dict(state['model'], strict=True)
        self.model.to(self.device).eval()
        self.threshold = float(self.entry['threshold'])

    @torch.inference_mode()
    def predict(self, raw_window):
        streams, mask = original_le2i_preprocess(raw_window)
        streams = tuple(x.unsqueeze(0).to(self.device) for x in streams)
        mask = mask.unsqueeze(0).to(self.device)
        out = self.model(streams, mask)
        probs = out['logits'].softmax(-1)[0].cpu().numpy()
        label = 'FALL' if float(probs[1]) >= self.threshold else 'ADL'
        return dict(adl_probability=float(probs[0]), fall_probability=float(probs[1]),
                    label=label, raw_label=label, decision_threshold=self.threshold,
                    source='LE2I_UAGF_MOTION_SE', seed=self.entry['seed'], fold=self.entry['fold'],
                    gate_weights=out['alpha'][0].cpu().tolist())

    def predict_npz(self, path):
        with np.load(path, allow_pickle=False) as z:
            raw, _ = choose_array(z)
        return self.predict(raw)


_RUNTIME = None


def predict_window(raw_window):
    global _RUNTIME
    target_seed = int(os.environ.get('UAGF_SEED', '42'))
    target_fold = int(os.environ.get('UAGF_FOLD', '1'))
    target_device = os.environ.get('UAGF_DEVICE', 'cpu')
    if (_RUNTIME is None or
            getattr(_RUNTIME, 'seed', None) != target_seed or
            getattr(_RUNTIME, 'fold', None) != target_fold or
            str(getattr(_RUNTIME, 'device', '')) != target_device):
        _RUNTIME = Runtime(seed=target_seed, fold=target_fold, device=target_device)
    return _RUNTIME.predict(raw_window)
