"""Thin adapter around verbatim notebook model and preprocessing definitions."""
import json
import os
import threading
from pathlib import Path
import numpy as np
import torch
from .model.uagf import UAGF
from .preprocessing.le2i import (choose_array, canonical_pose, select_primary_track,
                                  pad_or_reduce_300, streams_and_masks)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / 'configs/runtime.json'
_RUNTIME_LOCK = threading.Lock()
_RUNTIME = None
_SELECTED_CHECKPOINT_ID = None


def _load_config():
    return json.loads(CONFIG_PATH.read_text(encoding='utf-8'))


def _find_entry(config, checkpoint_id=None, seed=None, fold=None):
    checkpoints = config['checkpoints']
    if checkpoint_id is not None:
        key = str(checkpoint_id).strip().lower()
        for e in checkpoints:
            if str(e.get('id', '')).lower() == key or str(e.get('dataset', '')).lower() == key:
                return e
        raise ValueError(f"Unknown UAGF checkpoint id: {checkpoint_id!r}")
    if seed is not None and fold is not None:
        s, f = int(seed), int(fold)
        for e in checkpoints:
            if int(e['seed']) == s and int(e['fold']) == f:
                return e
        raise ValueError(f"Unknown UAGF seed/fold checkpoint: seed={s}, fold={f}")
    default_id = config.get('default_checkpoint')
    if default_id:
        return _find_entry(config, checkpoint_id=default_id)
    return checkpoints[0]


def list_checkpoints():
    config = _load_config()
    return [dict(e) for e in config['checkpoints']]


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
    def __init__(self, seed=None, fold=None, device='cpu', checkpoint_id=None):
        config = _load_config()
        self.entry = _find_entry(config, checkpoint_id=checkpoint_id, seed=seed, fold=fold)
        self.checkpoint_id = str(self.entry.get('id', self.entry.get('dataset', 'le2i')))
        self.label = str(self.entry.get('label', self.checkpoint_id))
        self.dataset = str(self.entry.get('dataset', self.checkpoint_id))
        self.seed = int(self.entry['seed'])
        self.fold = int(self.entry['fold'])
        self.device = torch.device(device)
        state = torch.load(ROOT / self.entry['checkpoint'], map_location='cpu', weights_only=False)
        if not np.isclose(float(state['threshold']), self.entry['threshold'], atol=1e-7):
            raise ValueError('Checkpoint and recorded validation threshold disagree')
        self.model = UAGF(use_motion_se=True)
        self.model.load_state_dict(state['model'], strict=True)
        self.model.to(self.device).eval()
        self.threshold = float(self.entry['threshold'])

    def predict(self, raw_window):
        streams, mask = original_le2i_preprocess(raw_window)
        with torch.inference_mode():
            out = self.model(
                tuple(s.unsqueeze(0).to(self.device) for s in streams),
                mask.unsqueeze(0).to(self.device),
            )
        probs = out['logits'].softmax(-1)[0].cpu().numpy()
        label = 'FALL' if float(probs[1]) >= self.threshold else 'ADL'
        return dict(
            adl_probability=float(probs[0]),
            fall_probability=float(probs[1]),
            label=label,
            raw_label=label,
            decision_threshold=self.threshold,
            source=f"{self.dataset.upper()}_UAGF_OPTUNA_AUG",
            dataset=self.dataset,
            checkpoint_id=self.checkpoint_id,
            checkpoint_label=self.label,
            seed=self.seed,
            fold=self.fold,
            gate_weights=out['alpha'][0].cpu().tolist(),
        )


def _format_entry(entry, device_str, loaded=False):
    return {
        'id': str(entry.get('id', entry.get('dataset', 'le2i'))),
        'label': str(entry.get('label', entry.get('id', 'le2i'))),
        'dataset': str(entry.get('dataset', 'le2i')),
        'seed': int(entry['seed']),
        'fold': int(entry['fold']),
        'method': str(entry.get('method', 'uagf_optuna_aug')),
        'epoch': entry.get('epoch'),
        'checkpoint': str(entry['checkpoint']),
        'threshold': float(entry['threshold']),
        'validation_metrics': dict(entry.get('validation_metrics', {})),
        'device': device_str,
        'loaded': bool(loaded),
    }


def get_active_checkpoint():
    with _RUNTIME_LOCK:
        target_device = os.environ.get('UAGF_DEVICE', 'cpu')
        if _RUNTIME is not None:
            return _format_entry(_RUNTIME.entry, str(_RUNTIME.device), loaded=True)
        config = _load_config()
        target_id = _SELECTED_CHECKPOINT_ID or os.environ.get('UAGF_MODEL_ID') or config.get('default_checkpoint')
        entry = _find_entry(config, checkpoint_id=target_id)
        return _format_entry(entry, target_device, loaded=False)


def set_active_checkpoint(checkpoint_id, device=None):
    global _RUNTIME, _SELECTED_CHECKPOINT_ID
    target_device = device or os.environ.get('UAGF_DEVICE', 'cpu')
    with _RUNTIME_LOCK:
        runtime = Runtime(checkpoint_id=checkpoint_id, device=target_device)
        _RUNTIME = runtime
        _SELECTED_CHECKPOINT_ID = runtime.checkpoint_id
        return _format_entry(runtime.entry, str(runtime.device), loaded=True)


def predict_window(raw_window):
    global _RUNTIME, _SELECTED_CHECKPOINT_ID
    target_device = os.environ.get('UAGF_DEVICE', 'cpu')
    env_model_id = os.environ.get('UAGF_MODEL_ID')
    env_seed = os.environ.get('UAGF_SEED')
    env_fold = os.environ.get('UAGF_FOLD')

    with _RUNTIME_LOCK:
        if env_seed is not None and env_fold is not None:
            s, f = int(env_seed), int(env_fold)
            if (_RUNTIME is None or
                    _RUNTIME.seed != s or
                    _RUNTIME.fold != f or
                    str(_RUNTIME.device) != target_device):
                _RUNTIME = Runtime(seed=s, fold=f, device=target_device)
                _SELECTED_CHECKPOINT_ID = _RUNTIME.checkpoint_id
        else:
            config = _load_config()
            target_id = _SELECTED_CHECKPOINT_ID or env_model_id or config.get('default_checkpoint')
            if (_RUNTIME is None or
                    _RUNTIME.checkpoint_id != str(target_id).lower() or
                    str(_RUNTIME.device) != target_device):
                _RUNTIME = Runtime(checkpoint_id=target_id, device=target_device)
                _SELECTED_CHECKPOINT_ID = _RUNTIME.checkpoint_id

        return _RUNTIME.predict(raw_window)
