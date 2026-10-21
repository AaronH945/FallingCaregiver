import argparse
import json
from external_uagf.my_uagf_adapter import Runtime

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('npz')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fold', type=int, default=1)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    print(json.dumps(Runtime(a.seed, a.fold, a.device).predict_npz(a.npz), indent=2))
