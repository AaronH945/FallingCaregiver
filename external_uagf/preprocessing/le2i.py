# Extracted verbatim from uagf_motion_se_vs_no_se_3seed_paired.ipynb; no training code executes on import.
from ..configs.constants import *

def choose_array(z):
    for key in ('pose17','pose','keypoints','data','skeleton'):
        if key in z and np.asarray(z[key]).ndim in (3,4): return np.asarray(z[key]),key
    candidates=[(k,np.asarray(z[k])) for k in z.files if np.asarray(z[k]).ndim in (3,4)]
    if not candidates: raise KeyError(f'No pose-like array; keys={z.files}')
    key,arr=max(candidates,key=lambda q:q[1].size)
    return arr,key

def canonical_pose(arr):
    x=np.asarray(arr,np.float32)
    if x.ndim==3:
        if x.shape[1] in SUPPORTED_INPUT_JOINTS and x.shape[2] in (2,3): x=x.transpose(2,0,1)[...,None]
        elif x.shape[0] in (2,3) and x.shape[2] in SUPPORTED_INPUT_JOINTS: x=x[...,None]
        else: raise ValueError(f'Unsupported 3-D pose shape {x.shape}')
    elif x.ndim==4:
        if x.shape[0] in (2,3) and x.shape[2] in SUPPORTED_INPUT_JOINTS: pass
        elif x.shape[2] in (2,3) and x.shape[1] in SUPPORTED_INPUT_JOINTS: x=x.transpose(2,0,1,3)
        elif x.shape[3] in (2,3) and x.shape[2] in SUPPORTED_INPUT_JOINTS and x.shape[1]<=8: x=x.transpose(3,0,2,1)
        elif x.shape[3] in (2,3) and x.shape[2] in SUPPORTED_INPUT_JOINTS and x.shape[0]<=8: x=x.transpose(3,1,2,0)
        elif x.shape[3] in (2,3) and x.shape[1] in SUPPORTED_INPUT_JOINTS: x=x.transpose(3,0,1,2)
        else: raise ValueError(f'Unsupported 4-D pose shape {x.shape}')
    else: raise ValueError(f'Unsupported pose ndim {x.ndim}')
    if x.shape[0]==2:
        conf=np.any(np.abs(x)>1e-7,axis=0,keepdims=True).astype(np.float32); x=np.concatenate([x,conf],0)
    if x.shape[2]==18: x=x[:,:,:17,:]
    if x.shape[0]!=3 or x.shape[2]!=17: raise ValueError(x.shape)
    x[2]=np.clip(x[2],0,1)
    return x

def select_primary_track(x):
    scores=[]
    for i in range(x.shape[3]):
        conf=x[2,:,:,i]; presence=(conf>.05).mean()
        motion=np.abs(np.diff(x[:2,:,:,i],axis=1)).mean() if x.shape[1]>1 else 0
        scores.append(presence+.05*float(motion))
    src=int(np.argmax(scores)); return x[:,:,:,src:src+1]

def pad_or_reduce_300(x):
    t=x.shape[1]; out=np.zeros((3,SEQ_LEN,NUM_JOINTS,MAX_PERSONS),np.float32)
    if t<=SEQ_LEN: out[:,:t,:,:1]=x[:,:,:,:1]; original=t
    else:
        idx=np.rint(np.linspace(0,t-1,SEQ_LEN)).astype(np.int64)
        out[:,:,:,:1]=x[:,idx,:,:1]; original=SEQ_LEN
    return out,original

def normalize_joint(x):
    x=x.copy()
    for m in range(MAX_PERSONS):
        valid=x[2:3,:,:,m]>.05
        hips=x[:2,:,[11,12],m]; hv=valid[:,:,[11,12]]
        center=(hips*hv).sum(2,keepdims=True)/np.maximum(hv.sum(2,keepdims=True),1)
        xy=(x[:2,:,:,m]-center)*valid
        good=np.sqrt((xy**2).sum(0))[valid[0]]
        scale=float(np.percentile(good,95)) if good.size else 1.
        x[:2,:,:,m]=xy/max(scale,1e-4)
    return x

def streams_and_masks(raw):
    j=normalize_joint(raw); b=np.zeros_like(j); motion=np.zeros_like(j)
    for v,p in enumerate(PARENT):
        b[:2,:,v]=j[:2,:,v]-j[:2,:,p]
        b[2,:,v]=np.minimum(j[2,:,v],j[2,:,p])
    motion[:2,1:]=j[:2,1:]-j[:2,:-1]
    motion[2,1:]=np.minimum(j[2,1:],j[2,:-1]); motion[2,0]=j[2,0]
    mask=np.any(j[2]>.05,axis=1).T
    tensors=tuple(torch.from_numpy(s.transpose(3,1,2,0).copy()) for s in (j,b,motion))
    return tensors,torch.from_numpy(mask.copy())
