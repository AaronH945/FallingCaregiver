# Exact original prediction function; reference only.
from ..configs.constants import *

def predict(model,loader):
    model.eval(); ys=[]; ps=[]; ids=[]; alphas=[]
    for batch in loader:
        s,m,y,idx=move_batch(batch); out=model(s,m)
        ys.append(y.cpu().numpy()); ps.append(out['logits'].softmax(-1)[:,1].cpu().numpy())
        ids.append(np.asarray(idx)); alphas.append(out['alpha'].cpu().numpy())
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(ids),np.concatenate(alphas)

def move_batch(batch):
    streams,mask,y,idx=batch
    streams=tuple(x.to(DEVICE,non_blocking=True) for x in streams)
    return streams,mask.to(DEVICE,non_blocking=True),y.to(DEVICE,non_blocking=True),idx
