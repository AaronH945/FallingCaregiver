import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
NUM_JOINTS=17; IN_CHANNELS=3; SUPPORTED_INPUT_JOINTS=(17,18)
SEQ_LEN=300; MAX_PERSONS=1; FUSION_DIM=256; NUM_CLASSES=2
AGCN_BASE_CHANNELS=32
EDGES=[(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
       (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
PARENT=list(range(NUM_JOINTS))
for p,c in EDGES: PARENT[c]=p
