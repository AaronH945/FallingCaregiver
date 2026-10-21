# Extracted verbatim from uagf_motion_se_vs_no_se_3seed_paired.ipynb; no training code executes on import.
from ..configs.constants import *

def normalize_digraph(A):
    degree = A.sum(0)
    inv = np.zeros_like(degree, dtype=np.float32)
    inv[degree > 0] = 1.0 / degree[degree > 0]
    return A @ np.diag(inv)

def coco17_adjacency_subsets():
    """Self, inward and outward subsets for the COCO-17 topology."""
    self_link = np.eye(NUM_JOINTS, dtype=np.float32)
    inward = np.zeros((NUM_JOINTS, NUM_JOINTS), dtype=np.float32)
    for parent, child in EDGES:
        inward[child, parent] = 1.0
    outward = inward.T
    return torch.tensor(np.stack([
        self_link,
        normalize_digraph(inward),
        normalize_digraph(outward),
    ]), dtype=torch.float32)

def person_average(z, mask):
    present = mask.any(-1).float()  # B,M
    return (z * present.unsqueeze(-1)).sum(1) / present.sum(1, keepdim=True).clamp_min(1)

class UnitTCN(nn.Module):
    def __init__(self, ci, co, kernel_size=9, stride=1, dropout=0.0):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, (kernel_size, 1), (stride, 1), (pad, 0), bias=False),
            nn.BatchNorm2d(co),
            nn.Dropout(dropout, inplace=False),
        )
    def forward(self, x):
        return self.net(x)

class UnitAdaptiveGCN(nn.Module):
    """Three-subset adaptive graph convolution following the 2S-AGCN design."""
    def __init__(self, ci, co):
        super().__init__()
        A = coco17_adjacency_subsets()
        self.num_subset = int(A.shape[0])
        self.PA = nn.Parameter(A.clone())
        inter = max(co // 4, 8)
        self.conv_a = nn.ModuleList([nn.Conv2d(ci, inter, 1) for _ in range(self.num_subset)])
        self.conv_b = nn.ModuleList([nn.Conv2d(ci, inter, 1) for _ in range(self.num_subset)])
        self.conv_d = nn.ModuleList([nn.Conv2d(ci, co, 1) for _ in range(self.num_subset)])
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(co)
        self.down = nn.Identity() if ci == co else nn.Sequential(
            nn.Conv2d(ci, co, 1, bias=False), nn.BatchNorm2d(co)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        n, _, t, v = x.shape
        y = 0
        for k in range(self.num_subset):
            qa = self.conv_a[k](x).permute(0, 3, 1, 2).reshape(n, v, -1)
            kb = self.conv_b[k](x).reshape(n, -1, v)
            dynamic = torch.matmul(qa, kb) / max(qa.shape[-1], 1)
            dynamic = torch.softmax(dynamic, dim=-1)
            adj = self.PA[k].unsqueeze(0) + self.alpha * dynamic
            value = self.conv_d[k](x)
            y = y + torch.einsum('nctv,nvw->nctw', value, adj)
        return self.relu(self.bn(y) + self.down(x))

class TCN_GCN_Unit(nn.Module):
    def __init__(self, ci, co, stride=1, residual=True):
        super().__init__()
        self.gcn = UnitAdaptiveGCN(ci, co)
        self.tcn = UnitTCN(co, co, stride=stride)
        if not residual:
            self.residual = lambda x: 0
        elif ci == co and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = UnitTCN(ci, co, kernel_size=1, stride=stride)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))

class AGCNStreamEncoder(nn.Module):
    """COCO-17, M=1 feature encoder; returns one 256-D video embedding."""
    out_dim = 256
    def __init__(self, base=AGCN_BASE_CHANNELS):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(MAX_PERSONS * NUM_JOINTS * IN_CHANNELS)
        self.layers = nn.ModuleList([
            TCN_GCN_Unit(3, base, residual=False),
            TCN_GCN_Unit(base, base),
            TCN_GCN_Unit(base, base),
            TCN_GCN_Unit(base, base * 2, stride=2),
            TCN_GCN_Unit(base * 2, base * 2),
            TCN_GCN_Unit(base * 2, base * 2),
            TCN_GCN_Unit(base * 2, base * 4, stride=2),
            TCN_GCN_Unit(base * 4, base * 4),
        ])
        self.proj = nn.Sequential(
            nn.Linear(base * 4, 256), nn.LayerNorm(256), nn.ReLU(inplace=True)
        )

    def forward(self, x, mask):
        b, m, t, v, c = x.shape
        # Official-style BN over M*V*C, independently for each time step.
        z = x.permute(0, 1, 3, 4, 2).contiguous().view(b, m * v * c, t)
        z = self.data_bn(z)
        z = z.view(b, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous()
        z = z.view(b * m, c, t, v)
        tm = mask.reshape(b * m, t)
        for layer in self.layers:
            z = layer(z)
        tm2 = F.interpolate(tm[:, None].float(), size=z.shape[2], mode='nearest').squeeze(1)
        z = (z * tm2[:, None, :, None]).sum((2, 3)) / (tm2.sum(1, keepdim=True) * v).clamp_min(1)
        z = self.proj(z).view(b, m, -1)
        return person_average(z, mask)

class TwoStreamAGCNBackbone(nn.Module):
    """Independent joint and bone AGCN streams with feature-level fusion."""
    out_dim = 256
    def __init__(self):
        super().__init__()
        self.joint_encoder = AGCNStreamEncoder()
        self.bone_encoder = AGCNStreamEncoder()
        self.fuse = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(0.2)
        )
    def forward(self, joint, bone, mask):
        joint_feature = self.joint_encoder(joint, mask)
        bone_feature = self.bone_encoder(bone, mask)
        return self.fuse(torch.cat([joint_feature, bone_feature], dim=-1))

class BoneTransformer(nn.Module):
    out_dim = 256
    def __init__(self, d=128):
        super().__init__()
        self.e = nn.Linear(3, d)
        self.jp = nn.Parameter(torch.randn(1, 1, NUM_JOINTS, d) * .02)
        self.tp = nn.Parameter(torch.randn(1, SEQ_LEN, d) * .02)
        spatial = nn.TransformerEncoderLayer(d, 4, 4*d, .1, batch_first=True, norm_first=True)
        temporal = nn.TransformerEncoderLayer(d, 4, 4*d, .1, batch_first=True, norm_first=True)
        self.s = nn.TransformerEncoder(spatial, 2)
        self.q = nn.TransformerEncoder(temporal, 2)
        self.o = nn.Linear(d, 256)
    def forward(self, x, mask):
        b, m, t, v, c = x.shape
        n = b * m
        mm = mask.reshape(n, t)
        safe = mm.clone(); safe[~safe.any(1), 0] = True
        z = self.e(x.reshape(n, t, v, c)) + self.jp
        z = self.s(z.reshape(n*t, v, -1)).mean(1).reshape(n, t, -1) + self.tp[:, :t]
        z = self.q(z, src_key_padding_mask=~safe)
        z = (z * mm.unsqueeze(-1)).sum(1) / mm.sum(1, keepdim=True).clamp_min(1)
        return person_average(self.o(z).reshape(b, m, -1), mask)

class SEBlock1D(nn.Module):
    """Channel recalibration for B,C,T motion features."""
    def __init__(self,channels=256,reduction=16):
        super().__init__()
        hidden=max(channels//reduction,8)
        self.fc=nn.Sequential(
            nn.Linear(channels,hidden),nn.ReLU(inplace=True),
            nn.Linear(hidden,channels),nn.Sigmoid(),
        )
    def forward(self,x):
        scale=self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x*scale

class MotionGraphTCN(nn.Module):
    out_dim = 256
    def __init__(self,use_se=True):
        super().__init__()
        # A compact adaptive graph front end is enough for the third expert.
        self.graph = TCN_GCN_Unit(3, 64, residual=False)
        self.branches = nn.ModuleList([
            nn.Conv1d(NUM_JOINTS * 64, 64, k, padding=k//2) for k in (3, 5, 7)
        ])
        self.dilated = nn.Conv1d(NUM_JOINTS * 64, 64, 3, padding=2, dilation=2)
        self.se = SEBlock1D(256, reduction=16) if use_se else nn.Identity()
        self.mix = nn.Sequential(
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 3, stride=2, padding=1), nn.ReLU()
        )
    def forward(self, x, mask):
        b, m, t, v, c = x.shape
        z = self.graph(x.reshape(b*m, t, v, c).permute(0, 3, 1, 2))
        z = z.permute(0, 1, 3, 2).reshape(b*m, 64*v, t)
        z = torch.cat([q(z) for q in self.branches] + [self.dilated(z)], 1)
        z = self.se(z)
        z = self.mix(z)
        tm = F.interpolate(mask.reshape(b*m, 1, t).float(), size=z.shape[-1], mode='nearest').squeeze(1)
        z = (z * tm[:, None]).sum(-1) / tm.sum(1, keepdim=True).clamp_min(1)
        return person_average(z.reshape(b, m, -1), mask)

class Adapter(nn.Module):
    def __init__(self):
        super().__init__(); self.p = nn.Linear(256, FUSION_DIM); self.n = nn.LayerNorm(FUSION_DIM)
    def forward(self, x):
        return self.n(self.p(x))

def uncertainty(logits):
    p = logits.softmax(-1)
    top = p.topk(min(2, NUM_CLASSES), -1).values
    margin = top[:, :1] - top[:, 1:2] if NUM_CLASSES > 1 else top[:, :1]
    entropy = -(p * (p + 1e-8).log()).sum(-1, keepdim=True) / math.log(NUM_CLASSES)
    return torch.cat([entropy, 1-margin, 1-top[:, :1]], -1)

class UAGF(nn.Module):
    def __init__(self,use_motion_se=True):
        super().__init__()
        self.two_stream_agcn = TwoStreamAGCNBackbone()
        self.bone_transformer = BoneTransformer()
        self.motion_graph = MotionGraphTCN(use_se=use_motion_se)
        self.adapters = nn.ModuleList([Adapter() for _ in range(3)])
        self.heads = nn.ModuleList([nn.Linear(FUSION_DIM, NUM_CLASSES) for _ in range(3)])
        self.gate = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 3))
        self.final = nn.Sequential(
            nn.Linear(FUSION_DIM, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, streams, mask):
        joint, bone, motion = streams
        raw = [
            self.two_stream_agcn(joint, bone, mask),
            self.bone_transformer(bone, mask),
            self.motion_graph(motion, mask),
        ]
        z = [adapter(feature) for adapter, feature in zip(self.adapters, raw)]
        branch = [head(feature) for head, feature in zip(self.heads, z)]
        u = torch.cat([uncertainty(logits) for logits in branch], -1)
        alpha = self.gate(u).softmax(-1)
        fused = (torch.stack(z, 1) * alpha.unsqueeze(-1)).sum(1)
        return dict(logits=self.final(fused), branch_logits=branch,
                    fused=fused, uncertainty=u, alpha=alpha)
