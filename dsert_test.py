"""
label-free cross-modal pretraining using DSERT-RoLL
VideoMamba backbone & label-efficiency evaluation via FCOS detector

General Overview
------------
1. Loads DSERT-RoLL clips: T consecutive frames of a dense camera (thermal or RGB) plus the
   matching event-camera frames, aligned to the dense camera, with 2D boxes projected from the
   dataset's 3D annotations (based on DSERT's viz.py).
2. Pretrains two-stream autoencoder (dense VideoMamba + event VideoMamba) with NO labels:
   hide most dense patches, reconstruct them from the event stream + what is left, with the loss
   weighted by where the event camera fired.
3. Moves dense encoder into an FCOS detector and compares, at several labeled-data fractions:
   random init | unweighted pretraining | shuffled-heatmap control | weighted | weighted+ego.

Backbones (--backbone)
----------------------
  videomamba : official OpenGVLab/VideoMamba model (requires NVIDIA GPU)
  mamba_ref  : a small pure-PyTorch bidirectional Mamba-style model with the same token layout (CPU training)

Key Commands
------------
  python dsert_test.py --smoke --backbone mamba_ref        # synthetic files that mimic DSERT's data, faster testing
  python dsert_test.py --root /data/DSERT-RoLL --inspect   # need to have downloaded data in same directory as this
  python dsert_test.py --root /data/DSERT-RoLL --vm-path /path/to/VideoMamba
"""

import argparse
import importlib.util
import math
import os
import pickle
import random
import re
import sys
import tempfile
import time
from collections import Counter, OrderedDict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models.detection import FCOS
from torchvision.ops import box_iou

cv2.setNumThreads(1)                     # DataLoader workers parallelise; avoid oversubscription

NUM_CLASSES = 4                          # background + Vehicle, Pedestrian, Cyclist/other
EVENT_HW = (704, 1152)                   # event camera (height, width), from DSERT's viz.py
CLASS_COLORS_BGR = {1: (0, 0, 255), 2: (0, 200, 0), 3: (255, 0, 0)}


class Cfg:
    """Geometry shared by the data pipeline and the models"""

    def __init__(self, height, width, clip_len, patch=16):
        assert height % 32 == 0 and width % 32 == 0, "height/width are multiples of 32"
        self.H, self.W, self.T, self.patch = height, width, clip_len, patch
        self.gh, self.gw = height // patch, width // patch


# 1. Heatmap from events
def make_heatmap(counts, patch, ego_expected=None, floor=0.1, ego_margin=1.0):
    cnt = counts.sum(0)                                          # (T,H,W)
    if ego_expected is not None:
        cnt = F.relu(cnt - ego_expected[None] - ego_margin)
    h = torch.log1p(cnt)[:, None]                                # (T,1,H,W)
    h = F.avg_pool2d(h, patch)                                   # patch resolution: tolerates small misalignment
    h = F.avg_pool2d(h, 3, 1, 1)                                 # light blur
    h = h / h.max().clamp_min(0.05)                              # one scale per clip; empty clips stay ~floor
    return floor + (1.0 - floor) * h.permute(1, 0, 2, 3)         # (1,T,GH,GW)


def heatmap_box_overlap(heat_frame, boxes, cfg):
    """Share of heatmap mass inside the boxes; heat_frame: (1,GH,GW)"""
    mass = heat_frame.repeat_interleave(cfg.patch, -2).repeat_interleave(cfg.patch, -1)[0]
    mass = mass - heat_frame.min()
    inside = box_mask(boxes, cfg)
    return float((mass * inside).sum() / (mass.sum() + 1e-6))


def box_mask(boxes, cfg):
    m = torch.zeros(cfg.H, cfg.W)
    for x1, y1, x2, y2 in boxes.round().long().tolist():
        m[max(y1, 0):y2, max(x1, 0):x2] = 1
    return m


# 2. 3D boxes -> 2D boxes in the dense camera
def class_of(name):
    n = str(name).lower()
    if n in ("vehicle", "car", "truck", "bus"):
        return 1
    if n == "pedestrian":
        return 2
    if n in ("sign", "dontcare", "unknown"):
        return None
    return 3                              # cyclist / bicycle / any other large object


_UNIT = np.array([[k - .5, l - .5, m - .5] for k in (0, 1) for l in (0, 1) for m in (0, 1)], np.float64)
_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def project_boxes(annos, K, T, src_wh, dst_wh, near=0.5, min_visible=0.25, min_px=4):
    boxes, labels = [], []
    if not annos or "name" not in annos or len(annos["name"]) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    R, t = T[:3, :3], T[:3, 3]
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    for name, dim, loc, yaw in zip(annos["name"], annos["dimensions"], annos["location"], annos["heading_angles"]):
        cls = class_of(name)
        if cls is None:
            continue
        sl, sw, sh = [float(v) for v in dim]
        tx, ty, tz = [float(v) for v in loc]
        c, s = math.cos(float(yaw)), math.sin(float(yaw))
        M = np.array([[sl * c, -sw * s, 0], [sl * s, sw * c, 0], [0, 0, sh]])
        corners = (M @ _UNIT.T) + np.array([[tx], [ty], [tz]])          # (3,8) in the Livox frame
        cam = R @ corners + t[:, None]                                   # (3,8) in the camera frame
        pts = []
        for i, j in _EDGES:
            a, b = cam[:, i], cam[:, j]
            if a[2] < near and b[2] < near:
                continue
            if a[2] < near:
                a = a + (b - a) * ((near - a[2]) / (b[2] - a[2]))
            elif b[2] < near:
                b = b + (a - b) * ((near - b[2]) / (a[2] - b[2]))
            pts += [a, b]
        if not pts:
            continue
        uvw = K @ np.array(pts).T
        u, v = uvw[0] / uvw[2] * sx, uvw[1] / uvw[2] * sy
        x1, y1, x2, y2 = u.min(), v.min(), u.max(), v.max()
        full = max(x2 - x1, 1e-6) * max(y2 - y1, 1e-6)
        cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, dst_wh[0]), min(y2, dst_wh[1])
        if cx2 - cx1 < min_px or cy2 - cy1 < min_px:
            continue
        if (cx2 - cx1) * (cy2 - cy1) / full < min_visible:
            continue
        boxes.append([cx1, cy1, cx2, cy2])
        labels.append(cls)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    return np.array(boxes, np.float32), np.array(labels, np.int64)


# 3. DSERT-RoLL
def find_sequences(root):
    """{sequence_name: folder} for every {weather}/{sequence} folder that has a label.pkl"""
    out = {}
    for w in sorted(os.listdir(root)):
        wd = os.path.join(root, w)
        if not os.path.isdir(wd) or w == "split":
            continue
        for s in sorted(os.listdir(wd)):
            if os.path.isfile(os.path.join(wd, s, "label.pkl")):
                out[s] = os.path.join(wd, s)
    return out


def read_split(root, name):
    """Sequence names from split/{name}.txt (tolerates 'seq', 'weather/seq' and extra columns)"""
    with open(os.path.join(root, "split", f"{name}.txt")) as f:
        toks = [re.split(r"[,\s]+", ln.strip())[0] for ln in f if ln.strip()]
    return [os.path.basename(t.rstrip("/")) for t in toks]


class DSERTRoLL(Dataset):
    def __init__(self, root, split, cfg, dense="thermal", stride=1, frame_step=5, max_seq=None,
                 weather=None, light=None, align="homography", event_hw=EVENT_HW, verbose=True):
        self.root, self.cfg, self.stride, self.align, self.event_hw = root, cfg, stride, align, event_hw
        self.dense_cam = "Thermal_L" if dense == "thermal" else "RGB_L"
        self.dense_key = "thermal_left_path" if dense == "thermal" else "rgb_left_path"
        found, names = find_sequences(root), read_split(root, split)
        missing = [n for n in names if n not in found]
        names = [n for n in names if n in found]
        if weather:
            names = [n for n in names if os.path.basename(os.path.dirname(found[n])) in weather]
        if max_seq and len(names) > max_seq:                       # evenly spaced, deterministic
            names = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, max_seq).astype(int))]
        self.recs, self.index = [], []
        for n in names:
            with open(os.path.join(found[n], "label.pkl"), "rb") as f:
                lab = pickle.load(f)
            meta, info = lab["meta"], lab["info"]
            if light and meta.get("light") not in light:
                continue
            rec = dict(name=n, dir=found[n], weather=os.path.basename(os.path.dirname(found[n])),
                       light=meta.get("light", "?"), meta=meta, info=info, hm=None, ego=None)
            r = len(self.recs)
            self.recs.append(rec)
            for fi in range((cfg.T - 1) * stride, len(info), frame_step):
                if os.path.isfile(self._p(rec, fi, self.dense_key) or "") and \
                        os.path.isfile(self._p(rec, fi, "event_left_path") or ""):
                    self.index.append((r, fi))
        if verbose:
            print(f"[{split}] {len(self.recs)} sequences, {len(self.index)} clips "
                  f"({len(missing)} listed sequences not found on disk)")

    def __len__(self):
        return len(self.index)

    def _p(self, rec, fi, key):
        rel = rec["info"][fi].get("sensor", {}).get(key)
        return None if rel is None else os.path.join(self.root, rel)

    # load raw data
    def _load_dense_raw(self, rec, fi):
        p = self._p(rec, fi, self.dense_key)
        if p.lower().endswith(".npz"):
            with np.load(p) as z:
                a = z["image"] if "image" in z.files else z[z.files[0]]
        else:
            a = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return np.asarray(a)

    def _load_events(self, rec, fi):
        with np.load(self._p(rec, fi, "event_left_path")) as z:
            return z["event"] if "event" in z.files else z[z.files[0]]

    # dense: resize + intensity normalisation
    def _prep_dense(self, raws):
        cfg = self.cfg
        single = raws[0].ndim == 2 or raws[0].shape[-1] == 1
        is_u8 = raws[0].dtype == np.uint8
        fr = []
        for a in raws:
            if a.ndim == 3 and a.shape[-1] == 1:
                a = a[..., 0]
            fr.append(cv2.resize(a.astype(np.float32), (cfg.W, cfg.H), interpolation=cv2.INTER_AREA))
        x = np.stack(fr)                                            # (T,H,W) or (T,H,W,3)
        if is_u8 and not single:
            x = x / 255.0
        else:                                                       # raw thermal: robust min-max over the clip
            lo, hi = np.percentile(x, (1, 99))
            x = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)
        if x.ndim == 3:
            x = np.repeat(x[..., None], 3, axis=-1)
        return x.astype(np.float32)                                 # (T,H,W,3)

    # events: align to the dense camera and accumulate
    def _event_map(self, rec, src_wh):
        """3x3 matrix taking event pixels (x,y) to resized dense pixels (u,v)"""
        if rec["hm"] is not None:
            return rec["hm"]
        cfg, (eh, ew) = self.cfg, self.event_hw
        rescale = np.diag([cfg.W / ew, cfg.H / eh, 1.0])
        Hm = rescale
        if self.align == "homography":
            try:
                cal = rec["meta"]["calibration"]
                Kd = np.asarray(cal[self.dense_cam]["intrinsic"], np.float64)
                Ke = np.asarray(cal["Event_L"]["intrinsic"], np.float64)
                Rd = np.asarray(cal["Livox"][self.dense_cam], np.float64)[:3, :3]
                Re = np.asarray(cal["Livox"]["Event_L"], np.float64)[:3, :3]
                # infinite homography: exact for distant points, small parallax for near ones
                H0 = Kd @ (Rd @ Re.T) @ np.linalg.inv(Ke)
                Hm = np.diag([cfg.W / src_wh[0], cfg.H / src_wh[1], 1.0]) @ H0
            except (KeyError, TypeError, np.linalg.LinAlgError) as e:
                print(f"[warn] calibration unusable ({e!r}); falling back to plain rescaling")
        rec["hm"] = Hm
        return Hm

    def _counts(self, ev, Hm):
        H, W = self.cfg.H, self.cfg.W
        if ev.size == 0:
            return np.zeros((2, H, W), np.float32)
        x, y, pol = ev[:, 0].astype(np.float64), ev[:, 1].astype(np.float64), ev[:, 2]
        p = Hm @ np.vstack([x, y, np.ones_like(x)])
        ok = p[2] > 1e-9
        w = np.where(ok, p[2], 1.0)
        iu, iv = np.floor(p[0] / w).astype(np.int64), np.floor(p[1] / w).astype(np.int64)
        ok &= (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
        ch = (pol[ok] <= 0).astype(np.int64)                        # 0 = positive, 1 = negative
        lin = ch * H * W + iv[ok] * W + iu[ok]
        return np.bincount(lin, minlength=2 * H * W).reshape(2, H, W).astype(np.float32)

    def _ego_baseline(self, rec, Hm):
        if rec["ego"] is None:
            n = len(rec["info"])
            acc, used = np.zeros((self.cfg.H, self.cfg.W), np.float32), 0
            for f in np.unique(np.linspace(0, n - 1, min(12, n)).astype(int)):
                p = self._p(rec, int(f), "event_left_path")
                if p and os.path.isfile(p):
                    acc += self._counts(self._load_events(rec, int(f)), Hm).sum(0)
                    used += 1
            rec["ego"] = torch.from_numpy(acc / max(used, 1))
        return rec["ego"]

    # one clip
    def __getitem__(self, i):
        r, fi = self.index[i]
        rec, cfg = self.recs[r], self.cfg
        fis = [fi - (cfg.T - 1 - k) * self.stride for k in range(cfg.T)]
        raws = [self._load_dense_raw(rec, f) for f in fis]
        src_wh = (raws[0].shape[1], raws[0].shape[0])
        dense = torch.from_numpy(self._prep_dense(raws)).permute(3, 0, 1, 2).contiguous()   # (3,T,H,W)

        Hm = self._event_map(rec, src_wh)
        counts = torch.from_numpy(np.stack([self._counts(self._load_events(rec, f), Hm) for f in fis], 1))
        heat = make_heatmap(counts, cfg.patch)
        heat_ego = make_heatmap(counts, cfg.patch, ego_expected=self._ego_baseline(rec, Hm))

        try:
            cal = rec["meta"]["calibration"]
            K = np.asarray(cal[self.dense_cam]["intrinsic"], np.float64)
            T = np.asarray(cal["Livox"][self.dense_cam], np.float64)
            boxes, labels = project_boxes(rec["info"][fi].get("annos"), K, T, src_wh, (cfg.W, cfg.H))
        except (KeyError, TypeError):
            boxes, labels = np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
        return dict(dense=dense, events=counts, heat=heat, heat_ego=heat_ego,
                    target={"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels)},
                    meta=(rec["weather"], rec["light"], rec["name"], fi))


def collate(b):
    out = {k: torch.stack([x[k] for x in b]) for k in ("dense", "events", "heat", "heat_ego")}
    out["target"] = [x["target"] for x in b]
    out["meta"] = [x["meta"] for x in b]
    return out


# 4. VideoMamba
def import_videomamba(vm_path):
    """Load VideoMamba's videomamba.py by file path (its package __init__ pulls in unrelated models)"""
    f = os.path.join(os.path.expanduser(vm_path), "videomamba", "video_sm", "models", "videomamba.py")
    if not os.path.isfile(f):
        raise SystemExit(f"VideoMamba not found at {f}. Clone https://github.com/OpenGVLab/VideoMamba "
                         "and pass --vm-path <repo folder>.")
    spec = importlib.util.spec_from_file_location("vm_videomamba", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vm_videomamba"] = mod
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:
        raise SystemExit(f"Could not import VideoMamba ({e}).\nIt needs timm, einops and the repo's own forks of "
                         "mamba_ssm and causal-conv1d on an NVIDIA GPU machine:\n"
                         "  pip install -e <repo>/causal-conv1d && pip install -e <repo>/mamba\n"
                         "To test the pipeline without them use --backbone mamba_ref.")
    return mod


def vm_tokens(net, x):
    from einops import rearrange
    mod = sys.modules[type(net).__module__]
    x = net.patch_embed(x)
    B, C, T, GH, GW = x.shape
    x = x.permute(0, 2, 3, 4, 1).reshape(B * T, GH * GW, C)
    x = torch.cat((net.cls_token.expand(x.shape[0], -1, -1), x), 1) + net.pos_embed
    cls_tokens, x = x[:B, :1, :], x[:, 1:]
    x = rearrange(x, "(b t) n m -> (b n) t m", b=B, t=T) + net.temporal_pos_embedding
    x = rearrange(x, "(b n) t m -> b (t n) m", b=B, t=T)
    x = net.pos_drop(torch.cat((cls_tokens, x), 1))
    residual, hidden = None, x
    for layer in net.layers:
        hidden, residual = layer(hidden, residual)
    if not net.fused_add_norm:
        residual = hidden if residual is None else residual + net.drop_path(hidden)
        hidden = net.norm_f(residual.to(dtype=net.norm_f.weight.dtype))
    else:
        fn = mod.rms_norm_fn if isinstance(net.norm_f, mod.RMSNorm) else mod.layer_norm_fn
        hidden = fn(net.drop_path(hidden), net.norm_f.weight, net.norm_f.bias, eps=net.norm_f.eps,
                    residual=residual, prenorm=False, residual_in_fp32=net.residual_in_fp32)
    return hidden[:, 1:, :].reshape(B, T, GH, GW, -1)


class VideoMambaEncoder(nn.Module):
    VARIANTS = {"tiny": (192, 24), "small": (384, 24), "middle": (576, 32)}      # (embed_dim, depth), as in the repo

    def __init__(self, vm, in_ch, cfg, size="tiny", fused=True):
        super().__init__()
        dim, depth = self.VARIANTS[size]
        self.embed_dim = dim
        self.net = vm.VisionMamba(img_size=(cfg.H, cfg.W), patch_size=cfg.patch, depth=depth, embed_dim=dim,
                                  channels=in_ch, num_classes=0, drop_path_rate=0.1, rms_norm=fused,
                                  residual_in_fp32=True, fused_add_norm=fused, kernel_size=1, num_frames=cfg.T)

    def forward(self, x):
        return vm_tokens(self.net, x)


def ssd_scan(u, delta, A, Bm, Cm, chunk=16):
    b, L, d = u.shape
    n = Bm.shape[-1]
    pad = (-L) % chunk
    if pad:                                                   # zero delta and zero input => padded steps are inert
        u, delta, Bm, Cm = [F.pad(t, (0, 0, 0, pad)) for t in (u, delta, Bm, Cm)]
    nc = (L + pad) // chunk
    u, delta = u.reshape(b, nc, chunk, d), delta.reshape(b, nc, chunk, d)
    Bm, Cm = Bm.reshape(b, nc, chunk, n), Cm.reshape(b, nc, chunk, n)
    a = torch.cumsum(-delta * A, dim=2)                       # (b,nc,Lc,d), non-increasing
    tri = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=u.device))
    seg = (a[:, :, :, None, :] - a[:, :, None, :, :]).masked_fill(~tri[None, None, :, :, None], float("-inf"))
    CB = torch.einsum("bctn,bcsn->bcts", Cm, Bm)
    y_in = torch.einsum("bcts,bctsd,bcsd->bctd", CB, torch.exp(seg), delta * u)
    S, outs = u.new_zeros(b, d, n), []
    for c in range(nc):                                       # carry the state across chunks
        ac = a[:, c]
        outs.append(y_in[:, c] + torch.einsum("btn,bdn->btd", Cm[:, c], S) * torch.exp(ac))
        end = ac[:, -1]
        w = torch.exp(end[:, None, :] - ac) * delta[:, c] * u[:, c]
        S = torch.exp(end)[:, :, None] * S + torch.einsum("bsd,bsn->bdn", w, Bm[:, c])
    return torch.cat(outs, 1)[:, :L]


class RefSSM(nn.Module):
    def __init__(self, d_inner, d_state=16, d_conv=4):
        super().__init__()
        self.d_state, self.dt_rank = d_state, max(1, math.ceil(d_inner / 16))
        self.conv = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        dt = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))      # softplus(bias) in [1e-3, 1e-1]
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, float(d_state), d_inner)))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x):
        L = x.shape[1]
        x = F.silu(self.conv(x.transpose(1, 2))[..., :L]).transpose(1, 2)
        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], -1)
        y = ssd_scan(x, F.softplus(self.dt_proj(dt)), torch.exp(self.A_log), Bm, Cm)
        return y + x * self.D


class RefBiMambaBlock(nn.Module):
    def __init__(self, dim, expand=2, d_state=16):
        super().__init__()
        di = expand * dim
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * di)
        self.fwd, self.bwd = RefSSM(di, d_state), RefSSM(di, d_state)
        self.out_proj = nn.Linear(di, dim)

    def forward(self, x):
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        y = (self.fwd(u) + self.bwd(u.flip(1)).flip(1)) * F.silu(z)
        return x + self.out_proj(y)


class RefMambaEncoder(nn.Module):
    def __init__(self, in_ch, cfg, embed_dim=96, depth=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv3d(in_ch, embed_dim, (1, cfg.patch, cfg.patch), (1, cfg.patch, cfg.patch))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, cfg.gh * cfg.gw, embed_dim))
        self.time_embed = nn.Parameter(torch.zeros(1, cfg.T, 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        self.blocks = nn.ModuleList([RefBiMambaBlock(embed_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.patch_embed(x)                                  # (B,D,T,GH,GW)
        B, D, T, GH, GW = x.shape
        x = x.flatten(3).permute(0, 2, 3, 1) + self.pos_embed + self.time_embed     # (B,T,N,D)
        x = x.reshape(B, T * GH * GW, D)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).view(B, T, GH, GW, D)


def make_encoder_factory(args, cfg):
    if args.backbone == "videomamba":
        vm = import_videomamba(args.vm_path)
        return lambda in_ch: VideoMambaEncoder(vm, in_ch, cfg, args.vm_size, fused=not args.vm_unfused)
    return lambda in_ch: RefMambaEncoder(in_ch, cfg, args.ref_dim, args.ref_depth)


# 5. Two-stream cross-modal autoencoder
class PatchDecoder(nn.Module):

    def __init__(self, dim, patch, out_ch=3):
        super().__init__()
        self.p, self.c = patch, out_ch
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_ch * patch * patch))

    def forward(self, tok):
        B, T, GH, GW, _ = tok.shape
        x = self.net(tok).view(B, T, GH, GW, self.c, self.p, self.p)
        return x.permute(0, 4, 1, 2, 5, 3, 6).reshape(B, self.c, T, GH * self.p, GW * self.p)


class ClipAE(nn.Module):
    def __init__(self, make_encoder, patch):
        super().__init__()
        self.enc_dense, self.enc_event = make_encoder(3), make_encoder(2)
        D = self.enc_dense.embed_dim
        self.fuse = nn.Sequential(nn.Linear(2 * D, D), nn.GELU())
        self.dec = PatchDecoder(D, patch)

    def forward(self, dense_masked, events):
        fd = self.enc_dense(dense_masked)
        fe = self.enc_event(torch.log1p(events))                 # log-compress counts
        return self.dec(self.fuse(torch.cat([fd, fe], -1)))


def make_mask(B, cfg, ratio, mode, device):
    n, k = cfg.gh * cfg.gw, int(ratio * cfg.gh * cfg.gw)
    rows = B if mode == "tube" else B * cfg.T
    m = torch.zeros(rows, n, device=device)
    m.scatter_(1, torch.rand(rows, n, device=device).argsort(1)[:, :k], 1.0)
    if mode == "tube":
        return m.view(B, 1, 1, cfg.gh, cfg.gw).expand(B, 1, cfg.T, cfg.gh, cfg.gw).contiguous()
    return m.view(B, 1, cfg.T, cfg.gh, cfg.gw)


def recon_loss(pred, target, heat, mask, patch):
    B, C, T, H, W = pred.shape
    err = (pred - target).abs().mean(1).view(B, T, H // patch, patch, W // patch, patch).mean((3, 5))
    w, m = heat[:, 0], mask[:, 0]
    return (err * w * m).sum() / ((w * m).sum() + 1e-6)


PRETRAIN_VARIANTS = ["unweighted", "weighted_shuffled", "weighted", "weighted_ego"]


def pick_heat(variant, heat, heat_ego):
    return {"unweighted": lambda: torch.ones_like(heat), "weighted": lambda: heat,
            "weighted_ego": lambda: heat_ego,
            "weighted_shuffled": lambda: heat.roll(1, 0)}[variant]()   # another clip's heatmap: location info destroyed


def pretrain(variant, loader, epochs, device, cfg, make_encoder, mask_ratio, mask_mode, lr):
    ae = ClipAE(make_encoder, cfg.patch).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=0.05)
    t0 = time.time()
    for ep in range(epochs):
        ae.train()
        tot, n = 0.0, 0
        for b in loader:
            dense, ev = b["dense"].to(device), b["events"].to(device)
            heat = pick_heat(variant, b["heat"], b["heat_ego"]).to(device)
            mask = make_mask(dense.size(0), cfg, mask_ratio, mask_mode, device)
            pix = mask.repeat_interleave(cfg.patch, -2).repeat_interleave(cfg.patch, -1)
            loss = recon_loss(ae(dense * (1 - pix), ev), dense, heat, mask, cfg.patch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
            opt.step()
            tot, n = tot + loss.item(), n + 1
        print(f"  [pretrain:{variant}] epoch {ep + 1}/{epochs} loss {tot / max(n, 1):.4f} (not comparable across variants)")
    print(f"  [pretrain:{variant}] {time.time() - t0:.0f}s")
    return {k: v.cpu() for k, v in ae.enc_dense.state_dict().items()}, ae


@torch.no_grad()
def eval_recon(ae, loader, device, cfg, mask_ratio, mask_mode):
    """Hold-out UNWEIGHTED error on hidden patches: overall and inside GT boxes"""
    ae.eval()
    torch.manual_seed(123)
    s_all = n_all = s_obj = n_obj = 0.0
    for b in loader:
        dense, ev = b["dense"].to(device), b["events"].to(device)
        mask = make_mask(dense.size(0), cfg, mask_ratio, mask_mode, device)
        pix = mask.repeat_interleave(cfg.patch, -2).repeat_interleave(cfg.patch, -1)
        err = (ae(dense * (1 - pix), ev) - dense).abs().mean(1, keepdim=True)          # (B,1,T,H,W)
        bm = torch.stack([box_mask(t["boxes"], cfg) for t in b["target"]]).to(device)[:, None, None]
        s_all, n_all = s_all + float((err * pix).sum()), n_all + float(pix.sum())
        s_obj, n_obj = s_obj + float((err * pix * bm).sum()), n_obj + float((pix * bm).sum())
    return s_all / max(n_all, 1), s_obj / max(n_obj, 1)


# 6. VideoMamba encoder + simple feature pyramid + torchvision FCOS
class ClipBackbone(nn.Module):

    def __init__(self, encoder, cfg, ch=256):
        super().__init__()
        self.encoder, self.T = encoder, cfg.T
        D, self.out_channels = encoder.embed_dim, ch
        self.p3 = nn.ConvTranspose2d(D, ch, 2, 2)                          # stride 8
        self.p4 = nn.Conv2d(D, ch, 1)                                      # stride 16
        self.p5 = nn.Conv2d(D, ch, 3, 2, 1)                                # stride 32
        self.p6 = nn.Conv2d(ch, ch, 3, 2, 1)                               # stride 64
        self.p7 = nn.Conv2d(ch, ch, 3, 2, 1)                               # stride 128

    def forward(self, x):
        B, _, H, W = x.shape
        clip = x.view(B, self.T, 3, H, W).permute(0, 2, 1, 3, 4)           # (B,3,T,H,W)
        f = self.encoder(clip)[:, -1].permute(0, 3, 1, 2).contiguous()     # (B,D,GH,GW)
        p5 = self.p5(f)
        p6 = self.p6(F.relu(p5))
        return OrderedDict([("0", self.p3(f)), ("1", self.p4(f)), ("2", p5), ("p6", p6), ("p7", self.p7(F.relu(p6)))])


def build_detector(make_encoder, cfg, encoder_state=None):
    enc = make_encoder(3)
    if encoder_state is not None:
        enc.load_state_dict(encoder_state)
    # mean 0 / std 1: detector sees the same [0,1] pixels the autoencoder was pretrained on
    return FCOS(ClipBackbone(enc, cfg), num_classes=NUM_CLASSES, min_size=cfg.H, max_size=cfg.W,
                image_mean=[0.0] * (3 * cfg.T), image_std=[1.0] * (3 * cfg.T), score_thresh=0.05)


def clip_images(dense):
    B, C, T, H, W = dense.shape
    return list(dense.permute(0, 2, 1, 3, 4).reshape(B, T * C, H, W))


def average_precision_50(preds, gts, iou_thr=0.5):
    aps = []
    for c in range(1, NUM_CLASSES):
        gt_c, recs, n_gt = {}, [], 0
        for i, (p, g) in enumerate(zip(preds, gts)):
            gb = g["boxes"][g["labels"] == c]
            gt_c[i], n_gt = gb, n_gt + len(gb)
            m = p["labels"] == c
            recs += [(s, i, b) for s, b in zip(p["scores"][m].tolist(), p["boxes"][m])]
        if n_gt == 0:
            continue
        if not recs:
            aps.append(0.0)
            continue
        recs.sort(key=lambda r: -r[0])
        used = {i: torch.zeros(len(gb), dtype=torch.bool) for i, gb in gt_c.items()}
        tp = []
        for s, i, b in recs:
            hit = 0
            if len(gt_c[i]):
                iou = box_iou(b[None], gt_c[i])[0]
                j = int(iou.argmax())
                if iou[j] >= iou_thr and not used[i][j]:
                    used[i][j], hit = True, 1
            tp.append(hit)
        tp_c = torch.tensor(tp, dtype=torch.float32).cumsum(0)
        fp_c = torch.arange(1, len(tp) + 1, dtype=torch.float32) - tp_c
        rec, prec = tp_c / n_gt, tp_c / (tp_c + fp_c)
        mrec = torch.cat([torch.zeros(1), rec, torch.ones(1)])
        mpre = torch.cat([torch.zeros(1), prec, torch.zeros(1)])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = (mrec[1:] != mrec[:-1]).nonzero().flatten()
        aps.append(float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum()))
    return sum(aps) / len(aps) if aps else float("nan")      # nan = no ground-truth boxes to score


@torch.no_grad()
def evaluate(model, loader, device):
    """AP@0.5 overall and per weather condition"""
    model.to(device).eval()
    preds, gts, conds = [], [], []
    for b in loader:
        outs = model(clip_images(b["dense"].to(device)))
        for o, t, m in zip(outs, b["target"], b["meta"]):
            preds.append({k: v.cpu() for k, v in o.items()})
            gts.append(t)
            conds.append(m[0])
    by = {}
    for w in sorted(set(conds)):
        sel = [i for i, c in enumerate(conds) if c == w]
        by[w] = average_precision_50([preds[i] for i in sel], [gts[i] for i in sel])
    return average_precision_50(preds, gts), by


def finetune(model, loader, epochs, device, lr):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for b in loader:
            tg = [{k: v.to(device) for k, v in t.items()} for t in b["target"]]
            loss = sum(model(clip_images(b["dense"].to(device)), tg).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
    return time.time() - t0


# 7. Inspects data
def inspect(ds, cfg, out_dir, n_overlays=6):
    os.makedirs(out_dir, exist_ok=True)
    rec = ds.recs[0]
    print(f"\nfirst sequence: {rec['name']}  weather={rec['weather']}  light={rec['light']}  frames={len(rec['info'])}")
    fi = ds.index[0][1]
    for label, key in (("dense", ds.dense_key), ("event", "event_left_path")):
        p = ds._p(rec, fi, key)
        if p.lower().endswith(".npz"):
            with np.load(p) as z:
                for k in z.files:
                    a = z[k]
                    extra = f" first row {a[0].tolist()}" if k == "event" and a.ndim == 2 and len(a) else ""
                    print(f"  {label} npz key '{k}': shape {a.shape} dtype {a.dtype} min {a.min()} max {a.max()}{extra}")
        else:
            a = cv2.imread(p)
            print(f"  {label} image: shape {a.shape} dtype {a.dtype}")
    cal = rec["meta"].get("calibration", {})
    print("  calibration keys:", sorted(cal.keys()))
    names, per_frame = Counter(), []
    for r, f in ds.index[:: max(1, len(ds.index) // 300)]:
        a = ds.recs[r]["info"][f].get("annos") or {}
        names.update(str(x) for x in a.get("name", []))
    print("  annotation class names seen:", dict(names), "(mapped: Vehicle->1, Pedestrian->2, Sign skipped, rest->3)")
    ov_raw, ov_ego, ov_shuf, chance, nb = [], [], [], [], []
    samples = [ds[i] for i in np.linspace(0, len(ds) - 1, min(40, len(ds))).astype(int)]
    for k, s in enumerate(samples):
        bx = s["target"]["boxes"]
        nb.append(len(bx))
        if len(bx) == 0:
            continue
        ov_raw.append(heatmap_box_overlap(s["heat"][:, -1], bx, cfg))
        ov_ego.append(heatmap_box_overlap(s["heat_ego"][:, -1], bx, cfg))
        ov_shuf.append(heatmap_box_overlap(samples[(k + 1) % len(samples)]["heat"][:, -1], bx, cfg))
        chance.append(float(box_mask(bx, cfg).mean()))
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    print(f"  boxes per clip: mean {np.mean(nb):.2f}, clips with none {np.mean([x == 0 for x in nb]):.0%}")
    print(f"  heatmap mass inside boxes: raw {mean(ov_raw):.3f} | ego {mean(ov_ego):.3f} | "
          f"shuffled control {mean(ov_shuf):.3f} | chance {mean(chance):.3f}")
    print("  -> raw should be clearly above chance; if it is not, fix the alignment before training.")
    eh, ew = ds.event_hw
    Hm = rec["hm"]
    if Hm is not None:
        corners = np.array([[0, 0, 1], [ew, 0, 1], [0, eh, 1], [ew, eh, 1]], float).T
        q = Hm @ corners
        print("  event-image corners land at dense pixels (u,v):", np.round((q[:2] / q[2]).T, 0).tolist(),
              f"(dense image is {cfg.W}x{cfg.H})")
    for k, s in enumerate(samples[:n_overlays]):
        img = (s["dense"][:, -1].permute(1, 2, 0).numpy() * 255).astype(np.uint8)[..., ::-1].copy()
        ev = s["events"][:, -1].numpy()
        evim = np.zeros_like(img)
        evim[..., 2] = np.clip(ev[0] * 120, 0, 255)
        evim[..., 0] = np.clip(ev[1] * 120, 0, 255)
        left = img.copy()
        for (x1, y1, x2, y2), lab in zip(s["target"]["boxes"].tolist(), s["target"]["labels"].tolist()):
            cv2.rectangle(left, (int(x1), int(y1)), (int(x2), int(y2)), CLASS_COLORS_BGR[int(lab)], 2)
        mid = cv2.addWeighted(img, 0.6, evim, 1.0, 0)
        hm = s["heat"][0, -1].numpy().repeat(cfg.patch, 0).repeat(cfg.patch, 1)
        hm = cv2.applyColorMap((255 * (hm - hm.min()) / (np.ptp(hm) + 1e-6)).astype(np.uint8), cv2.COLORMAP_MAGMA)
        cv2.imwrite(os.path.join(out_dir, f"inspect_{k}.png"), np.concatenate([left, mid, hm], 1))
    print(f"  wrote {min(n_overlays, len(samples))} overlays to {out_dir}/ (boxes | dense+events | heatmap)")


# 8. "Smoke" tests
def make_fake_dataset(root, n_seq=4, n_frames=16, seed=0):
    if os.path.isfile(os.path.join(root, "split", "train.txt")):
        return
    rng = np.random.RandomState(seed)
    R0 = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)          # Livox (x fwd,y left,z up) -> camera (x right,y down,z fwd)
    Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    cams = {"Thermal_L": ((640, 512), [[600, 0, 320], [0, 600, 256], [0, 0, 1]], 0.0, (0, .10, 0)),
            "RGB_L": ((1024, 768), [[800, 0, 512], [0, 800, 384], [0, 0, 1]], 0.01, (.05, 0, 0)),
            "Event_L": ((1152, 704), [[1000, 0, 576], [0, 1000, 352], [0, 0, 1]], -0.02, (-.05, .10, 0))}
    ext = {}
    for c, (_, _, yaw, t) in cams.items():
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Ry(yaw) @ R0, t
        ext[c] = T
    calib = {c: {"intrinsic": np.array(v[1], float)} for c, v in cams.items()}
    for s in ("Livox", "Ouster", "Radar"):
        calib[s] = {c: ext[c] for c in cams}
    proj = lambda p, c: (lambda v: v[:2] / v[2])(np.array(cams[c][1], float) @ (ext[c][:3, :3] @ p + ext[c][:3, 3]))

    def silhouette(box, c):
        sl, sw, sh, tx, ty, tz, yaw = box
        cs, sn = math.cos(yaw), math.sin(yaw)
        M = np.array([[sl * cs, -sw * sn, 0], [sl * sn, sw * cs, 0], [0, 0, sh]])
        pts = np.array([proj(M @ np.array([k - .5, l - .5, m - .5]) + [tx, ty, tz], c)
                        for k in (0, 1) for l in (0, 1) for m in (0, 1)])
        return pts.min(0), pts.max(0)

    kinds = {"Vehicle": (4.2, 1.8, 1.6), "Pedestrian": (0.6, 0.6, 1.7), "Cyclist": (1.8, 0.6, 1.7)}
    names = []
    for s in range(n_seq):
        weather = ["Clear", "Fog"][s % 2]
        name = f"2025_01_{s + 1:02d}_10_00_00"
        names.append(name)
        d = os.path.join(root, weather, name)
        for sub in ("rectified_THERMAL_L", "rectified_EVENT_L", "rectified_crop_RGB_L"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        objs = []
        for _ in range(3):
            kd = list(kinds)[rng.randint(3)]
            objs.append(dict(kind=kd, dim=kinds[kd], pos=np.array([rng.uniform(9, 26), rng.uniform(-5, 5), kinds[kd][2] / 2]),
                             vel=np.array([rng.uniform(-.8, .8), rng.uniform(-.3, .3), 0]) if rng.rand() < .7 else np.zeros(3),
                             moving=None))
        stripes = rng.randint(0, 1100, 6)
        info = []
        for f in range(n_frames):
            ann = dict(name=[], dimensions=[], location=[], heading_angles=[], obj_ids=[])
            boxes = []
            for k, o in enumerate(objs):
                o["pos"] = o["pos"] + o["vel"] - np.array([0.4, 0, 0])           # ego drives forward 0.4 m/frame
                if o["pos"][0] < 5:
                    o["pos"][0] += 25
                ann["name"].append(o["kind"]); ann["dimensions"].append(o["dim"]); ann["obj_ids"].append(k)
                ann["location"].append(o["pos"].copy()); ann["heading_angles"].append(0.0)
                boxes.append((*o["dim"], *o["pos"], 0.0, bool(np.any(o["vel"] != 0))))
            rel = lambda sub, ext_: os.path.join(weather, name, sub, f"{f:06d}.{ext_}")
            # thermal (sequence 0: 2D uint16, others: 3-channel uint8)
            (tw, th) = cams["Thermal_L"][0]
            th_img = (7000 + rng.randn(th, tw) * 60).astype(np.float64)
            rgb = np.full((768, 1024, 3), 90, np.uint8)
            for b in boxes:
                (x1, y1), (x2, y2) = silhouette(b[:7], "Thermal_L")
                th_img[max(int(y1), 0):max(int(y2), 0), max(int(x1), 0):max(int(x2), 0)] += 2500
                (x1, y1), (x2, y2) = silhouette(b[:7], "RGB_L")
                rgb[max(int(y1), 0):max(int(y2), 0), max(int(x1), 0):max(int(x2), 0)] = (60, 140, 220)
            if s == 0:
                th_arr = th_img.astype(np.uint16)
            else:
                th_arr = np.repeat(np.clip((th_img - 6500) / 4000 * 255, 0, 255).astype(np.uint8)[..., None], 3, -1)
            np.savez(os.path.join(root, rel("rectified_THERMAL_L", "npz")), image=th_arr)
            cv2.imwrite(os.path.join(root, rel("rectified_crop_RGB_L", "jpg")), rgb)
            # events in the event camera
            ex, ey, ep = [], [], []
            for sx_ in stripes:
                ys = np.arange(0, 704)[rng.rand(704) < 0.15]
                ex += [np.full(len(ys), sx_)]; ey += [ys]; ep += [np.ones(len(ys))]
            for b in boxes:
                (x1, y1), (x2, y2) = silhouette(b[:7], "Event_L")
                dens = 0.8 if b[7] else 0.04
                gx, gy = np.arange(int(x1), int(x2) + 1), np.arange(int(y1), int(y2) + 1)
                for xs_, ys_, pol in ((np.full(len(gy), int(x1)), gy, 1), (np.full(len(gy), int(x2)), gy, 0),
                                      (gx, np.full(len(gx), int(y1)), 1), (gx, np.full(len(gx), int(y2)), 0)):
                    keep = rng.rand(len(xs_)) < dens
                    ex += [xs_[keep]]; ey += [ys_[keep]]; ep += [np.full(int(keep.sum()), pol)]
            ex, ey, ep = np.concatenate(ex), np.concatenate(ey), np.concatenate(ep)
            ok = (ex >= 0) & (ex < 1152) & (ey >= 0) & (ey < 704)
            arr = np.stack([ex[ok], ey[ok], ep[ok], np.sort(rng.rand(int(ok.sum())))], 1).astype(np.float32)
            np.savez(os.path.join(root, rel("rectified_EVENT_L", "npz")), event=arr)
            info.append(dict(time_stamp=f * 0.1, sample_idx=f, frame_idx=f, sequence_name=name, pose=np.eye(4),
                             sensor=dict(thermal_left_path=rel("rectified_THERMAL_L", "npz"),
                                         event_left_path=rel("rectified_EVENT_L", "npz"),
                                         rgb_left_path=rel("rectified_crop_RGB_L", "jpg")),
                             annos={k: np.array(v) for k, v in ann.items()}))
        meta = dict(weather=weather, light=["Normal", "Low_Light"][s % 2], sequence_len=n_frames, calibration=calib)
        with open(os.path.join(d, "label.pkl"), "wb") as fh:
            pickle.dump(dict(meta=meta, info=info), fh)
    os.makedirs(os.path.join(root, "split"), exist_ok=True)
    for sp, ns in (("train", names[:-1]), ("val", names[-1:])):
        with open(os.path.join(root, "split", f"{sp}.txt"), "w") as fh:
            fh.write("\n".join(ns) + "\n")


# 9. Run experiments
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="DSERT-RoLL root (contains split/ and the weather folders)")
    ap.add_argument("--synthetic", action="store_true", help="use generated files in the real layout")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run to check the code paths")
    ap.add_argument("--inspect", action="store_true", help="print data diagnostics + overlays, then exit")
    ap.add_argument("--out", default="runs_vm")
    ap.add_argument("--dense", choices=["thermal", "rgb"], default="thermal")
    ap.add_argument("--align", choices=["homography", "resize"], default="homography")
    ap.add_argument("--weather", nargs="*", default=None, help="e.g. Fog Light_Rain")
    ap.add_argument("--light", nargs="*", default=None, help="e.g. Low_Light")
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--clip-len", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1, help="frames between clip frames")
    ap.add_argument("--frame-step", type=int, default=5, help="use every k-th frame as a clip end")
    ap.add_argument("--max-seq", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None, help="cap on training clips")
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--backbone", choices=["videomamba", "mamba_ref"], default="videomamba")
    ap.add_argument("--vm-path", default="~/VideoMamba")
    ap.add_argument("--vm-size", choices=["tiny", "small", "middle"], default="tiny")
    ap.add_argument("--vm-unfused", action="store_true", help="rms_norm/fused_add_norm off (testing only)")
    ap.add_argument("--ref-dim", type=int, default=96)
    ap.add_argument("--ref-depth", type=int, default=4)
    ap.add_argument("--mask-ratio", type=float, default=0.75)
    ap.add_argument("--mask-mode", choices=["tube", "frame"], default="tube")
    ap.add_argument("--pre-epochs", type=int, default=10)
    ap.add_argument("--ft-epochs", type=int, default=20)
    ap.add_argument("--pre-lr", type=float, default=5e-4)
    ap.add_argument("--ft-lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    args, _ = ap.parse_known_args()

    if args.smoke:
        args.synthetic = True
        args.height, args.width, args.clip_len, args.frame_step = 64, 96, 2, 2
        args.pre_epochs, args.ft_epochs, args.batch, args.workers = 1, 1, 4, 0
        args.fractions, args.ref_dim, args.ref_depth, args.max_train = [0.5, 1.0], 32, 2, 32
    if args.synthetic and args.root is None:
        args.root = os.path.join(tempfile.gettempdir(), "fake_dsert_roll")
    if args.root is None:
        raise SystemExit("pass --root <DSERT-RoLL folder> (or --synthetic)")
    if args.synthetic:
        make_fake_dataset(args.root, n_seq=4 if args.smoke else 6, n_frames=12 if args.smoke else 20)
        print(f"synthetic dataset in {args.root}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Cfg(args.height, args.width, args.clip_len)
    mk = lambda split: DSERTRoLL(args.root, split, cfg, args.dense, args.stride, args.frame_step, args.max_seq,
                                 args.weather, args.light, args.align)
    train_ds, val_ds = mk("train"), mk("val")
    if args.inspect:
        inspect(train_ds if len(train_ds) else val_ds, cfg, args.out)
        return
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(
            f"Cannot run the experiment: {len(train_ds)} train clips and {len(val_ds)} val clips found under "
            f"{args.root}.\nBoth need at least one downloaded sequence from split/train.txt and split/val.txt. "
            "Run download_dsert_subset.py (it takes validation sequences from val.txt too), then retry.")
    if len(train_ds.recs if hasattr(train_ds, "recs") else []) < 6 or len(val_ds.recs if hasattr(val_ds, "recs") else []) < 2:
        print("[warn] fewer than 6 train / 2 val sequences on disk: the numbers below will be mostly noise.")
    if args.max_train and len(train_ds) > args.max_train:
        train_ds = Subset(train_ds, np.linspace(0, len(train_ds) - 1, args.max_train).astype(int).tolist())
    if args.max_val and len(val_ds) > args.max_val:
        val_ds = Subset(val_ds, np.linspace(0, len(val_ds) - 1, args.max_val).astype(int).tolist())
    print(f"device {device} | train clips {len(train_ds)} | val clips {len(val_ds)} | backbone {args.backbone}")

    loader = lambda ds, shuffle, drop=False: DataLoader(ds, batch_size=args.batch, shuffle=shuffle, drop_last=drop,
                                                        collate_fn=collate, num_workers=args.workers,
                                                        persistent_workers=args.workers > 0)
    make_encoder = make_encoder_factory(args, cfg)
    os.makedirs(args.out, exist_ok=True)

    encoders = {"random_init": None, "random_init_long": None}
    for v in PRETRAIN_VARIANTS:
        print(f"pretraining: {v}")
        torch.manual_seed(args.seed)
        state, ae = pretrain(v, loader(train_ds, True, drop=True), args.pre_epochs, device, cfg, make_encoder,
                             args.mask_ratio, args.mask_mode, args.pre_lr)
        r_all, r_obj = eval_recon(ae, loader(val_ds, False), device, cfg, args.mask_ratio, args.mask_mode)
        print(f"  held-out reconstruction L1: all hidden pixels {r_all:.4f} | inside GT boxes {r_obj:.4f}")
        encoders[v] = state
        del ae

    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(train_ds), generator=g).tolist()          # nested label subsets
    rows = []
    for name, state in encoders.items():
        epochs = args.ft_epochs + (args.pre_epochs if name == "random_init_long" else 0)
        for frac in args.fractions:
            torch.manual_seed(args.seed)
            n = max(args.batch, int(frac * len(train_ds)))
            model = build_detector(make_encoder, cfg, state)
            secs = finetune(model, loader(Subset(train_ds, order[:n]), True), epochs, device, args.ft_lr)
            ap50, by = evaluate(model, loader(val_ds, False), device)
            rows.append((name, frac, ap50, secs, by))
            print(f"  {name:<18} frac {frac:<5} AP50 {ap50:.3f}  fine-tune {secs:.0f}s  by weather "
                  + " ".join(f"{k}:{v:.3f}" for k, v in by.items()))
            del model

    print("\nAP@0.5 vs. labeled-data fraction")
    print(f"{'variant':<19}" + "".join(f"{f:>9}" for f in args.fractions))
    for name in encoders:
        print(f"{name:<19}" + "".join(f"{[r[2] for r in rows if r[0] == name and r[1] == f][0]:>9.3f}"
                                      for f in args.fractions))
    print("\nA gain only counts if `weighted` beats BOTH random_init_long (same total compute) and "
          "weighted_shuffled (same loss shape, wrong locations). One seed: rerun with --seed to see the spread.")


if __name__ == "__main__":
    main()