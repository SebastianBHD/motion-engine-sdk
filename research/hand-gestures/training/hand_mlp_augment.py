"""Training-time geometric augmentation of static F = 92 vectors (Hand Gestures V1). VAL / TEST are never augmented.

The artifact stores R1 features only (no raw landmarks), but R1 keeps everything needed to recompute itself after
a horizontal mirror or a positive anisotropic image scaling, because each hand block holds the full wrist-relative
shape in palm-scale units plus the palm axis in image axes:

    P_i / s = l_x · o⊥ + l_y · o        (o⊥ = (−o_y, o_x); {o⊥, o} orthonormal; wrist = 0)

  MIRROR (image x → 1 − x): per hand l_x → −l_x, o_x → −o_x. Two hands: wrist x order reverses → slots swap;
    relWrist.y and logScaleRatio change sign, relWrist.x and relOrient (cos, sin) are unchanged. Equal wrist x
    (relWrist.x = 0, the TS tie-break keeps the order): no swap, relOrient sin changes sign.
  ASPECT (image x, y → sx·x, sy·y, sx, sy > 0): P' = diag(sx, sy) P; R1 recomputed from P' (palm scale ratio
    k = s'/s, axis, local shape); pair block rebuilt from the scale ratio r = exp(logScaleRatio). Positive scaling
    never changes the wrist x order. A hand whose transformed palm axis fails the shared validity rule
    (|axis| < 0.25 · s') would be invalid in the production path → that row keeps its ORIGINAL features.

This re-derives the R1 equations for augmentation only (the dataset itself comes from the TypeScript production
path). It is held to the production implementation by tests/fixtures/hand-r1-features-v1/augmentation-parity.json (features
recomputed by TypeScript after mirrorCanonicalHand2DFrame / scaleCanonicalHand2DFrame) in test_hand_mlp.py.
"""
import math

import torch

from hand_mlp_contract import MASK_A, MASK_B, MASK_PAIR, PAIR, SLOT_A, SLOT_B

MIN_LONG_AXIS_RATIO = 0.25                 # HAND_2D.MIN_LONG_AXIS_RATIO (src/perception/canonical/canonicalHand2D.ts)
MCP_LOCAL = (4, 8, 12, 16)                  # indexMcp, middleMcp, ringMcp, pinkyMcp among the 20 non-wrist joints
MIDDLE_MCP_LOCAL = 8

AUGMENTATION_PRESETS = {
    "none": {"mirror_p": 0.0, "log_aspect_max": 0.0},
    # Conservative TEMPORARY range (runtime aspect not yet calibrated, see research/hand-gestures/docs/hand-gestures-v1-design.md §10):
    # one image axis scaled by exp(U(−0.15, 0.15)) ≈ ×0.86 … ×1.16.
    "conservative": {"mirror_p": 0.5, "log_aspect_max": 0.15},
}


def _hand(F, off):
    L = F[:, off:off + 40].reshape(-1, 20, 2)
    o = F[:, off + 40:off + 42]
    return L, o


def _points(L, o):
    ox, oy = o[:, None, 0], o[:, None, 1]
    lx, ly = L[..., 0], L[..., 1]
    return torch.stack((lx * -oy + ly * ox, lx * ox + ly * oy), dim=-1)          # [B, 20, 2] in palm-scale units


def _r1(P):
    """R1 of wrist-relative points → (local [B,20,2], orientation [B,2], palm-scale ratio [B], valid [B])."""
    s = torch.linalg.vector_norm(P[:, list(MCP_LOCAL)], dim=-1).mean(dim=1)
    axis = P[:, MIDDLE_MCP_LOCAL]
    alen = torch.linalg.vector_norm(axis, dim=-1)
    valid = (s > 0) & (alen >= MIN_LONG_AXIS_RATIO * s)
    safe_alen = torch.where(valid, alen, torch.ones_like(alen))
    safe_s = torch.where(valid, s, torch.ones_like(s))
    o = axis / safe_alen[:, None]
    perp = torch.stack((-o[:, 1], o[:, 0]), dim=-1)
    L = torch.stack(((P * perp[:, None]).sum(-1), (P * o[:, None]).sum(-1)), dim=-1) / safe_s[:, None, None]
    return L, o, s, valid


def _write_hand(F, off, L, o):
    F[:, off:off + 40] = L.reshape(-1, 40)
    F[:, off + 40:off + 42] = o


def mirror_features(F, apply):
    """Exact mirror of F rows where `apply` (bool [B]) is true. Returns a new tensor."""
    out = F.clone()
    a = apply.to(F.dtype)[:, None]
    flip = torch.ones(43, dtype=F.dtype, device=F.device)
    flip[0:40:2] = -1.0
    flip[40] = -1.0
    flip[42] = 1.0
    for off in (SLOT_A, SLOT_B):
        block = F[:, off:off + 43]
        out[:, off:off + 43] = block * (a * flip + (1 - a))
    pair = (F[:, MASK_PAIR] == 1) & apply
    tie = pair & (F[:, PAIR] == 0)
    swap = pair & ~tie
    if swap.any():
        a_block = out[swap, SLOT_A:SLOT_A + 43].clone()
        out[swap, SLOT_A:SLOT_A + 43] = out[swap, SLOT_B:SLOT_B + 43]
        out[swap, SLOT_B:SLOT_B + 43] = a_block
        out[swap, PAIR + 1] = -F[swap, PAIR + 1]     # relWrist.y
        out[swap, PAIR + 2] = -F[swap, PAIR + 2]     # logScaleRatio
    if tie.any():
        out[tie, PAIR + 4] = -F[tie, PAIR + 4]       # relOrient sin
    return out


def scale_features(F, sx, sy):
    """Recompute R1 after image scaling diag(sx, sy) (float tensors [B], > 0). Invalid results keep the original row."""
    out = F.clone()
    S = torch.stack((sx, sy), dim=-1).to(F.dtype)[:, None, :]
    LA, oA = _hand(F, SLOT_A)
    LB, oB = _hand(F, SLOT_B)
    LA2, oA2, kA, vA = _r1(_points(LA, oA) * S)
    LB2, oB2, kB, vB = _r1(_points(LB, oB) * S)
    hasA = F[:, MASK_A] == 1
    hasB = F[:, MASK_B] == 1
    ok = (~hasA | vA) & (~hasB | vB)
    _write_hand(out, SLOT_A, torch.where((hasA & ok)[:, None, None], LA2, LA), torch.where((hasA & ok)[:, None], oA2, oA))
    _write_hand(out, SLOT_B, torch.where((hasB & ok)[:, None, None], LB2, LB), torch.where((hasB & ok)[:, None], oB2, oB))
    pair = (F[:, MASK_PAIR] == 1) & ok
    if pair.any():
        r = torch.exp(F[:, PAIR + 2])
        D = F[:, PAIR:PAIR + 2] * ((1 + r) / 2)[:, None] * S[:, 0, :]      # wrist offset in units of s_A, scaled
        sbar = (kA + kB * r) / 2
        rel = D / sbar[:, None]
        ls = torch.log(kB * r / kA)
        cos = (oA2 * oB2).sum(-1)
        sin = oA2[:, 0] * oB2[:, 1] - oA2[:, 1] * oB2[:, 0]
        new = torch.cat((rel, ls[:, None], cos[:, None], sin[:, None]), dim=1)
        out[:, PAIR:PAIR + 5] = torch.where(pair[:, None], new, out[:, PAIR:PAIR + 5])
    return out


def augment_batch(F, preset, generator):
    """Random training-time augmentation (mirror with probability mirror_p, then one image axis scaled by
    exp(U(−m, m)) with m = log_aspect_max). `generator` is a torch.Generator on F's device."""
    if preset["mirror_p"] <= 0 and preset["log_aspect_max"] <= 0:
        return F
    out = F
    n = F.shape[0]
    if preset["mirror_p"] > 0:
        flip = torch.rand(n, generator=generator, device=F.device) < preset["mirror_p"]
        out = mirror_features(out, flip)
    m = preset["log_aspect_max"]
    if m > 0:
        u = (torch.rand(n, generator=generator, device=F.device) * 2 - 1) * m
        ones = torch.ones(n, device=F.device, dtype=F.dtype)
        out = scale_features(out, ones, torch.exp(u).to(F.dtype))
    return out


def describe(preset):
    m = preset["log_aspect_max"]
    return {**preset, "aspect_factor_range": [math.exp(-m), math.exp(m)]}
