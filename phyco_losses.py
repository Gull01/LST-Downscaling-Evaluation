"""
PhyCo-LST — Phase 3: loss functions.

  L_MODIS    radiance-consistent aggregation onto whole MODIS footprints, QC-weighted Huber
  L_Landsat  100 m bridge label, uncertainty-weighted (teacher: direct; student: via A_100)
  L_bridge   student A_100[T_S] vs. frozen teacher-ensemble mean, weighted by 1/(σ_T² + σ_0²)
  L_PDE      steady advection–diffusion–reaction residual; ∇T and ∇²T by torch.autograd.grad
  L_con      symmetric InfoNCE between optical and SAR tokens, spatial neighbours (any date)
             removed from the negatives
  L_cons     cloud-transplant consistency, stop-gradient on the clear-sky prediction
  R_Q        weak prior tying the evaporative fraction EF to NDVI
  GradBalancer  adaptive loss weights from gradient statistics (Wang, Teng & Perdikaris 2021)

Residual (per unit heat capacity divided by H_ref, so every term is in K):
  r = -ℓ² ∇²T + τ u·∇T + (H/H_ref)(T - T_a) - Q/H_ref ,   L_PDE = mean (r/ΔT)²
with  K = H_ref ℓ² (effective lateral conductance), Γ = H_ref τ (advected heat capacity),
      H = (a + b|u|)·exp(0.3 tanh s(x)),  Q = (1-α) S↓ (1-f_G)(1-EF(x)).
"""
import math

import torch
import torch.nn.functional as F

T0 = 300.0   # scaling for T^4 (keeps float32 well-conditioned)


# =============================================================== aggregation operators
def modis_aggregate(T10, emis10, idx, K):
    """A_J[T] = (Σ ε T⁴ / Σ ε)^(1/4) over the 10 m pixels of each MODIS target.
    T10, emis10 [B,H,W]; idx [B,H,W] long in [0,K) or -1. Returns agg [B,K], n_pix [B,K]."""
    B = T10.shape[0]
    bucket = torch.where(idx >= 0, idx, torch.full_like(idx, K))
    bucket = bucket + (torch.arange(B, device=idx.device) * (K + 1)).view(B, 1, 1)
    rad = emis10 * (T10 / T0) ** 4
    num = torch.zeros(B * (K + 1), device=T10.device, dtype=T10.dtype).scatter_add(0, bucket.flatten(), rad.flatten())
    den = torch.zeros_like(num).scatter_add(0, bucket.flatten(), emis10.flatten())
    cnt = torch.zeros_like(num).scatter_add(0, bucket.flatten(), torch.ones_like(rad).flatten())
    num, den, cnt = (t.view(B, K + 1)[:, :K] for t in (num, den, cnt))
    agg = T0 * (num / den.clamp_min(1e-6)).clamp_min(1e-12) ** 0.25
    return agg, cnt


def agg_100(T10, emis10, f=10):
    """A_100[T]: radiance-consistent aggregate of the 10 m field onto 100 m cells."""
    num = F.avg_pool2d((emis10 * (T10 / T0) ** 4).unsqueeze(1), f)
    den = F.avg_pool2d(emis10.unsqueeze(1), f)
    return (T0 * (num / den.clamp_min(1e-6)).clamp_min(1e-12) ** 0.25).squeeze(1)


def _zero(ref):
    return ref.sum() * 0.0


def modis_loss(agg, target, q, mask, delta=1.0):
    w = q * mask.float()
    if w.sum() <= 0:
        return _zero(agg)
    return (F.huber_loss(agg, target, reduction="none", delta=delta) * w).sum() / w.sum()


def landsat_loss(pred100, lst, unc, valid, floor=0.5):
    v = valid.float()
    if v.sum() <= 0:
        return _zero(pred100)
    return (((pred100 - lst) ** 2 / (unc ** 2 + floor ** 2)) * v).sum() / v.sum()


def bridge_loss(pred100, mu, sigma, has_teacher, sigma0=0.5):
    m = has_teacher.float().view(-1, 1, 1).expand_as(pred100)
    if m.sum() <= 0:
        return _zero(pred100)
    return (((pred100 - mu.detach()) ** 2 / (sigma.detach() ** 2 + sigma0 ** 2)) * m).sum() / m.sum()


def consistency_loss(T_tilde, T_ref, clear):
    m = clear.float()
    if m.sum() <= 0:
        return _zero(T_tilde)
    return (((T_tilde - T_ref.detach()) ** 2) * m).sum() / m.sum()


def ef_prior_loss(EF, ndvi):
    """Weak vegetation prior on the evaporative fraction: rises with NDVI over land; open water
    (NDVI < 0) evaporates near potential (EF ~ 0.9) rather than behaving like bare soil."""
    prior = 0.8 * ((ndvi - 0.1) / 0.6).clamp(0, 1)
    prior = torch.where(ndvi < 0.0, torch.full_like(prior, 0.9), prior)
    return ((EF - prior) ** 2).mean()


# =============================================================== physics
def collocation(B, N, extent, margin, device):
    """Stratified (jittered-grid) collocation points in metres, shape [B,N,2], requires grad."""
    n = int(math.ceil(math.sqrt(N)))
    g = torch.arange(n, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    base = torch.stack([gx.flatten(), gy.flatten()], -1)[None].expand(B, -1, -1)
    pts = (base + torch.rand(B, n * n, 2, device=device)) / n
    pts = pts[:, torch.randperm(n * n, device=device)[:N]]
    x = margin + pts * (extent - 2 * margin) - extent / 2
    return x.requires_grad_(True)


def pde_residual(query_fn, x, pp, H_ref, delta_T):
    """query_fn(x) -> dict with T, H, Q, Ta, u, v ([B,N]); pp: ell, tau (scalars).
    Returns normalised residual r/ΔT [B,N], the query output, and (∇T, ∇²T)."""
    out = query_fn(x)
    T = out["T"]
    g = torch.autograd.grad(T.sum(), x, create_graph=True)[0]                # [B,N,2]  K/m
    Txx = torch.autograd.grad(g[..., 0].sum(), x, create_graph=True)[0][..., 0]
    Tyy = torch.autograd.grad(g[..., 1].sum(), x, create_graph=True)[0][..., 1]
    lap = Txx + Tyy                                                         # K/m²
    adv = out["u"] * g[..., 0] + out["v"] * g[..., 1]                       # K/m · m/s
    r = (-(pp["ell"] ** 2) * lap + pp["tau"] * adv
         + (out["H"] / H_ref) * (T - out["Ta"]) - out["Q"] / H_ref)
    return r / delta_T, out, (g, lap)


def pde_loss(model, enc, n_points, laplace=False):
    """laplace=True: the pure-diffusion ablation (H = Q = τ = 0, i.e. ∇²T = 0). Its mixing length is
    FIXED at 100 m: with a learnable ℓ the network would shrink ℓ and satisfy ∇²T = 0 trivially."""
    cfg = model.cfg
    B = enc["ctx"].shape[0]
    x = collocation(B, n_points, cfg.extent, margin=2 * cfg.query_res, device=enc["ctx"].device)
    pp = model.phys_params()
    qf = lambda z: model.query(enc, z)
    if laplace:
        pp = dict(pp, tau=pp["tau"] * 0.0, ell=torch.tensor(100.0, device=enc["ctx"].device))
        def qf(z):
            o = model.query(enc, z)
            return {**o, "H": o["H"] * 0.0, "Q": o["Q"] * 0.0}
    r, out, _ = pde_residual(qf, x, pp, cfg.H_ref, cfg.delta_T)
    return (r ** 2).mean(), out


# =============================================================== contrastive
def token_positions(meta, h, w, patch, res, device):
    """Global token-centre coordinates [B, h*w, 2] in metres (east, south) from tile row/col."""
    i, j = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    out = []
    for m in meta:
        east = (m["col"] + (j.flatten() + 0.5) * patch) * res + float(m.get("offset", 0.0))   # cities apart
        south = (m["row"] + (i.flatten() + 0.5) * patch) * res
        out.append(torch.stack([east, south], -1).float())
    return torch.stack(out)


def info_nce(uo, us, keep, pos, tau=0.07, exclude_m=500.0, max_tokens=1024):
    """Symmetric token-level InfoNCE. uo, us [B,N,d] unit vectors; keep [B,N] bool;
    pos [B,N,2] global metres. Tokens of other tiles/dates within exclude_m of the anchor are
    dropped from the negatives (they show the same ground: false negatives)."""
    sel = keep.flatten().nonzero().squeeze(1)
    if sel.numel() < 2:
        return _zero(uo)
    if sel.numel() > max_tokens:
        sel = sel[torch.randperm(sel.numel(), device=sel.device)[:max_tokens]]
    a = uo.reshape(-1, uo.shape[-1])[sel]
    b = us.reshape(-1, us.shape[-1])[sel]
    p = pos.reshape(-1, 2)[sel]
    logits = a @ b.t() / tau
    near = torch.cdist(p, p) < exclude_m
    near.fill_diagonal_(False)
    logits = logits.masked_fill(near, float("-inf"))
    tgt = torch.arange(len(sel), device=a.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


# =============================================================== adaptive weighting
class GradBalancer:
    """λ_k ← (1-α) λ_k + α · mean|∇_θ L_anchor| / mean|∇_θ L_k|, every `every` steps,
    on a shared parameter subset (the temperature decoder). Anchor = the MODIS data loss."""
    def __init__(self, names, anchor="modis", alpha=0.1, every=25, bounds=(1e-2, 1e2)):
        self.lam = {n: 1.0 for n in names}
        self.anchor, self.alpha, self.every, self.bounds = anchor, alpha, every, bounds

    def _gmean(self, loss, params):
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs = [g.abs().mean() for g in gs if g is not None]
        return torch.stack(gs).mean() if gs else None

    def update(self, step, losses, params):
        if step % self.every or self.anchor not in losses or not losses[self.anchor].requires_grad:
            return self.lam
        ga = self._gmean(losses[self.anchor], params)
        if ga is None or ga <= 0:
            return self.lam
        for n in self.lam:
            if n in losses and losses[n].requires_grad:
                gk = self._gmean(losses[n], params)
                if gk is not None and gk > 0:
                    new = float((ga / gk).clamp(*self.bounds))
                    self.lam[n] = (1 - self.alpha) * self.lam[n] + self.alpha * new
        return self.lam
