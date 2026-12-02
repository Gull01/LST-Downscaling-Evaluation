"""
PhyCo-LST — Phase 3: model architecture.

    S2 (10 bands) ──► Optical GFM (Prithvi-EO-2.0 via TerraTorch, LoRA) ──► z_o ─┐
                                                                               ├─► gated fusion ─► ctx tokens (160 m)
    S1 (VV,VH,XPR,MS) + DEM ──► SAR ViT (trained from scratch) ──► z_s ────────┘    (cloud-fraction gate,
                                                                                     transformer layers)
    all 10 m inputs ──► detail CNN (10 m for the student, 100 m for the teacher) ──► det features
    query point x ──► C∞ interpolation of ctx / det / physical fields at x ──► MLP ──► T(x) = T_MODIS(x) + ΔT·o(x)
    (T_MODIS = day-of harmonised MODIS, smoothed, ERA5-skin gap-filled: residual downscaling)
                                                    └► physics heads (low capacity, observables only): H(x), EF(x)

Design points that matter for the paper
* Continuous (implicit) decoder: T is a function of the continuous coordinate x, so spatial
  derivatives come from torch.autograd.grad.
* C∞ feature interpolation (truncated, normalised Gaussian kernel). Bilinear interpolation /
  grid_sample is piecewise linear in x, so its Laplacian is zero almost everywhere and the PDE
  loss would see no diffusion at all; it also lacks double-backward support w.r.t. the grid.
  The same separable kernel is used for point queries and for dense grids, so both paths
  evaluate the identical function.
* Identifiability of the physics: the source/sink terms are NOT free per-pixel outputs.
  EF(x) (evaporative fraction) and the exchange-coefficient modulation are tiny MLPs of
  observables only (NDVI, albedo, SAR moisture/structure), disjoint from the high-capacity
  temperature decoder, and H follows a wind function H = (a + b|u|)·exp(0.3·tanh(s(x))).
  The PDE therefore cannot be satisfied by re-labelling its residual as a source.
* Teacher (stage="teacher") and student (stage="student") share this class; the teacher
  queries a 100 m grid with 10x average-pooled detail inputs, the student a 10 m grid.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
# Prithvi-EO-2.0 expects HLS B02..B07 = Blue, Green, Red, NIR-narrow, SWIR1, SWIR2 (DN = refl x 1e4)
PRITHVI_BANDS = ["B2", "B3", "B4", "B8A", "B11", "B12"]
PRITHVI_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
# channel order of the physical-field stack interpolated at query points
PHYS = ["albedo", "ndvi", "emis", "t2m", "u10", "v10", "ssrd", "skt", "tmod", "tmod_valid", "VV", "VH", "XPR", "MS"]


@dataclass
class ModelCfg:
    stage: str = "student"                 # "teacher" (100 m queries) | "student" (10 m queries)
    backbone: str = "prithvi_eo_v2_300"    # TerraTorch name | "timm:<name>" | "simple"
    finetune: str = "lora"                 # "lora" | "frozen" | "full"
    lora_rank: int = 8
    patch: int = 16
    tile: int = 400
    fine_res: float = 10.0
    coarse_res: float = 100.0
    simple_dim: int = 192                  # backbone="simple" only (tests / no GFM)
    simple_depth: int = 4
    d_sar: int = 256
    sar_depth: int = 4
    d_fuse: int = 256
    fuse_layers: int = 2
    heads: int = 8
    d_ctx: int = 128
    d_det: int = 64
    d_hidden: int = 256
    dec_layers: int = 4
    n_fourier: int = 4
    d_proj: int = 128
    sigma_interp: float = 0.5              # Gaussian kernel width in node spacings
    delta_T: float = 10.0                  # K, output scale of the decoder
    H_ref: float = 30.0                    # W m-2 K-1, residual normalisation
    ell_bounds: tuple = (30.0, 500.0)      # m, effective lateral mixing length (>= 3 S2 pixels: below that
                                           # the diffusion term vanishes on the 10 m grid and the PDE degenerates
                                           # to a pointwise balance; pilot run: l stayed at its 5 m init)
    tau_max: float = 600.0                 # s, advective time scale
    fG_max: float = 0.5                    # max ground-heat fraction of net shortwave
    dense_chunks: int = 1                  # >1: gradient-checkpointed dense decoding (memory)

    @property
    def query_res(self):
        return self.coarse_res if self.stage == "teacher" else self.fine_res

    @property
    def extent(self):
        return self.tile * self.fine_res


# =============================================================== C∞ interpolation
def axis_weights(u, n, K=6, sigma=0.5):
    """Normalised Gaussian weights of the K nearest nodes along one axis.
    u: continuous node index (any shape). Returns idx (long) and w, shape u.shape + (K,)."""
    base = torch.floor(u).detach() - (K // 2 - 1)
    idx = base.unsqueeze(-1) + torch.arange(K, device=u.device, dtype=u.dtype)
    w = torch.exp(-0.5 * ((u.unsqueeze(-1) - idx) / sigma) ** 2)
    w = w * ((idx >= 0) & (idx <= n - 1)).to(w.dtype)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    return idx.clamp(0, n - 1).long(), w


def to_index(x, spacing, extent):
    """Metric coords relative to the tile centre (east, north) -> continuous (row, col) node index."""
    col = (x[..., 0] + extent / 2) / spacing - 0.5
    row = (extent / 2 - x[..., 1]) / spacing - 0.5
    return row, col


def interp_points(fmap, x, spacing, extent, sigma=0.5, K=6):
    """fmap [B,C,H,W], x [B,N,2] metres -> [B,N,C]; differentiable to any order in x."""
    B, C, H, W = fmap.shape
    row, col = to_index(x, spacing, extent)
    iy, wy = axis_weights(row, H, K, sigma)
    ix, wx = axis_weights(col, W, K, sigma)
    lin = (iy.unsqueeze(-1) * W + ix.unsqueeze(-2)).reshape(B, 1, -1)          # [B,1,N*K*K]
    vals = torch.gather(fmap.reshape(B, C, H * W), 2, lin.expand(B, C, lin.shape[-1]))
    vals = vals.reshape(B, C, x.shape[1], K, K)
    w = (wy.unsqueeze(-1) * wx.unsqueeze(-2)).unsqueeze(1)                     # [B,1,N,K,K]
    return (vals * w).sum((-1, -2)).transpose(1, 2)


def dense_matrix(n_query, q_spacing, n_nodes, spacing, extent, device, sigma=0.5, K=6):
    """Row-stochastic [n_query, n_nodes] matrix: the same kernel evaluated at query-grid centres."""
    centres = (torch.arange(n_query, device=device, dtype=torch.float32) + 0.5) * q_spacing - extent / 2
    u = (centres + extent / 2) / spacing - 0.5
    idx, w = axis_weights(u, n_nodes, K, sigma)
    return torch.zeros(n_query, n_nodes, device=device).scatter_add_(1, idx, w)


def interp_dense(fmap, n_query, q_spacing, spacing, extent, sigma=0.5):
    """fmap [B,C,H,W] -> [B,C,n_query,n_query] at the query-grid pixel centres."""
    B, C, H, W = fmap.shape
    # Row index (from north) and column index (from west) obey the same formula, so one
    # builder serves both axes.
    My = dense_matrix(n_query, q_spacing, H, spacing, extent, fmap.device, sigma)
    Mx = dense_matrix(n_query, q_spacing, W, spacing, extent, fmap.device, sigma)
    return torch.einsum("yi,bcij,xj->bcyx", My, fmap, Mx)


# =============================================================== transformer pieces
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


def sincos_2d(h, w, d, device):
    assert d % 4 == 0
    gy, gx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(d // 4, device=device, dtype=torch.float32) / (d // 4)))
    out = [f(g.flatten()[:, None] * omega[None]) for g in (gy, gx) for f in (torch.sin, torch.cos)]
    return torch.cat(out, 1)[None]


class SimpleViT(nn.Module):
    """Plain ViT with dynamic 2-D sin-cos positions; SAR encoder and no-GFM fallback."""
    def __init__(self, in_ch, d, depth, heads, patch):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, d, patch, patch)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.dim = d

    def forward(self, x):
        t = self.embed(x)
        B, D, h, w = t.shape
        t = t.flatten(2).transpose(1, 2) + sincos_2d(h, w, D, x.device)
        for b in self.blocks:
            t = b(t)
        return self.norm(t).transpose(1, 2).reshape(B, D, h, w)


# =============================================================== LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def apply_lora(module, r=8, targets=("qkv", "proj")):
    """Wrap attention projections (Linear layers named qkv / proj) with LoRA adapters."""
    n = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r))
            n += 1
        else:
            n += apply_lora(child, r, targets)
    return n


# =============================================================== optical GFM adapter
class OpticalBackbone(nn.Module):
    def __init__(self, cfg: ModelCfg, opt_mu, opt_sd):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("opt_mu", torch.as_tensor(opt_mu, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("opt_sd", torch.as_tensor(opt_sd, dtype=torch.float32).view(1, -1, 1, 1))
        name = cfg.backbone
        if name.startswith("prithvi"):
            from terratorch.registry import BACKBONE_REGISTRY
            try:
                self.net = BACKBONE_REGISTRY.build(name, pretrained=True, num_frames=1, img_size=cfg.tile)
            except TypeError:
                self.net = BACKBONE_REGISTRY.build(name, pretrained=True, num_frames=1)
            self.kind = "prithvi"
            self.register_buffer("band_idx", torch.tensor([S2_BANDS.index(b) for b in PRITHVI_BANDS]))
            self.register_buffer("p_mean", torch.tensor(PRITHVI_MEAN).view(1, -1, 1, 1))
            self.register_buffer("p_std", torch.tensor(PRITHVI_STD).view(1, -1, 1, 1))
        elif name.startswith("timm:"):
            import timm
            self.net = timm.create_model(name[5:], pretrained=True, in_chans=len(S2_BANDS),
                                         num_classes=0, dynamic_img_size=True)
            self.kind = "timm"
        elif name == "simple":
            self.net = SimpleViT(len(S2_BANDS), cfg.simple_dim, cfg.simple_depth, cfg.heads, cfg.patch)
            self.kind = "simple"
        else:
            raise ValueError(f"unknown backbone {name}")
        with torch.no_grad():
            self.dim = self._tokens(torch.zeros(1, len(S2_BANDS), cfg.tile, cfg.tile),
                                    torch.ones(1, 1, cfg.tile, cfg.tile)).shape[1]

        if cfg.finetune in ("lora", "frozen"):
            for p in self.net.parameters():
                p.requires_grad_(False)
        if cfg.finetune == "lora":
            n = apply_lora(self.net, cfg.lora_rank)
            assert n > 0, "no attention projections found for LoRA"

    def _grid(self, tok, h, w):
        if tok.dim() == 4:
            return tok
        if tok.shape[1] > h * w:                       # drop class / register tokens
            tok = tok[:, tok.shape[1] - h * w:]
        return tok.transpose(1, 2).reshape(tok.shape[0], -1, h, w)

    def _tokens(self, opt, clear):
        h = w = opt.shape[-1] // self.cfg.patch
        if self.kind == "prithvi":
            refl = opt[:, self.band_idx] * self.opt_sd[:, self.band_idx] + self.opt_mu[:, self.band_idx]
            x = ((refl * 1e4 - self.p_mean) / self.p_std) * clear      # missing -> Prithvi mean
            out = self.net(x)
            tok = out[-1] if isinstance(out, (list, tuple)) else out
        elif self.kind == "timm":
            tok = self.net.forward_features(opt * clear)
        else:
            tok = self.net(opt * clear)
        return self._grid(tok, h, w)

    def forward(self, opt, clear):
        return self._tokens(opt, clear)


# =============================================================== fusion, detail, decoder
class GatedFusion(nn.Module):
    """z_j = (1 - c_j) P_o(z^o_j) + c_j P_{s->o}(z^s_j) + e(c_j) + e(Δt), then transformer layers.
    The contrastive head acts on P_o(z^o) and P_{s->o}(z^s), i.e. exactly where the gate mixes."""
    def __init__(self, d_o, d_s, cfg: ModelCfg):
        super().__init__()
        d = cfg.d_fuse
        self.po, self.ps2o = nn.Linear(d_o, d), nn.Linear(d_s, d)
        self.cloud_emb, self.dt_emb = nn.Linear(1, d), nn.Linear(2, d)
        self.blocks = nn.ModuleList([Block(d, cfg.heads) for _ in range(cfg.fuse_layers)])
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, cfg.d_proj))

    def forward(self, zo, zs, cloud, dt):
        B, _, h, w = zo.shape
        flat = lambda g: g.flatten(2).transpose(1, 2)
        a, b, c = self.po(flat(zo)), self.ps2o(flat(zs)), flat(cloud)
        z = (1 - c) * a + c * b + self.cloud_emb(c) + self.dt_emb(dt)[:, None]
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z).transpose(1, 2).reshape(B, -1, h, w)
        uo = F.normalize(self.proj(a), dim=-1)
        us = F.normalize(self.proj(b), dim=-1)
        return z, uo, us


class DetailNet(nn.Module):
    def __init__(self, in_ch, d):
        super().__init__()
        layers, c = [], in_ch
        for dil in (1, 2, 4, 1):
            layers += [nn.Conv2d(c, d, 3, padding=dil, dilation=dil), nn.GroupNorm(8, d), nn.SiLU()]
            c = d
        self.net = nn.Sequential(*layers, nn.Conv2d(d, d, 1))

    def forward(self, x):
        return self.net(x)


def small_mlp(i, o, h=16):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class PhyCoLST(nn.Module):
    def __init__(self, cfg: ModelCfg, stats):
        super().__init__()
        self.cfg = cfg
        mu = [stats[b]["mean"] for b in S2_BANDS]
        sd = [stats[b]["std"] for b in S2_BANDS]
        self.optical = OpticalBackbone(cfg, mu, sd)
        self.sar = SimpleViT(4 + 2, cfg.d_sar, cfg.sar_depth, cfg.heads, cfg.patch)
        self.sar_dt = nn.Linear(1, cfg.d_sar)
        self.fusion = GatedFusion(self.optical.dim, cfg.d_sar, cfg)
        self.to_ctx = nn.Conv2d(cfg.d_fuse, cfg.d_ctx, 1)
        self.detail = DetailNet(10 + 1 + 4 + 2 + 3 + 2, cfg.d_det)
        d_in = cfg.d_ctx + cfg.d_det + 4 * cfg.n_fourier
        layers, c = [], d_in
        for _ in range(cfg.dec_layers):
            layers += [nn.Linear(c, cfg.d_hidden), nn.SiLU()]     # smooth activations: ∇² must exist
            c = cfg.d_hidden
        self.decoder = nn.Sequential(*layers, nn.Linear(c, 1))
        # ---- physics heads: low capacity, observables only (identifiability)
        self.ef_head = small_mlp(4, 1)                 # [ndvi, albedo, XPR, MS] -> evaporative fraction
        self.h_head = small_mlp(4, 1)                  # [VV, VH, ndvi, albedo]  -> log-modulation of H
        self.h_a = nn.Parameter(torch.tensor(0.0))     # H = (a + b|u|)·exp(0.3·tanh(s)), a∈[3,15], b∈[1,6]
        self.h_b = nn.Parameter(torch.tensor(0.0))
        self.raw_ell = nn.Parameter(torch.tensor(0.0))      # l starts at the geometric centre (~122 m)
        self.raw_tau = nn.Parameter(torch.tensor(-2.0))
        self.raw_fG = nn.Parameter(torch.tensor(-0.5))

    # ---------------------------------------------------------- scalar physical parameters
    PHYS_SCALARS = ("raw_ell", "raw_tau", "raw_fG", "h_a", "h_b")
    PHYS_HEADS = ("ef_head.", "h_head.")

    def param_groups(self):
        """(network, physics heads, physical scalars) trainable parameters. The scalars live in a
        bounded reparameterisation where one unit moves l by a factor ~2: at the network learning rate
        Adam moves them ~1e-4 per step, i.e. they never leave their initial value (pilot run)."""
        net, heads, scal = [], [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (scal if n in self.PHYS_SCALARS else heads if n.startswith(self.PHYS_HEADS) else net).append((n, p))
        return net, heads, scal

    def phys_params(self):
        lo, hi = self.cfg.ell_bounds
        return dict(ell=lo * (hi / lo) ** torch.sigmoid(self.raw_ell),
                    tau=self.cfg.tau_max * torch.sigmoid(self.raw_tau),
                    fG=self.cfg.fG_max * torch.sigmoid(self.raw_fG),
                    H_a=3 + 12 * torch.sigmoid(self.h_a), H_b=1 + 5 * torch.sigmoid(self.h_b))

    # ---------------------------------------------------------- encoder
    def encode(self, batch, clear_key="opt_clear"):
        cfg = self.cfg
        clear = batch[clear_key].float().unsqueeze(1)
        opt = batch["opt"] * clear
        zo = self.optical(opt, clear)
        sar_in = torch.cat([batch["sar"], batch["static"]], 1)
        zs = self.sar(sar_in)
        dt = torch.stack([batch["s1_dt"].abs() / 3.0, batch["s2_dt"].abs() / 5.0], -1).float()
        zs = zs + self.sar_dt(dt[:, :1])[..., None, None]
        cloud = 1 - F.avg_pool2d(clear, cfg.patch)
        fused, uo, us = self.fusion(zo, zs, cloud, dt)
        ctx = self.to_ctx(fused)

        # optical-derived fields: current value only where the optical mask in use is clear,
        # clear-sky composite elsewhere (no optical leakage under cloud / transplant / attribution)
        ok = clear > 0.5
        fld = {k: (torch.where(ok, batch[k], batch[k + "_fill"]) if k + "_fill" in batch else batch[k])
               for k in ("albedo", "ndvi", "emis")}
        coarse = (batch["tmod"] - batch["era5"][:, :1]) / cfg.delta_T          # day-of MODIS anomaly vs air
        det_in = torch.cat([opt, clear, batch["sar"], batch["static"],
                            fld["albedo"], fld["ndvi"], fld["emis"], coarse, batch["tmod_valid"]], 1)
        phys = torch.cat([fld["albedo"], fld["ndvi"], fld["emis"], batch["era5"],
                          batch["tmod"], batch["tmod_valid"], batch["sar"]], 1)
        if cfg.stage == "teacher":
            f = int(cfg.coarse_res // cfg.fine_res)
            det_in, phys = F.avg_pool2d(det_in, f), F.avg_pool2d(phys, f)
        sar_ok = F.avg_pool2d(batch["sar_valid"].float().unsqueeze(1), cfg.patch)
        return dict(ctx=ctx, det=self.detail(det_in), phys=phys, uo=uo, us=us,
                    cloud_tok=cloud, sar_tok=sar_ok)

    # ---------------------------------------------------------- decoder
    def _fourier(self, x, spacing):
        cfg = self.cfg
        row, col = to_index(x, spacing, cfg.extent)
        k = 2 * math.pi * torch.arange(1, cfg.n_fourier + 1, device=x.device, dtype=x.dtype)
        a = torch.cat([row.unsqueeze(-1) * k, col.unsqueeze(-1) * k], -1)
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

    def _heads(self, ctx_x, det_x, phys_x, four):
        P = {n: phys_x[..., i] for i, n in enumerate(PHYS)}
        o = self.decoder(torch.cat([ctx_x, det_x, four], -1)).squeeze(-1)
        T = P["tmod"] + self.cfg.delta_T * o        # residual downscaling of the day-of coarse LST
        pp = self.phys_params()
        ef = torch.sigmoid(self.ef_head(torch.stack([P["ndvi"], P["albedo"], P["XPR"], P["MS"]], -1)).squeeze(-1))
        s = self.h_head(torch.stack([P["VV"], P["VH"], P["ndvi"], P["albedo"]], -1)).squeeze(-1)
        wind = torch.sqrt(P["u10"] ** 2 + P["v10"] ** 2 + 1e-6)
        H = (pp["H_a"] + pp["H_b"] * wind) * torch.exp(0.3 * torch.tanh(s))
        Q = (1 - P["albedo"]).clamp(0, 1) * P["ssrd"].clamp_min(0) * (1 - pp["fG"]) * (1 - ef)
        return dict(T=T, EF=ef, H=H, Q=Q, Ta=P["t2m"], u=P["u10"], v=P["v10"])

    def query(self, enc, x):
        """Point queries x [B,N,2] (metres from tile centre) -> dict of [B,N] tensors."""
        cfg = self.cfg
        ctx_x = interp_points(enc["ctx"], x, cfg.patch * cfg.fine_res, cfg.extent, cfg.sigma_interp)
        det_x = interp_points(enc["det"], x, cfg.query_res, cfg.extent, cfg.sigma_interp)
        phys_x = interp_points(enc["phys"], x, cfg.query_res, cfg.extent, cfg.sigma_interp)
        return self._heads(ctx_x, det_x, phys_x, self._fourier(x, cfg.query_res))

    def dense(self, enc):
        """Evaluate on every query-grid pixel centre (40x40 teacher, 400x400 student) -> [B,n,n]."""
        cfg = self.cfg
        n = int(round(cfg.extent / cfg.query_res))
        ctx = interp_dense(enc["ctx"], n, cfg.query_res, cfg.patch * cfg.fine_res, cfg.extent, cfg.sigma_interp)
        det = interp_dense(enc["det"], n, cfg.query_res, cfg.query_res, cfg.extent, cfg.sigma_interp)
        phys = interp_dense(enc["phys"], n, cfg.query_res, cfg.query_res, cfg.extent, cfg.sigma_interp)
        B = ctx.shape[0]
        idx = torch.arange(n, device=ctx.device, dtype=torch.float32)
        east = (idx + 0.5) * cfg.query_res - cfg.extent / 2
        x = torch.stack(torch.meshgrid(-east, east, indexing="ij")[::-1], -1)   # (east, north)
        x = x.reshape(1, n * n, 2).expand(B, -1, -1)
        flat = lambda t: t.flatten(2).transpose(1, 2)
        args = (flat(ctx), flat(det), flat(phys), self._fourier(x, cfg.query_res))
        if cfg.dense_chunks > 1 and torch.is_grad_enabled():
            parts = [checkpoint(self._heads, *[a[:, s] for a in args], use_reentrant=False)
                     for s in torch.arange(n * n).chunk(cfg.dense_chunks)]
            out = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
        else:
            out = self._heads(*args)
        return {k: v.reshape(B, n, n) for k, v in out.items()}

    # ---------------------------------------------------------- checkpoint helpers
    def trainable_state(self):
        frozen = {n for n, p in self.optical.net.named_parameters() if not p.requires_grad}
        return {k: v for k, v in self.state_dict().items()
                if not (k.startswith("optical.net.") and k[len("optical.net."):] in frozen)}


def build_model(cfg: ModelCfg, stats):
    return PhyCoLST(cfg, stats)


def save_model(path, model, extra=None):
    torch.save(dict(cfg=asdict(model.cfg), state=model.trainable_state(),
                    phys={k: float(v.detach()) for k, v in model.phys_params().items()}, **(extra or {})), path)


def load_model(path, stats, device="cpu", **overrides):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelCfg(**{**ck["cfg"], **overrides})
    cfg.ell_bounds = tuple(cfg.ell_bounds)
    model = PhyCoLST(cfg, stats).to(device)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    bad = [m for m in missing if not m.startswith("optical.net.")]
    assert not bad and not unexpected, f"checkpoint mismatch: {bad[:5]} {unexpected[:5]}"
    return model.eval()
