from collections import deque
from typing import Callable, Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from base_config import BaseCFG, ProtoCFG
from bc2026_utils import masked_prob_stats_and_recall
from train_data_prep import build_original_train_row_mask


class PackedSetProtocol(Protocol):
    emb: np.ndarray
    logits: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    site_ids: np.ndarray
    hour_ids: np.ndarray
    year_ids: np.ndarray
    doy_sin: np.ndarray
    doy_cos: np.ndarray
    groups: np.ndarray
    row_ids_2d: np.ndarray


class SelectiveSSM(nn.Module):
    """Simplified selective state space block."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4):
        super().__init__()
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, d_conv, padding=d_conv - 1, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)

        a = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_model, -1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(d_model))

        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _scan(self, x: torch.Tensor, dt: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Run selective recurrent scan over short T=12 sequences."""
        batch, seq_len, d_model = x.shape
        state = torch.zeros(batch, d_model, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t, :, None]
            d_a = torch.exp(a[None] * dt_t)
            d_b = dt_t * b[:, t, None, :]
            state = state * d_a + x[:, t, :, None] * d_b
            ys.append((state * c[:, t, None, :]).sum(-1))
        y = torch.stack(ys, dim=1)
        return y + x * self.D[None, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input (B,T,D) and output (B,T,D)."""
        _, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_ssm.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)
        dt = F.softplus(self.dt_proj(x_conv))
        b_t = self.B_proj(x_conv)
        c_t = self.C_proj(x_conv)
        a = -torch.exp(self.A_log)
        y = self._scan(x_conv, dt, a, b_t, c_t)
        return self.out_proj(y * F.silu(z))


class ProtoSSMv2(nn.Module):
    """ProtoSSM v2 with site/hour metadata fusion."""

    def __init__(
        self,
        d_input: int,
        n_classes: int,
        n_sites: int,
        cfg_proto: type[ProtoCFG],
        *,
        n_windows: int,
        use_date_features: bool,
        year_vocab_size: int,
        perch_class_mapped: np.ndarray | None = None,
    ):
        super().__init__()
        self.cfg_proto = cfg_proto
        d_model = cfg_proto.d_model
        self.n_classes = n_classes

        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(cfg_proto.dropout),
        )
        self.pos_enc = nn.Parameter(torch.randn(1, n_windows, d_model) * 0.02)

        self.site_emb = nn.Embedding(n_sites, cfg_proto.meta_dim)
        self.hour_emb = nn.Embedding(24, cfg_proto.meta_dim)

        # Conditionally initialize temporal layers to prune parameters when disabled.
        if use_date_features:
            # Year embedding: idx 0 = unknown; idx 1..YEAR_VOCAB_SIZE-1 = YEAR_BASE .. YEAR_BASE+N
            self.year_emb = nn.Embedding(year_vocab_size, cfg_proto.meta_dim)
            # Day-of-year encoded as (sin, cos) pair -> projected to meta_dim
            self.doy_proj = nn.Linear(2, cfg_proto.meta_dim)
            n_meta = 4
        else:
            self.year_emb = None
            self.doy_proj = None
            n_meta = 2

        self.meta_proj = nn.Linear(n_meta * cfg_proto.meta_dim, d_model)

        self.ssm_fwd = nn.ModuleList()
        self.ssm_bwd = nn.ModuleList()
        self.ssm_merge = nn.ModuleList()
        self.ssm_norm = nn.ModuleList()
        for _ in range(cfg_proto.n_ssm_layers):
            self.ssm_fwd.append(SelectiveSSM(d_model=d_model, d_state=cfg_proto.d_state))
            self.ssm_bwd.append(SelectiveSSM(d_model=d_model, d_state=cfg_proto.d_state))
            self.ssm_merge.append(nn.Linear(2 * d_model, d_model))
            self.ssm_norm.append(nn.LayerNorm(d_model))
        self.ssm_drop = nn.Dropout(cfg_proto.dropout)

        self.prototypes = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)
        self.proto_temp = nn.Parameter(torch.tensor(5.0))
        self.class_bias = nn.Parameter(torch.zeros(n_classes))
        self.fusion_alpha = nn.Parameter(torch.zeros(n_classes))
        # Family-teacher head is initialized only after taxonomy mapping is known.
        self.perch_family_te_head: nn.Linear | None = None
        # True where competition class has a Perch labels.csv mapping (same as stacking mask).
        if perch_class_mapped is None:
            mapped_np = np.ones(n_classes, dtype=bool)
        else:
            mapped_np = np.asarray(perch_class_mapped, dtype=bool).reshape(-1)
            if mapped_np.shape[0] != n_classes:
                raise ValueError(
                    f"perch_class_mapped length {mapped_np.shape[0]} != n_classes {n_classes}"
                )
        self.register_buffer(
            "_perch_class_mapped",
            torch.tensor(mapped_np, dtype=torch.bool),
            persistent=True,
        )
        # Taxonomy auxiliary head; created after n_families is known (see init_family_head).
        self.n_families = 0
        self.family_head: nn.Linear | None = None

    def init_class_to_family_map(self, n_families: int, class_to_family: list[int]) -> None:
        """Register taxonomy mapping shared by family/te heads."""
        self.n_families = int(n_families)
        self.register_buffer(
            "class_to_family",
            torch.tensor(class_to_family, dtype=torch.long),
            persistent=False,
        )

    def init_family_head(self, n_families: int, class_to_family: list[int]) -> None:
        """Create file-level taxonomic group logits head; class_to_family maps each class index to a group id."""
        self.family_head = nn.Linear(self.cfg_proto.d_model, self.n_families)

    def init_perch_family_te_head(self) -> None:
        """Create window-level family-teacher logits head with F dimensions."""
        self.perch_family_te_head = nn.Linear(self.cfg_proto.d_model, self.n_families)

    def init_prototypes_from_data(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        """Initialize class prototypes from positive windows in train fold."""
        with torch.no_grad():
            h = self.input_proj(embeddings)
            for c in range(self.n_classes):
                m = labels[:, c] > 0.5
                if m.any():
                    self.prototypes.data[c] = F.normalize(h[m].mean(0), dim=0)

    def forward(
        self,
        emb: torch.Tensor,
        perch_logits: torch.Tensor,
        site_ids: torch.Tensor,
        hours: torch.Tensor,
        years: torch.Tensor | None = None,
        doy_sin: torch.Tensor | None = None,
        doy_cos: torch.Tensor | None = None,
        family_te_for_fusion: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Temporal SSM + heads; returns (species_logits, file-level family_logits, family_te_logits)."""
        _, seq_len, _ = emb.shape
        h = self.input_proj(emb) + self.pos_enc[:, :seq_len, :]
        meta_parts = [self.site_emb(site_ids), self.hour_emb(hours)]

        # Strictly append temporal features only if the layers are initialized.
        if self.year_emb is not None:
            if years is not None:
                meta_parts.append(self.year_emb(years))
            else:
                meta_parts.append(torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device))

        if self.doy_proj is not None:
            if doy_sin is not None and doy_cos is not None:
                doy_tensor = torch.stack([doy_sin, doy_cos], dim=-1).float()
                meta_parts.append(self.doy_proj(doy_tensor))
            else:
                meta_parts.append(torch.zeros(emb.size(0), self.cfg_proto.meta_dim, device=emb.device))

        meta = self.meta_proj(torch.cat(meta_parts, dim=-1))
        h = h + meta[:, None, :]

        for fwd, bwd, merge, norm in zip(self.ssm_fwd, self.ssm_bwd, self.ssm_merge, self.ssm_norm):
            # Post-Norm
            residual = h
            h_f = fwd(h)
            h_b = bwd(h.flip(1)).flip(1)
            h = merge(torch.cat([h_f, h_b], dim=-1))
            h = norm(self.ssm_drop(h) + residual)
            # # Pre-Norm
            # h_norm = norm(h)
            # h_f = fwd(h_norm)
            # h_b = bwd(h_norm.flip(1)).flip(1)
            # h_merge = merge(torch.cat([h_f, h_b], dim=-1))
            # h = h + self.ssm_drop(h_merge)

        sim = (
            torch.matmul(F.normalize(h, dim=-1), F.normalize(self.prototypes, dim=-1).T)
            * F.softplus(self.proto_temp)
            + self.class_bias[None, None, :]
        )
        alpha = torch.sigmoid(self.fusion_alpha)[None, None, :]
        # Optional: full prototype path for classes with no Perch teacher (all-zero logits column).
        if self.cfg_proto.unmapped_force_proto_alpha:
            unmapped = ~self._perch_class_mapped
            if bool(unmapped.any()):
                alpha = alpha.clone()
                alpha[..., unmapped] = 1.0

        beta_te_mapped = float(self.cfg_proto.mapped_te_fusion_beta)
        beta_te_unmapped = float(self.cfg_proto.unmapped_te_fusion_beta)

        species_logits = alpha * sim + (1.0 - alpha) * perch_logits

        # Dedicated teacher-distill branch in family space (separate task from species logits fusion path).
        te_logits = self.perch_family_te_head(h) if self.perch_family_te_head is not None else None

        # Family TE is strictly (B, T, F). Expand to class space using class_to_family mapping.
        fam_idx = self.class_to_family.to(device=h.device, dtype=torch.long)
        te_fam = family_te_for_fusion
        if te_fam is not None:
            if te_fam.shape[-1] != self.n_families:
                raise ValueError(
                    f"family_te_for_fusion last dim must be n_families={self.n_families}, "
                    f"got {te_fam.shape[-1]}"
                )
            te_cls = te_fam.index_select(dim=-1, index=fam_idx)
        elif te_logits is not None:
            te_cls = te_logits.index_select(dim=-1, index=fam_idx)
        else:
            te_cls = None

        # Apply additive TE branch in class space with per-class mapped/unmapped beta.
        if te_cls is not None and (beta_te_mapped > 0.0 or beta_te_unmapped > 0.0):
            beta_te = torch.full_like(te_cls, fill_value=beta_te_mapped)
            unmapped = (~self._perch_class_mapped).to(device=te_cls.device, dtype=torch.bool)
            if bool(unmapped.any()):
                beta_te[..., unmapped] = beta_te_unmapped
            species_logits = species_logits + (1.0 - alpha) * beta_te * te_cls

        family_logits = None
        if self.family_head is not None:
            h_pool = h.mean(dim=1)
            family_logits = self.family_head(h_pool)

        return species_logits, family_logits, te_logits


def _nanmean_fold_vals(fold_vals: list[float]) -> float:
    """Mean over per-fold AUC values; nan if empty or no finite entries (avoids numpy all-nan RuntimeWarning)."""

    arr = np.asarray(fold_vals, dtype=np.float64)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _fold_loss(
    out: torch.Tensor,
    y: torch.Tensor,
    m: torch.Tensor,
    base_logits: torch.Tensor,
    pos_weight: torch.Tensor,
    cfg: type[BaseCFG],
    distill_class_weight: torch.Tensor | None = None,
    sample_class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked BCE plus distillation (mask-weighted MSE or plain MSE per distill_masked).

    distill_class_weight: optional (C,) tensor; dims with weight 0 skip distill (Perch-unmapped).
    """
    # Per-element BCE (optional class reweight via pos_weight); focal modulates easy vs hard examples.
    bce = F.binary_cross_entropy_with_logits(
        out,
        y,
        reduction="none",
        pos_weight=pos_weight[None, None, :],
    )
    gamma = float(cfg.proto.focal_gamma)
    if gamma > 0.0:
        p = torch.sigmoid(out)
        pt = y * p + (1.0 - y) * (1.0 - p)
        focal_w = (1.0 - pt).clamp(min=0.0, max=1.0) ** gamma
        bce = focal_w * bce
    if sample_class_weight is not None:
        scw = sample_class_weight.to(device=out.device, dtype=out.dtype)
        if scw.shape != out.shape:
            raise ValueError(
                f"sample_class_weight shape {tuple(scw.shape)} must match logits shape {tuple(out.shape)}"
            )
        weighted_mask = m * scw
        bce = (bce * weighted_mask).sum() / (weighted_mask.sum() + 1e-9)
    else:
        bce = (bce * m).sum() / (m.sum() * out.shape[-1] + 1e-9)
    n_cls = out.shape[-1]
    if distill_class_weight is None:
        w = torch.ones(n_cls, device=out.device, dtype=out.dtype)
    else:
        w = distill_class_weight.to(device=out.device, dtype=out.dtype).view(n_cls)
    w3 = w.view(1, 1, n_cls)
    distill_dim_sum = float(w.sum().item())
    if cfg.proto.distill_masked:
        if distill_dim_sum <= 0.0:
            dist = out.new_zeros(())
        else:
            dist = (((out - base_logits) ** 2) * m * w3).sum() / (m.sum() * distill_dim_sum + 1e-9)
    else:
        if distill_dim_sum <= 0.0:
            dist = out.new_zeros(())
        else:
            sq = (out - base_logits) ** 2 * w3
            dist = sq.sum() / (sq.shape[0] * sq.shape[1] * distill_dim_sum + 1e-9)
    return bce + cfg.proto.distill_weight * dist


def _perch_family_te_distill_loss(
    pred: torch.Tensor,
    teacher: torch.Tensor,
    mask: torch.Tensor,
    class_apply: torch.Tensor,
    *,
    masked: bool,
) -> torch.Tensor:
    """MSE distillation for the dedicated family_te head.

    pred/teacher: (B, T, D). mask: (B, T, 1). class_apply: (D,) float multipliers (0 skips a dim).
    """
    if class_apply.ndim != 1 or class_apply.shape[0] != pred.shape[-1]:
        raise ValueError(
            f"class_apply must be shape (C,), got {tuple(class_apply.shape)} for pred={tuple(pred.shape)}"
        )
    w = class_apply.to(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    w_sum = float(w.sum().item())
    if w_sum <= 0.0:
        return pred.new_zeros(())
    diff = (pred - teacher) ** 2 * w
    if masked:
        # Match the spirit of CFG.proto.distill_masked: normalize by trusted window count and active teacher dims.
        return (diff * mask).sum() / (mask.sum() * w_sum + 1e-9)
    return diff.sum() / (float(pred.shape[0] * pred.shape[1]) * w_sum + 1e-9)


def _val_macro_auc_masked(
    logits: torch.Tensor,
    y: torch.Tensor,
    m: torch.Tensor,
    *,
    macro_mask_fast_auc_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> float:
    """
    Macro-averaged ROC-AUC on validation rows where mask m==1.
    Skips classes with no positive or no negative (undefined AUC), similar spirit to competition metric.
    """
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    mask = m.detach().cpu().numpy()
    return macro_mask_fast_auc_fn(y_np, probs, mask)


def _apply_proto_mixup_batch(
    emb: torch.Tensor,
    perch_logits: torch.Tensor,
    y: torch.Tensor,
    m: torch.Tensor,
    site_ids: torch.Tensor,
    hour_ids: torch.Tensor,
    year_ids: torch.Tensor,
    doy_sin: torch.Tensor,
    doy_cos: torch.Tensor,
    fam_y: torch.Tensor | None,
    *,
    alpha: float,
    mix_seed: int,
    mix_eligible: torch.Tensor | None = None,
    family_te_teacher: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """In-batch MixUp for ProtoSSM with per-sample lambda shared over full time axis.

    mix_seed: deterministic seed for this forward (fold + epoch); avoids coupling to global RNG state.
    """
    batch_size = emb.shape[0]
    if batch_size < 2 or alpha <= 0.0:
        return emb, perch_logits, y, m, site_ids, hour_ids, year_ids, doy_sin, doy_cos, fam_y, family_te_teacher

    # Optional subset-only mixup (e.g., real-labeled files only).
    if mix_eligible is None:
        elig_idx = torch.arange(batch_size, device=emb.device, dtype=torch.long)
    else:
        elig_mask = mix_eligible.to(device=emb.device, dtype=torch.bool).reshape(-1)
        if int(elig_mask.shape[0]) != int(batch_size):
            raise ValueError(f"mix_eligible length {elig_mask.shape[0]} != batch_size {batch_size}")
        elig_idx = torch.nonzero(elig_mask, as_tuple=False).reshape(-1)
    n_mix = int(elig_idx.numel())
    if n_mix < 2:
        return emb, perch_logits, y, m, site_ids, hour_ids, year_ids, doy_sin, doy_cos, fam_y, family_te_teacher

    # Sequence consistency: each selected sample uses one lambda for all T frames.
    beta_alpha = max(float(alpha), 1e-3)
    rng_np = np.random.default_rng(int(mix_seed))
    lam = rng_np.beta(beta_alpha, beta_alpha, size=n_mix).astype(np.float32)
    lam_t = torch.tensor(lam, dtype=emb.dtype, device=emb.device)
    lam_seq = lam_t.view(n_mix, 1, 1)
    lam_file = lam_t.view(n_mix, 1)
    # Torch permutation: isolated Generator so numpy/torch global RNG stays aligned across platforms.
    gen = torch.Generator(device=emb.device)
    gen.manual_seed(int(mix_seed) + 17_389)
    perm_local = torch.randperm(n_mix, generator=gen, device=emb.device)
    partner_idx = elig_idx[perm_local]

    emb_mix = emb.clone()
    perch_mix = perch_logits.clone()
    y_mix = y.clone()
    m_mix = m.clone()
    doy_sin_mix = doy_sin.clone()
    doy_cos_mix = doy_cos.clone()
    site_mix = site_ids.clone()
    hour_mix = hour_ids.clone()
    year_mix = year_ids.clone()

    emb_mix[elig_idx] = lam_seq * emb[elig_idx] + (1.0 - lam_seq) * emb[partner_idx]
    perch_mix[elig_idx] = lam_seq * perch_logits[elig_idx] + (1.0 - lam_seq) * perch_logits[partner_idx]
    y_mix[elig_idx] = lam_seq * y[elig_idx] + (1.0 - lam_seq) * y[partner_idx]
    m_mix[elig_idx] = lam_seq * m[elig_idx] + (1.0 - lam_seq) * m[partner_idx]
    doy_sin_mix[elig_idx] = (lam_t * doy_sin[elig_idx] + (1.0 - lam_t) * doy_sin[partner_idx]).to(doy_sin.dtype)
    doy_cos_mix[elig_idx] = (lam_t * doy_cos[elig_idx] + (1.0 - lam_t) * doy_cos[partner_idx]).to(doy_cos.dtype)

    # Categorical metadata cannot be linearly interpolated; choose id from dominant component.
    pick_a = lam_t >= 0.5
    site_mix[elig_idx] = torch.where(pick_a, site_ids[elig_idx], site_ids[partner_idx])
    hour_mix[elig_idx] = torch.where(pick_a, hour_ids[elig_idx], hour_ids[partner_idx])
    year_mix[elig_idx] = torch.where(pick_a, year_ids[elig_idx], year_ids[partner_idx])

    fam_mix = fam_y
    if fam_y is not None:
        fam_mix = fam_y.clone()
        fam_mix[elig_idx] = lam_file * fam_y[elig_idx] + (1.0 - lam_file) * fam_y[partner_idx]

    te_mix = family_te_teacher
    if family_te_teacher is not None:
        te_mix = family_te_teacher.clone()
        te_mix[elig_idx] = lam_seq * family_te_teacher[elig_idx] + (1.0 - lam_seq) * family_te_teacher[partner_idx]

    return emb_mix, perch_mix, y_mix, m_mix, site_mix, hour_mix, year_mix, doy_sin_mix, doy_cos_mix, fam_mix, te_mix


def _average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Equal-weight mean over a list of model state_dict snapshots."""
    if not states:
        raise ValueError("states must not be empty")
    if len(states) == 1:
        return {k: v.clone() for k, v in states[0].items()}
    keys = states[0].keys()
    avg: dict[str, torch.Tensor] = {}
    n = float(len(states))
    for key in keys:
        stacked = torch.stack([st[key].detach().float() for st in states], dim=0)
        avg[key] = (stacked.sum(dim=0) / n).to(dtype=states[0][key].dtype)
    return avg


def _val_topk_push(
    topk: list[tuple[float, int, dict[str, torch.Tensor]]],
    *,
    val_f: float,
    epoch_1based: int,
    model: nn.Module,
    k: int,
) -> None:
    """Keep at most k checkpoints with lowest val_loss seen so far."""
    snap = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
    topk.append((val_f, epoch_1based, snap))
    topk.sort(key=lambda x: x[0])
    del topk[k:]


def _iter_proto_swa_batches(
    emb: torch.Tensor,
    perch_logits: torch.Tensor,
    site_ids: torch.Tensor,
    hour_ids: torch.Tensor,
    year_ids: torch.Tensor,
    doy_sin: torch.Tensor,
    doy_cos: torch.Tensor,
    family_te: torch.Tensor | None,
    *,
    batch_size: int = 32,
):
    """Yield (inputs, None) batches for torch.optim.swa_utils.update_bn on ProtoSSM."""
    n_files = int(emb.shape[0])
    for start in range(0, n_files, batch_size):
        end = min(start + batch_size, n_files)
        te_batch = family_te[start:end] if family_te is not None else None
        yield (
            (
                emb[start:end],
                perch_logits[start:end],
                site_ids[start:end],
                hour_ids[start:end],
                year_ids[start:end],
                doy_sin[start:end],
                doy_cos[start:end],
                te_batch,
            ),
            None,
        )


def train_single_fold(
    model: ProtoSSMv2,
    tr: PackedSetProtocol,
    va: PackedSetProtocol,
    tr_fam: np.ndarray | None = None,
    va_fam: np.ndarray | None = None,
    perch_class_mapped: np.ndarray | None = None,
    *,
    cfg: type[BaseCFG],
    device: torch.device,
    seed: int,
    fold_index: int = 1,
    tr_family_te_teacher: np.ndarray | None = None,
    va_family_te_teacher: np.ndarray | None = None,
    tr_real_file_mask: np.ndarray | None = None,
    pseudo_class_weights: np.ndarray | None = None,
) -> float:
    """Train one fold with early stopping; optional file-level taxonomy auxiliary loss.

    fold_index: 1-based OOF fold id; used to derive per-epoch MixUp seeds (stable pairing vs global RNG).
    tr_fam / va_fam: file-level family multi-hot targets aligned to tr / va (do not use train mixup targets on val).
    tr_family_te_teacher / va_family_te_teacher: optional packed (N_files, 12, F) family-proxy Perch logits.
    """
    tr_emb = torch.tensor(tr.emb, dtype=torch.float32, device=device)
    tr_log = torch.tensor(tr.logits, dtype=torch.float32, device=device)
    tr_y = torch.tensor(tr.labels, dtype=torch.float32, device=device)
    tr_m = torch.tensor(tr.masks, dtype=torch.float32, device=device)
    tr_s = torch.tensor(tr.site_ids, dtype=torch.long, device=device)
    tr_h = torch.tensor(tr.hour_ids, dtype=torch.long, device=device)
    tr_yr = torch.tensor(tr.year_ids, dtype=torch.long, device=device)
    tr_ds = torch.tensor(tr.doy_sin, dtype=torch.float32, device=device)
    tr_dc = torch.tensor(tr.doy_cos, dtype=torch.float32, device=device)
    tr_real_mask_t = (
        torch.tensor(tr_real_file_mask, dtype=torch.bool, device=device)
        if tr_real_file_mask is not None
        else None
    )
    tr_pseudo_weight_t: torch.Tensor | None = None

    va_emb = torch.tensor(va.emb, dtype=torch.float32, device=device)
    va_log = torch.tensor(va.logits, dtype=torch.float32, device=device)
    va_y = torch.tensor(va.labels, dtype=torch.float32, device=device)
    va_m = torch.tensor(va.masks, dtype=torch.float32, device=device)
    va_s = torch.tensor(va.site_ids, dtype=torch.long, device=device)
    va_h = torch.tensor(va.hour_ids, dtype=torch.long, device=device)
    va_yr = torch.tensor(va.year_ids, dtype=torch.long, device=device)
    va_ds = torch.tensor(va.doy_sin, dtype=torch.float32, device=device)
    va_dc = torch.tensor(va.doy_cos, dtype=torch.float32, device=device)

    if cfg.proto.label_smoothing > 0:
        tr_y = tr_y * (1.0 - cfg.proto.label_smoothing) + 0.5 * cfg.proto.label_smoothing

    if pseudo_class_weights is not None:
        cls_w = np.asarray(pseudo_class_weights, dtype=np.float32).reshape(-1)
        if cls_w.shape[0] != int(tr_y.shape[-1]):
            raise ValueError(
                f"pseudo_class_weights length {cls_w.shape[0]} != n_classes {int(tr_y.shape[-1])}"
            )
        # Pseudo rows use confidence-scaled masks (< 1.0), while real rows are usually mask==1.
        file_mask_mean = np.asarray(tr.masks, dtype=np.float32).reshape(tr.masks.shape[0], -1).mean(axis=1)
        pseudo_file_mask = file_mask_mean < 0.999
        tr_pseudo_weight_t = torch.ones_like(tr_y, dtype=torch.float32, device=device)
        if np.any(pseudo_file_mask):
            pseudo_idx_t = torch.tensor(pseudo_file_mask, dtype=torch.bool, device=device)
            cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device).view(1, 1, -1)
            tr_pseudo_weight_t[pseudo_idx_t] = cls_w_t

    tr_fam_t = torch.tensor(tr_fam, dtype=torch.float32, device=device) if tr_fam is not None else None
    va_fam_t = torch.tensor(va_fam, dtype=torch.float32, device=device) if va_fam is not None else None

    pos = (tr_y * tr_m).sum(dim=(0, 1))
    total = tr_m.sum() * tr_y.shape[-1]
    pos_weight = ((total - pos) / (pos + 1.0)).clamp(max=cfg.proto.pos_weight_cap).detach()

    n_cls = int(tr_y.shape[-1])
    if cfg.proto.distill_zero_for_perch_unmapped and perch_class_mapped is not None:
        mc = np.asarray(perch_class_mapped).astype(bool).reshape(-1)
        if mc.shape[0] != n_cls:
            raise ValueError(f"perch_class_mapped length {mc.shape[0]} != n_classes {n_cls}")
        distill_w = torch.tensor(mc.astype(np.float32), device=device, dtype=torch.float32)
    else:
        distill_w = torch.ones(n_cls, device=device, dtype=torch.float32)

    te_apply: torch.Tensor | None = None
    tr_te_t = None
    va_te_t = None
    if cfg.proto.use_perch_family_te_head and cfg.proto.use_perch_family_te_distill:
        # Two-stage stage1 may intentionally run without family-teacher tensors.
        # In that case, skip te distill for this fold.
        if tr_family_te_teacher is not None and va_family_te_teacher is not None:
            tr_te_t = torch.tensor(tr_family_te_teacher, dtype=torch.float32, device=device)
            va_te_t = torch.tensor(va_family_te_teacher, dtype=torch.float32, device=device)
            if int(tr_te_t.shape[-1]) != int(model.n_families) or int(va_te_t.shape[-1]) != int(model.n_families):
                raise ValueError(
                    f"family_te teacher last dim must be n_families={model.n_families}, "
                    f"got train={tr_te_t.shape[-1]}, val={va_te_t.shape[-1]}"
                )
            te_apply = torch.ones(model.n_families, device=device, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.proto.lr, weight_decay=cfg.proto.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.proto.lr,
        epochs=cfg.proto.n_epochs,
        steps_per_epoch=1,
        pct_start=0.1,
        anneal_strategy="cos",
    )
    swa_model: torch.optim.swa_utils.AveragedModel | None = None
    swa_sched: torch.optim.swa_utils.SWALR | None = None
    swa_update_count = 0
    anneal_e = max(1, int(cfg.proto.swa_lr_anneal_epochs))
    min_avg_e = max(0, int(cfg.proto.swa_min_avg_epochs))
    tail_len = anneal_e + min_avg_e
    forced_swa_start = max(0, int(cfg.proto.n_epochs) - tail_len)
    phase_pt = "onecycle"
    ramp_idx = 0
    lr_ramp_start_v = 0.0
    lr_swa_target_v = 0.0
    swa_pt_complete = False
    # SWA exit requires at least one AveragedModel update; cfg==0 treated as 1 so the phase always terminates.
    swa_updates_required = max(1, min_avg_e) if cfg.proto.swa_enable else 0

    # Non-SWA: fixed n_epochs budget. SWA: run until swa_pt_complete (train length beyond n_epochs is normal).
    # swa_epoch_failsafe catches infinite-loop bugs only (should never trigger in normal use).
    n_epochs_cap = int(cfg.proto.n_epochs)
    swa_epoch_failsafe = n_epochs_cap + 1_000_000
    epoch_idx = 0

    best_val = float("inf")
    best_state = None
    lr_at_best: float | None = None
    wait = 0
    fam_w = float(cfg.proto.family_loss_weight)
    neighbor_win = max(int(cfg.proto.stop_neighbor_avg_window), 1)
    epoch_snapshots: deque[dict[str, torch.Tensor]] = deque(
        maxlen=neighbor_win,
    ) if cfg.proto.stop_neighbor_avg_enable else deque()
    stop_epoch_1based: int | None = None
    early_stopped = False
    val_topk_k = max(int(cfg.proto.val_topk_checkpoint_k), 1)
    val_topk: list[tuple[float, int, dict[str, torch.Tensor]]] = []

    while True:
        if cfg.proto.swa_enable:
            if swa_pt_complete:
                break
            if epoch_idx >= swa_epoch_failsafe:
                raise RuntimeError(
                    f"ProtoSSM SWA failsafe epoch index exceeded (fold={fold_index} epoch_idx={epoch_idx} "
                    f"phase={phase_pt} swa_updates={swa_update_count}/{swa_updates_required}). "
                    "This indicates a training-loop logic bug."
                )
        elif epoch_idx >= n_epochs_cap:
            break

        entered_swa_from_ramp = False
        # Patience-or-tail SWA: start ramp+SWA either when ES patience fires or when we enter the
        # final (anneal + min_avg) epochs of the configured n_epochs horizon (if never early-stopped).
        if cfg.proto.swa_enable and phase_pt == "onecycle":
            hit_patience = wait >= cfg.proto.patience
            hit_forced = epoch_idx >= forced_swa_start
            if hit_patience or hit_forced:
                lr_ramp_start_v = float(optimizer.param_groups[0]["lr"])
                lb = float(lr_at_best) if lr_at_best is not None else lr_ramp_start_v
                lr_swa_target_v = max(lb * float(cfg.proto.swa_lr_transition_gamma), 1e-12)
                phase_pt = "swa_ramp"
                ramp_idx = 0
                wait = 0
                if cfg.proto.log_every_epoch:
                    why = "patience" if hit_patience else "forced_tail"
                    print(
                        f"[ProtoSSM] fold={fold_index} SWA program ({why}): ramp {anneal_e} epoch(s) "
                        f"from lr={lr_ramp_start_v:.2e} to {lr_swa_target_v:.2e} "
                        f"(train_epoch={epoch_idx + 1})",
                        flush=True,
                    )
        if cfg.proto.swa_enable and phase_pt == "swa_ramp":
            t = float(ramp_idx + 1) / float(anneal_e)
            new_lr = lr_ramp_start_v + (lr_swa_target_v - lr_ramp_start_v) * min(1.0, t)
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

        model.train()
        if cfg.proto.mixup_enabled and cfg.proto.mixup_alpha > 0.0:
            # Deterministic MixUp: same fold + epoch => same lambdas/permutation on all platforms.
            mix_seed = int(seed) + int(fold_index) * 1_000_000 + int(epoch_idx) * 10_000
            mx_emb, mx_log, mx_y, mx_m, mx_s, mx_h, mx_yr, mx_ds, mx_dc, mx_fam, mx_te = _apply_proto_mixup_batch(
                tr_emb,
                tr_log,
                tr_y,
                tr_m,
                tr_s,
                tr_h,
                tr_yr,
                tr_ds,
                tr_dc,
                tr_fam_t,
                alpha=cfg.proto.mixup_alpha,
                mix_seed=mix_seed,
                mix_eligible=(tr_real_mask_t if cfg.proto.mixup_real_only else None),
                family_te_teacher=tr_te_t,
            )
        else:
            mx_emb, mx_log, mx_y, mx_m, mx_s, mx_h, mx_yr, mx_ds, mx_dc, mx_fam = (
                tr_emb,
                tr_log,
                tr_y,
                tr_m,
                tr_s,
                tr_h,
                tr_yr,
                tr_ds,
                tr_dc,
                tr_fam_t,
            )
            mx_te = tr_te_t

        out, fam_out, te_out = model(mx_emb, mx_log, mx_s, mx_h, mx_yr, mx_ds, mx_dc, mx_te)
        loss = _fold_loss(
            out,
            mx_y,
            mx_m,
            mx_log,
            pos_weight,
            cfg,
            distill_class_weight=distill_w,
            sample_class_weight=tr_pseudo_weight_t,
        )
        tr_loss_fam = 0.0
        tr_loss_te = 0.0
        if cfg.proto.use_family_aux and fam_out is not None and mx_fam is not None:
            tr_loss_fam_t = fam_w * F.binary_cross_entropy_with_logits(fam_out, mx_fam)
            loss = loss + tr_loss_fam_t
            tr_loss_fam = float(tr_loss_fam_t.item())
        if (
            cfg.proto.use_perch_family_te_head
            and cfg.proto.use_perch_family_te_distill
            and mx_te is not None
            and te_out is not None
            and te_apply is not None
        ):
            tr_loss_te_t = float(cfg.proto.perch_family_te_distill_weight) * _perch_family_te_distill_loss(
                te_out,
                mx_te,
                mx_m,
                te_apply,
                masked=bool(cfg.proto.perch_family_te_distill_masked),
            )
            loss = loss + tr_loss_te_t
            tr_loss_te = float(tr_loss_te_t.item())
        # print(f"epoch {epoch_idx} --- loss: {loss}, loss2: {loss2}, loss3: {loss3}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if cfg.proto.swa_enable:
            if phase_pt == "onecycle":
                scheduler.step()
            elif phase_pt == "swa_ramp":
                ramp_idx += 1
                if ramp_idx >= anneal_e:
                    phase_pt = "swa_avg"
                    swa_model = torch.optim.swa_utils.AveragedModel(model)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_swa_target_v
                    swa_sched = torch.optim.swa_utils.SWALR(
                        optimizer,
                        swa_lr=lr_swa_target_v,
                        anneal_epochs=1,
                    )
                    swa_model.update_parameters(model)
                    swa_sched.step()
                    swa_update_count = 1
                    entered_swa_from_ramp = True
                    if cfg.proto.log_every_epoch:
                        print(
                            f"[ProtoSSM] fold={fold_index} SWA avg phase: target_lr={lr_swa_target_v:.2e} "
                            f"min_updates={swa_updates_required}",
                            flush=True,
                        )
            if phase_pt == "swa_avg" and (not entered_swa_from_ramp):
                if swa_model is not None and swa_sched is not None:
                    swa_model.update_parameters(model)
                    swa_sched.step()
                    swa_update_count += 1
        else:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            va_out, _va_fam, va_te_out = model(va_emb, va_log, va_s, va_h, va_yr, va_ds, va_dc, va_te_t)
            val = _fold_loss(va_out, va_y, va_m, va_log, pos_weight, cfg, distill_class_weight=distill_w)
            val_loss_fam = 0.0
            val_loss_te = 0.0
            # Val family BCE must use va_fam (validation files), not mx_fam (train / mixup targets).
            # if cfg.proto.use_family_aux and _va_fam is not None and va_fam_t is not None:
            #     val_loss_fam_t = fam_w * F.binary_cross_entropy_with_logits(_va_fam, va_fam_t)
            #     val = val + val_loss_fam_t
            #     val_loss_fam = float(val_loss_fam_t.item())
            # if (
            #     cfg.proto.use_perch_family_te_head and cfg.proto.use_perch_family_te_distill
            #     and va_te_t is not None
            #     and va_te_out is not None
            #     and te_apply is not None
            # ):
            #     val_loss_te_t = float(cfg.proto.perch_family_te_distill_weight) * _perch_family_te_distill_loss(
            #         va_te_out,
            #         va_te_t,
            #         va_m,
            #         te_apply,
            #         masked=bool(cfg.proto.perch_family_te_distill_masked),
            #     )
            #     val = val + val_loss_te_t
            #     val_loss_te = float(val_loss_te_t.item())

        val_f = float(val.item())
        min_delta = float(cfg.proto.es_min_delta)
        if min_delta > 0.0:
            improved = val_f < (best_val - min_delta)
        else:
            improved = val_f < best_val
        if improved:
            best_val = val_f
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            lr_at_best = float(optimizer.param_groups[0]["lr"])
            wait = 0
        else:
            wait += 1

        if cfg.proto.val_topk_checkpoint_enable:
            _val_topk_push(
                val_topk,
                val_f=val_f,
                epoch_1based=int(epoch_idx) + 1,
                model=model,
                k=val_topk_k,
            )

        if cfg.proto.stop_neighbor_avg_enable:
            epoch_snapshots.append(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )

        if cfg.proto.log_every_epoch:
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"[ProtoSSM] fold={fold_index} epoch={epoch_idx + 1}/{cfg.proto.n_epochs} "
                f"train_loss={float(loss.item()):.6f} val_loss={float(val.item()):.6f} "
                # f"train_loss_fam={tr_loss_fam:.6f} train_loss_te={tr_loss_te:.6f} "
                # f"val_loss_fam={val_loss_fam:.6f} val_loss_te={val_loss_te:.6f} "
                f"best_val={best_val:.6f} wait={wait}/{cfg.proto.patience} lr={cur_lr:.2e}",
                flush=True,
            )

        patience_hit = wait >= cfg.proto.patience
        if cfg.proto.swa_enable:
            if phase_pt == "onecycle":
                patience_hit = False
            elif phase_pt == "swa_ramp":
                patience_hit = False
            elif phase_pt == "swa_avg":
                if swa_update_count >= swa_updates_required:
                    swa_pt_complete = True
                    early_stopped = True
                    stop_epoch_1based = int(epoch_idx) + 1
                    break
                patience_hit = False
        else:
            if patience_hit:
                early_stopped = True
                stop_epoch_1based = int(epoch_idx) + 1
                break

        epoch_idx += 1

    if cfg.proto.swa_enable and (not swa_pt_complete) and cfg.proto.log_every_epoch:
        print(
            f"[ProtoSSM] fold={fold_index} SWA tail program incomplete (unexpected): "
            f"phase={phase_pt} swa_updates={swa_update_count}/{swa_updates_required}",
            flush=True,
        )

    if cfg.proto.swa_enable:
        if not (swa_model is not None and swa_update_count > 0 and swa_pt_complete):
            raise RuntimeError(
                f"ProtoSSM SWA enabled but averaged export is not ready (fold={fold_index} "
                f"phase={phase_pt} swa_updates={swa_update_count}/{swa_updates_required}). "
                "Check swa_lr_anneal_epochs / swa_min_avg_epochs or training-loop logic."
            )
        swa_loader = _iter_proto_swa_batches(
            tr_emb,
            tr_log,
            tr_s,
            tr_h,
            tr_yr,
            tr_ds,
            tr_dc,
            tr_te_t,
        )
        torch.optim.swa_utils.update_bn(swa_loader, swa_model, device=device)
        with torch.no_grad():
            for p_swa, p in zip(swa_model.parameters(), model.parameters()):
                p.copy_(p_swa)
    elif (
        cfg.proto.val_topk_checkpoint_enable
        and early_stopped
        and len(val_topk) > 0
    ):
        model.load_state_dict(_average_state_dicts([snap for _vf, _ep, snap in val_topk]))
        if cfg.proto.log_every_epoch:
            parts = [f"e{ep}={vf:.6f}" for vf, ep, _ in val_topk]
            print(
                f"[ProtoSSM] fold={fold_index} early stop at epoch {stop_epoch_1based}, "
                f"val_topk_avg k={len(val_topk)}/{val_topk_k} [{', '.join(parts)}] "
                f"(replaces best_state)",
                flush=True,
            )
    elif (
        cfg.proto.stop_neighbor_avg_enable
        and early_stopped
        and len(epoch_snapshots) > 0
    ):
        model.load_state_dict(_average_state_dicts(list(epoch_snapshots)))
        if cfg.proto.log_every_epoch:
            print(
                f"[ProtoSSM] fold={fold_index} early stop at epoch {stop_epoch_1based}, "
                f"neighbor_avg over last {len(epoch_snapshots)} epoch(s) "
                f"(window={neighbor_win}, replaces best_state)",
                flush=True,
            )
    elif best_state is not None:
        model.load_state_dict(best_state)

    return float(best_val)


def load_pseudo_pretrain_state_dict(
    model: ProtoSSMv2,
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
    log_if_verbose_fn: Callable[..., None] | None = None,
) -> tuple[list[str], list[str]]:
    """Load Phase 1 checkpoint after heads exist; family_head may stay randomly initialized."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        key = k[7:] if k.startswith("module.") else k
        cleaned[key] = v
    model_state = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped_shape: list[str] = []
    for key, tensor in cleaned.items():
        if key not in model_state:
            continue
        if tuple(model_state[key].shape) != tuple(tensor.shape):
            skipped_shape.append(key)
            continue
        filtered[key] = tensor
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if skipped_shape and log_if_verbose_fn is not None:
        log_if_verbose_fn(
            f"[proto] pseudo pretrain skipped shape-mismatch keys ({len(skipped_shape)}): "
            f"{skipped_shape[:8]}{'...' if len(skipped_shape) > 8 else ''}"
        )
    model.to(device)
    return list(missing), list(unexpected)


def run_oof_5fold(
    train_pack: PackedSetProtocol,
    n_classes: int,
    *,
    cfg: type[BaseCFG],
    n_windows: int,
    year_vocab_size: int,
    device: torch.device,
    compute_diagnostic_auc: bool,
    seed: int,
    original_train_row_ids: np.ndarray | list[str],
    list_group_oof_splits_fn: Callable[[PackedSetProtocol, int], list[tuple[np.ndarray, np.ndarray]]],
    subset_pack_fn: Callable[[PackedSetProtocol, np.ndarray], PackedSetProtocol],
    macro_mask_fast_auc_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    log_if_verbose_fn: Callable[..., None],
    n_sites: int | None = None,
    class_to_family: list[int] | None = None,
    n_families: int = 0,
    file_families: np.ndarray | None = None,
    perch_class_mapped: np.ndarray | None = None,
    perch_family_te_teacher: np.ndarray | None = None,
    pseudo_class_weights: np.ndarray | None = None,
    pseudo_pretrain_state: dict[str, torch.Tensor] | None = None,
) -> tuple[np.ndarray, list[ProtoSSMv2]]:
    """StratifiedGroupKFold (or GroupKFold fallback) OOF: OOF species logits and fold models."""

    n_files, _, d_input = train_pack.emb.shape
    n_splits = min(cfg.oof_n_splits, len(set(train_pack.groups.tolist())))
    if n_splits < 2:
        raise ValueError("Not enough unique groups for OOF.")

    if n_sites is None:
        n_sites = max(int(train_pack.site_ids.max()) + 1, 2)

    fa_bias = float(cfg.proto.unmapped_fusion_alpha_init_bias)
    tta_shifts = tuple(int(s) for s in tuple(cfg.proto.temporal_shift_tta_shifts))
    if not tta_shifts:
        raise ValueError("cfg.proto.temporal_shift_tta_shifts must not be empty.")
    # Preserve order and avoid duplicate passes.
    tta_shifts = tuple(dict.fromkeys(tta_shifts))
    tta_cfg_enabled = bool(cfg.proto.use_temporal_shift_tta)
    use_proto_tta = bool(tta_cfg_enabled and len(tta_shifts) > 1)
    tta_w_center = float(cfg.proto.temporal_shift_tta_weight_center)
    tta_w_shifted = float(cfg.proto.temporal_shift_tta_weight_shifted)

    oof_logits = np.zeros((n_files, n_windows, n_classes), dtype=np.float32)
    models: list[ProtoSSMv2] = []
    fold_splits = list_group_oof_splits_fn(train_pack, n_splits)
    # Per-fold validation metrics for mean summary after the loop
    fold_val_aucs: list[float] = []
    fold_best_val_losses: list[float] = []

    if cfg.proto.swa_enable:
        tail = int(cfg.proto.swa_lr_anneal_epochs) + int(cfg.proto.swa_min_avg_epochs)
        forced_0 = max(0, int(cfg.proto.n_epochs) - tail)
        log_if_verbose_fn(
            f"[OOF ProtoSSM] SWA enabled: one-cycle until ES patience OR train epoch index>={forced_0} "
            f"(1-based epoch>={forced_0 + 1} / n_epochs={int(cfg.proto.n_epochs)}), "
            f"then linear ramp {int(cfg.proto.swa_lr_anneal_epochs)} epoch(s) "
            f"to lr_at_best*{float(cfg.proto.swa_lr_transition_gamma):.4f}, "
            f"then SWA for >= {int(cfg.proto.swa_min_avg_epochs)} update(s) "
            f"(may run past n_epochs). When SWA is enabled, fold export is always SWA (+ update_bn); "
            f"val_topk / neighbor_avg are not used for final weights."
        )
    else:
        log_if_verbose_fn("[OOF ProtoSSM] SWA disabled")
    if cfg.proto.stop_neighbor_avg_enable:
        log_if_verbose_fn(
            f"[OOF ProtoSSM] stop_neighbor_avg enabled: window={max(int(cfg.proto.stop_neighbor_avg_window), 1)} "
            f"(on early stop, mean last N epoch weights instead of best_state; ignored for final weights when SWA enabled)"
        )
    if cfg.proto.val_topk_checkpoint_enable:
        log_if_verbose_fn(
            f"[OOF ProtoSSM] val_topk_checkpoint enabled: k={max(int(cfg.proto.val_topk_checkpoint_k), 1)} "
            f"(on early stop, mean best-k val checkpoints; overrides neighbor_avg if both on; "
            f"ignored for final fold weights when SWA enabled)"
        )

    for fold_i, (tr_idx, va_idx) in enumerate(fold_splits, start=1):
        tr = subset_pack_fn(train_pack, tr_idx)
        va = subset_pack_fn(train_pack, va_idx)
        tr_real_file_mask = build_original_train_row_mask(
            tr.row_ids_2d.reshape(-1), original_train_row_ids
        ).reshape(tr.row_ids_2d.shape).any(axis=1)

        model = ProtoSSMv2(
            d_input=d_input,
            n_classes=n_classes,
            n_sites=n_sites,
            cfg_proto=cfg.proto,
            n_windows=n_windows,
            use_date_features=cfg.use_date_features,
            year_vocab_size=year_vocab_size,
            perch_class_mapped=perch_class_mapped,
        ).to(device)
        if fa_bias != 0.0 and perch_class_mapped is not None:
            mc = np.asarray(perch_class_mapped).astype(bool).reshape(-1)
            if mc.shape[0] == n_classes:
                um = ~torch.tensor(mc, device=device)
                if bool(um.any()):
                    model.fusion_alpha.data[um] += fa_bias
        # Legacy order when no pretrain: prototypes before taxonomy heads (must not change for bit-repro).
        if pseudo_pretrain_state is None:
            model.init_prototypes_from_data(
                torch.tensor(tr.emb.reshape(-1, d_input), dtype=torch.float32, device=device),
                torch.tensor(tr.labels.reshape(-1, n_classes), dtype=torch.float32, device=device),
            )
        if class_to_family is not None and n_families > 0:
            model.init_class_to_family_map(n_families, class_to_family)
            if cfg.proto.use_perch_family_te_head:
                model.init_perch_family_te_head()
        use_fam = cfg.proto.use_family_aux and class_to_family is not None and n_families > 0
        if use_fam:
            model.init_family_head(n_families, class_to_family)
        if pseudo_pretrain_state is not None:
            missing, unexpected = load_pseudo_pretrain_state_dict(
                model,
                pseudo_pretrain_state,
                device=device,
                log_if_verbose_fn=log_if_verbose_fn,
            )
            if fold_i == 1 and log_if_verbose_fn is not None:
                log_if_verbose_fn(
                    f"[proto] loaded pseudo pretrain weights (strict=False): "
                    f"missing={len(missing)} unexpected={len(unexpected)}"
                )
        tr_fam_arr = file_families[tr_idx] if (use_fam and file_families is not None) else None
        va_fam_arr = file_families[va_idx] if (use_fam and file_families is not None) else None
        tr_te_arr = perch_family_te_teacher[tr_idx] if perch_family_te_teacher is not None else None
        va_te_arr = perch_family_te_teacher[va_idx] if perch_family_te_teacher is not None else None
        best_val_loss = train_single_fold(
            model,
            tr,
            va,
            tr_fam=tr_fam_arr,
            va_fam=va_fam_arr,
            perch_class_mapped=perch_class_mapped,
            cfg=cfg,
            device=device,
            seed=seed,
            fold_index=fold_i,
            tr_family_te_teacher=tr_te_arr,
            va_family_te_teacher=va_te_arr,
            tr_real_file_mask=tr_real_file_mask,
            pseudo_class_weights=pseudo_class_weights,
        )
        models.append(model)

        va_emb_np = np.asarray(va.emb, dtype=np.float32)
        va_log_np = np.asarray(va.logits, dtype=np.float32)
        va_te_np = np.asarray(va_te_arr, dtype=np.float32) if va_te_arr is not None else None
        va_site_t = torch.tensor(va.site_ids, dtype=torch.long, device=device)
        va_hour_t = torch.tensor(va.hour_ids, dtype=torch.long, device=device)
        va_year_t = torch.tensor(va.year_ids, dtype=torch.long, device=device)
        va_ds_t = torch.tensor(va.doy_sin, dtype=torch.float32, device=device)
        va_dc_t = torch.tensor(va.doy_cos, dtype=torch.float32, device=device)

        shift_logits: list[np.ndarray] = []
        shift_weights: list[float] = []
        with torch.no_grad():
            for shift in (tta_shifts if use_proto_tta else (0,)):
                if shift == 0:
                    emb_in = va_emb_np
                    log_in = va_log_np
                    te_in = va_te_np
                    w_s = tta_w_center
                else:
                    emb_in = np.roll(va_emb_np, shift=shift, axis=1)
                    log_in = np.roll(va_log_np, shift=shift, axis=1)
                    te_in = np.roll(va_te_np, shift=shift, axis=1) if va_te_np is not None else None
                    w_s = tta_w_shifted
                va_out_s, _, _ = model(
                    torch.tensor(emb_in, dtype=torch.float32, device=device),
                    torch.tensor(log_in, dtype=torch.float32, device=device),
                    va_site_t,
                    va_hour_t,
                    va_year_t,
                    va_ds_t,
                    va_dc_t,
                    torch.tensor(te_in, dtype=torch.float32, device=device) if te_in is not None else None,
                )
                z_np = va_out_s.detach().cpu().numpy().astype(np.float32)
                if shift != 0:
                    z_np = np.roll(z_np, shift=-shift, axis=1)
                shift_logits.append(z_np)
                shift_weights.append(max(w_s, 0.0))
        if use_proto_tta:
            w = np.asarray(shift_weights, dtype=np.float32)
            if float(w.sum()) <= 0.0:
                w = np.ones_like(w, dtype=np.float32)
            w = w / w.sum()
            va_logits_np = np.sum(
                np.stack(shift_logits, axis=0) * w[:, None, None, None],
                axis=0,
            ).astype(np.float32)
        else:
            va_logits_np = shift_logits[0]
        oof_logits[va_idx] = va_logits_np
        va_out = torch.tensor(va_logits_np, dtype=torch.float32, device=device)

        va_y_t = torch.tensor(va.labels, dtype=torch.float32, device=device)
        va_m_t = torch.tensor(va.masks, dtype=torch.float32, device=device)
        if compute_diagnostic_auc:
            # Report fold val AUC on original strong-label rows only; mixed AUG/pseudo rows stay out of diagnostics.
            va_row_mask = build_original_train_row_mask(
                va.row_ids_2d.reshape(-1), original_train_row_ids
            ).reshape(va.masks.shape).astype(np.float32)
            va_m_eval_t = va_m_t * torch.tensor(va_row_mask, dtype=torch.float32, device=device)
            val_auc = _val_macro_auc_masked(
                va_out,
                va_y_t,
                va_m_eval_t,
                macro_mask_fast_auc_fn=macro_mask_fast_auc_fn,
            )
            fold_val_aucs.append(float(val_auc))
            auc_str = f"{val_auc:.4f}" if np.isfinite(val_auc) else "nan"
            log_if_verbose_fn(
                f"[OOF ProtoSSM] fold={fold_i}/{n_splits} train={len(tr_idx)} val={len(va_idx)} "
                f"best_val_loss={best_val_loss:.4f} val_auc={auc_str} "
            )
        fold_best_val_losses.append(best_val_loss)

    if compute_diagnostic_auc:
        mean_auc = _nanmean_fold_vals(fold_val_aucs)
        mean_loss = float(np.mean(fold_best_val_losses))
        auc_std = float(np.std(np.asarray(fold_val_aucs, dtype=np.float64))) if fold_val_aucs else float("nan")
        loss_std = (
            float(np.std(np.asarray(fold_best_val_losses, dtype=np.float64)))
            if fold_best_val_losses
            else float("nan")
        )
        mean_auc_str = f"{mean_auc:.4f}" if np.isfinite(mean_auc) else "nan"
        log_if_verbose_fn(
            f"[OOF ProtoSSM] {n_splits}-fold mean: val_auc={mean_auc_str} "
            f"best_val_loss={mean_loss:.4f} "
            f"val_auc_std={auc_std:.6f} best_val_loss_std={loss_std:.6f}"
        )
        # Calculate Global Strict AUC analogous to CatBoost
        y_true_flat = train_pack.labels.reshape(-1, n_classes)
        y_pred_flat = (1.0 / (1.0 + np.exp(-np.clip(oof_logits, -50.0, 50.0)))).reshape(-1, n_classes)
        valid_mask = train_pack.masks.reshape(-1)
        valid_mask = valid_mask * build_original_train_row_mask(
            train_pack.row_ids_2d.reshape(-1), original_train_row_ids
        ).astype(np.float32)
        global_auc = macro_mask_fast_auc_fn(y_true_flat, y_pred_flat, valid_mask)
        diag = masked_prob_stats_and_recall(y_true_flat, y_pred_flat, valid_mask, threshold=0.5)
        log_if_verbose_fn(
            f"[OOF ProtoSSM) Global macro_auc={global_auc:.4f} "
            f"| mean_prob={diag['mean_prob']:.4f} max_prob={diag['max_prob']:.4f} "
            f"recall_micro@0.5={diag['recall_micro']:.4f} recall_macro@0.5={diag['recall_macro']:.4f}"
        )

    return oof_logits, models


class ResidualSSM(nn.Module):
    """Lightweight second-pass SSM: concat(window embeddings, first-pass logits) -> additive logit correction."""

    def __init__(
        self,
        d_input: int,
        d_scores: int,
        n_classes: int,
        n_sites: int,
        *,
        d_model: int = 32,
        d_state: int = 4,
        n_windows: int = 12,
        dropout: float = 0.1,
        meta_dim: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes

        self.input_proj = nn.Sequential(
            nn.Linear(d_input + d_scores, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.site_emb = nn.Embedding(n_sites, meta_dim)
        self.hour_emb = nn.Embedding(24, meta_dim)
        self.meta_proj = nn.Linear(2 * meta_dim, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, n_windows, d_model) * 0.02)

        self.ssm_fwd = SelectiveSSM(d_model, d_state)
        self.ssm_bwd = SelectiveSSM(d_model, d_state)
        self.ssm_merge = nn.Linear(2 * d_model, d_model)
        self.ssm_norm = nn.LayerNorm(d_model)
        self.ssm_drop = nn.Dropout(dropout)
        self.output_head = nn.Linear(d_model, n_classes)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(
        self,
        emb: torch.Tensor,
        first_pass_scores: torch.Tensor,
        site_ids: torch.Tensor,
        hours: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-window correction in logit space (same shape as first-pass logits)."""
        _, t, _ = emb.shape
        x = torch.cat([emb, first_pass_scores], dim=-1)
        h = self.input_proj(x)
        site_e = self.site_emb(site_ids.clamp(0, self.site_emb.num_embeddings - 1))
        hour_e = self.hour_emb(hours.clamp(0, 23))
        meta = self.meta_proj(torch.cat([site_e, hour_e], dim=-1))
        h = h + meta.unsqueeze(1)
        h = h + self.pos_enc[:, :t, :]

        residual = h
        h_f = self.ssm_fwd(h)
        h_b = self.ssm_bwd(h.flip(1)).flip(1)
        h = self.ssm_merge(torch.cat([h_f, h_b], dim=-1))
        h = self.ssm_drop(h)
        h = self.ssm_norm(h + residual)
        return self.output_head(h)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _residual_ssm_logit_targets(
    labels: np.ndarray,
    first_pass_logits: np.ndarray,
    *,
    blend_w: float,
    label_eps: float,
) -> np.ndarray:
    """Build logit-space residual targets r = logit(y_clipped) - z with z = clip(fp_logit * blend_w, [-50, 50])."""
    bw = float(blend_w)
    z = np.clip(first_pass_logits.astype(np.float64) * bw, -50.0, 50.0)
    eps = float(label_eps)
    y = np.clip(labels.astype(np.float64), eps, 1.0 - eps)
    logit_y = np.log(y / (1.0 - y))
    return (logit_y - z).astype(np.float32)


def _residual_ssm_regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    mask_loss: bool,
    loss_type: str,
    smooth_l1_beta: float,
) -> torch.Tensor:
    """Masked or full-batch regression loss for ResidualSSM (MSE or SmoothL1 / Huber-style)."""
    lt = str(loss_type).strip().lower()
    if lt == "mse":
        elem = (pred - target) ** 2
    elif lt in ("smooth_l1", "huber"):
        elem = F.smooth_l1_loss(
            pred,
            target,
            reduction="none",
            beta=float(smooth_l1_beta),
        )
    else:
        raise ValueError(
            f"Unsupported residual_ssm.loss_type={loss_type!r}; use 'mse' or 'smooth_l1'."
        )
    if mask_loss:
        return (elem * mask).sum() / (mask.sum() * pred.shape[-1] + 1e-9)
    return elem.mean()


def train_residual_ssm_models(
    train_pack: PackedSetProtocol,
    first_pass_logits: np.ndarray,
    *,
    cfg: type[BaseCFG],
    device: torch.device,
    n_windows: int,
    blend_w: float,
    n_sites: int,
    n_classes: int,
    list_group_oof_splits_fn: Callable[[PackedSetProtocol, int], list[tuple[np.ndarray, np.ndarray]]],
    log_if_verbose_fn: Callable[..., None],
) -> tuple[list[ResidualSSM], list[float]]:
    """Train independent ResidualSSM models for proper OOF validation."""
    rcfg = cfg.residual_ssm
    n_splits = min(cfg.oof_n_splits, len(set(train_pack.groups.tolist())))
    if n_splits < 2:
        raise ValueError("Not enough unique groups for residual OOF.")
    fold_splits = list_group_oof_splits_fn(train_pack, n_splits)

    labels = train_pack.labels.astype(np.float32)
    masks = train_pack.masks.astype(np.float32)
    bw = float(blend_w)
    full_residuals = _residual_ssm_logit_targets(
        labels,
        first_pass_logits,
        blend_w=bw,
        label_eps=float(rcfg.label_eps),
    )

    res_models: list[ResidualSSM] = []
    fold_best_val_losses: list[float] = []
    use_mask = bool(rcfg.mask_loss)
    loss_lt = str(rcfg.loss_type).strip().lower()
    loss_beta = float(rcfg.smooth_l1_beta)
    log_if_verbose_fn(
        f"[residual] Starting 5-fold cross-training (logit targets, mask_loss={use_mask}, "
        f"loss={loss_lt}, smooth_l1_beta={loss_beta})..."
    )

    for fold_i, (train_idx, val_idx) in enumerate(fold_splits):
        model = ResidualSSM(
            d_input=train_pack.emb.shape[-1],
            d_scores=n_classes,
            n_classes=n_classes,
            n_sites=n_sites,
            d_model=rcfg.d_model,
            d_state=rcfg.d_state,
            n_windows=n_windows,
            dropout=rcfg.dropout,
            meta_dim=rcfg.meta_dim,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=rcfg.lr, weight_decay=rcfg.weight_decay)

        emb_tr = torch.tensor(train_pack.emb[train_idx], dtype=torch.float32, device=device)
        fp_tr = torch.tensor(first_pass_logits[train_idx], dtype=torch.float32, device=device)
        res_tr = torch.tensor(full_residuals[train_idx], dtype=torch.float32, device=device)
        m_tr = torch.tensor(masks[train_idx], dtype=torch.float32, device=device)
        site_tr = torch.tensor(train_pack.site_ids[train_idx], dtype=torch.long, device=device)
        hour_tr = torch.tensor(train_pack.hour_ids[train_idx], dtype=torch.long, device=device)

        emb_va = torch.tensor(train_pack.emb[val_idx], dtype=torch.float32, device=device)
        fp_va = torch.tensor(first_pass_logits[val_idx], dtype=torch.float32, device=device)
        res_va = torch.tensor(full_residuals[val_idx], dtype=torch.float32, device=device)
        m_va = torch.tensor(masks[val_idx], dtype=torch.float32, device=device)
        site_va = torch.tensor(train_pack.site_ids[val_idx], dtype=torch.long, device=device)
        hour_va = torch.tensor(train_pack.hour_ids[val_idx], dtype=torch.long, device=device)

        best_val_loss = float("inf")
        best_state = None
        patience = rcfg.patience
        p_count = 0

        for _epoch in range(1, rcfg.n_epochs + 1):
            model.train()
            optimizer.zero_grad()
            pred = model(emb_tr, fp_tr, site_tr, hour_tr)
            loss = _residual_ssm_regression_loss(
                pred,
                res_tr,
                m_tr,
                mask_loss=use_mask,
                loss_type=loss_lt,
                smooth_l1_beta=loss_beta,
            )
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                v_pred = model(emb_va, fp_va, site_va, hour_va)
                v_loss = float(
                    _residual_ssm_regression_loss(
                        v_pred,
                        res_va,
                        m_va,
                        mask_loss=use_mask,
                        loss_type=loss_lt,
                        smooth_l1_beta=loss_beta,
                    ).item()
                )

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                p_count = 0
            else:
                p_count += 1

            if p_count >= patience:
                break

        model.load_state_dict(best_state)
        res_models.append(model.cpu())
        fold_best_val_losses.append(float(best_val_loss))

    return res_models, fold_best_val_losses


def apply_residual_ssm_probs_oof(
    train_pack: PackedSetProtocol,
    first_pass_logits: np.ndarray,
    res_models: list[ResidualSSM],
    *,
    device: torch.device,
    correction_weight: float = 0.3,
    list_group_oof_splits_fn: Callable[[PackedSetProtocol, int], list[tuple[np.ndarray, np.ndarray]]],
) -> np.ndarray:
    """Apply fold-specific ResidualSSM models; correction is added in logit space then sigmoid."""
    n_splits = len(res_models)
    fold_splits = list_group_oof_splits_fn(train_pack, n_splits)
    n_files, nw, nc = first_pass_logits.shape

    oof_final_probs = np.zeros((n_files, nw, nc), dtype=np.float32)

    for fold_i, (_, val_idx) in enumerate(fold_splits):
        model = res_models[fold_i].to(device).eval()

        emb_va = torch.tensor(train_pack.emb[val_idx], dtype=torch.float32, device=device)
        fp_va = torch.tensor(first_pass_logits[val_idx], dtype=torch.float32, device=device)
        site_va = torch.tensor(train_pack.site_ids[val_idx], dtype=torch.long, device=device)
        hour_va = torch.tensor(train_pack.hour_ids[val_idx], dtype=torch.long, device=device)

        with torch.no_grad():
            corr_va = model(emb_va, fp_va, site_va, hour_va).cpu().numpy()

        corrected_z = first_pass_logits[val_idx] + correction_weight * corr_va
        oof_final_probs[val_idx] = 1.0 / (1.0 + np.exp(-np.clip(corrected_z, -50.0, 50.0)))
        model.cpu()

    return oof_final_probs


def apply_residual_ssm_probs_inference(
    pack: PackedSetProtocol,
    first_pass_logits: np.ndarray,
    res_models: list[ResidualSSM],
    *,
    device: torch.device,
    correction_weight: float = 0.3,
) -> np.ndarray:
    """Aggregate fold logit corrections on unseen data, then add in logit space and sigmoid."""
    emb = torch.tensor(pack.emb, dtype=torch.float32, device=device)
    fp = torch.tensor(np.asarray(first_pass_logits, dtype=np.float32), dtype=torch.float32, device=device)
    site = torch.tensor(pack.site_ids, dtype=torch.long, device=device)
    hour = torch.tensor(pack.hour_ids, dtype=torch.long, device=device)

    fold_corrs: list[np.ndarray] = []
    for model in res_models:
        model.to(device).eval()
        with torch.no_grad():
            c = model(emb, fp, site, hour).cpu().numpy()
            fold_corrs.append(c.astype(np.float32))
        model.cpu()

    if not fold_corrs:
        raise RuntimeError("Residual inference requires at least one fold model.")
    corr_arr = np.stack(fold_corrs, axis=0)  # (F, N, W, C)
    mean_corr = corr_arr.mean(axis=0).astype(np.float32)

    corrected_z = first_pass_logits + correction_weight * mean_corr
    return 1.0 / (1.0 + np.exp(-np.clip(corrected_z, -50.0, 50.0)))
