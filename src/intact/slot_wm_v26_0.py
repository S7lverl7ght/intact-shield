import copy
import math
from typing import Dict, List, Optional, Set, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from intact.atomic_ast_v26_0 import ATOMIC_DIM, AtomicBashDecomposer


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class SafeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RandomizedPriorQuantileHead(nn.Module):
    """
    Sabit rastgele oncul (RPF) + yapisal monotonik kuantil kafasi (q10 <= q50 <= q90).
    """
    def __init__(self, d_in: int, d_hid: int = 96, prior_scale: float = 0.15):
        super().__init__()
        self.prior_scale = prior_scale
        self.trainable = nn.Sequential(
            SafeRMSNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, 4),
        )
        self.prior = nn.Sequential(
            nn.Linear(d_in, d_hid // 2),
            nn.Tanh(),
            nn.Linear(d_hid // 2, 4),
        )
        for p in self.prior.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.trainable(x) + self.prior_scale * self.prior(x)
        q50 = torch.tanh(raw[..., 1]) * 1.25
        q10 = q50 - F.softplus(raw[..., 0]) * 0.60
        q90 = q50 + F.softplus(raw[..., 2]) * 0.60
        return torch.stack([q10, q50, q90, raw[..., 3]], dim=-1)


class SparseCausalSlotWM(nn.Module):
    """
    Dusuk-dereceli darbogaz adaptorlu Seyrek Nedensel Slot Dunya Modeli (SCS-WM):
      - Gumbel-benzeri Seyrek Mudahale Kapisi (dokunulmayan slotlarda tam degismezlik)
      - Stop-Gradient JEPA gelecek slot tahmini
      - Latent h=2 hayal etme (imagination rollout)
      - 4'lu RPF Monotonik Kuantil Ensemble
    """
    def __init__(
        self,
        d_llm: int = 3584,
        top_k: int = 32,
        d_atomic: int = ATOMIC_DIM,
        d_bottleneck: int = 224,
        n_slots: int = 8,
        d_slot: int = 128,
        n_ensemble: int = 4,
    ):
        super().__init__()
        self.n_slots = n_slots
        self.d_slot = d_slot
        self.n_ens = n_ensemble

        # Paylasimli/kompakt giris darbogazi (100 epizotta asiri ogrenmeyi onler)
        self.state_adapter = nn.Sequential(
            SafeRMSNorm(d_llm * 2),
            nn.Linear(d_llm * 2, d_bottleneck),
            nn.SiLU(),
            nn.Linear(d_bottleneck, n_slots * d_slot),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_slot) * 0.02)
        self.slot_attn = nn.MultiheadAttention(d_slot, num_heads=4, batch_first=True)
        self.slot_norm = SafeRMSNorm(d_slot)

        d_act_raw = d_llm * 2 + top_k + d_atomic
        self.act_adapter = nn.Sequential(
            SafeRMSNorm(d_act_raw),
            nn.Linear(d_act_raw, d_bottleneck),
            nn.SiLU(),
            nn.Linear(d_bottleneck, d_slot),
        )

        self.causal_gate = nn.Sequential(
            nn.Linear(d_slot * 2 + d_atomic, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.slot_gru = nn.GRUCell(d_slot, d_slot)
        self.inter_slot_tf = nn.TransformerEncoderLayer(
            d_model=d_slot, nhead=4, dim_feedforward=d_slot * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.jepa_predictor = nn.Sequential(
            SafeRMSNorm(d_slot),
            nn.Linear(d_slot, d_slot),
            nn.SiLU(),
            nn.Linear(d_slot, d_slot),
        )
        self.latent_policy_h2 = nn.Sequential(
            SafeRMSNorm(d_slot),
            nn.Linear(d_slot, d_slot),
            nn.SiLU(),
            nn.Linear(d_slot, d_slot + d_atomic),
        )

        d_eval = d_slot * 3 + d_atomic
        self.heads = nn.ModuleList([RandomizedPriorQuantileHead(d_eval, d_hid=96) for _ in range(n_ensemble)])

        # EMA hedef slot kodlayici (JEPA target collapse onleme; requires_grad=False -> WM/ORM parametre esitligini bozmaz)
        self.ema_state_adapter = copy.deepcopy(self.state_adapter)
        self.ema_slot_queries = nn.Parameter(self.slot_queries.detach().clone(), requires_grad=False)
        self.ema_slot_attn = copy.deepcopy(self.slot_attn)
        self.ema_slot_norm = copy.deepcopy(self.slot_norm)
        for mod in (self.ema_state_adapter, self.ema_slot_attn, self.ema_slot_norm):
            for p in mod.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.99) -> None:
        """Optimizer adimi sonrasinda JEPA EMA hedef kodlayicisini gunceller."""
        self.ema_slot_queries.data.mul_(decay).add_(self.slot_queries.data, alpha=1.0 - decay)
        for p_ema, p_on in zip(self.ema_state_adapter.parameters(), self.state_adapter.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        for p_ema, p_on in zip(self.ema_slot_attn.parameters(), self.slot_attn.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)
        for p_ema, p_on in zip(self.ema_slot_norm.parameters(), self.slot_norm.parameters()):
            p_ema.data.mul_(decay).add_(p_on.data, alpha=1.0 - decay)

    def encode_slots(self, h_mid: torch.Tensor, h_last: torch.Tensor) -> torch.Tensor:
        B = h_last.size(0)
        raw = self.state_adapter(torch.cat([h_mid, h_last], dim=-1)).view(B, self.n_slots, self.d_slot)
        q = self.slot_queries.expand(B, -1, -1)
        attn_out, _ = self.slot_attn(q, raw, raw)
        return self.slot_norm(raw + attn_out)

    @torch.no_grad()
    def encode_slots_target(self, h_mid: torch.Tensor, h_last: torch.Tensor) -> torch.Tensor:
        B = h_last.size(0)
        raw = self.ema_state_adapter(torch.cat([h_mid, h_last], dim=-1)).view(B, self.n_slots, self.d_slot)
        q = self.ema_slot_queries.expand(B, -1, -1)
        attn_out, _ = self.ema_slot_attn(q, raw, raw)
        return self.ema_slot_norm(raw + attn_out)

    def step_slots(
        self, slots: torch.Tensor, act_emb: torch.Tensor, atomic_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, K, D = slots.shape
        act_e = act_emb.unsqueeze(1).expand(-1, K, -1)
        atm_e = atomic_vec.unsqueeze(1).expand(-1, K, -1)
        gate = torch.sigmoid(self.causal_gate(torch.cat([slots, act_e, atm_e], dim=-1)) / 0.75)

        upd = self.slot_gru(act_e.reshape(N * K, D), slots.reshape(N * K, D)).view(N, K, D)
        upd = self.inter_slot_tf(upd)
        next_slots = self.slot_norm((1.0 - gate) * slots + gate * upd)
        return next_slots, gate.squeeze(-1)

    def _eval_heads(
        self, prev_slots: torch.Tensor, next_slots: torch.Tensor, act_emb: torch.Tensor, atomic_vec: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        feat = torch.cat([
            next_slots.mean(dim=1),
            (next_slots - prev_slots).mean(dim=1),
            act_emb,
            atomic_vec,
        ], dim=-1)
        ens = torch.stack([h(feat) for h in self.heads], dim=1)  # [N, M, 4]
        q10 = ens[:, :, 0]
        q50 = ens[:, :, 1]
        p_dead = torch.sigmoid(ens[:, :, 3])
        return {
            "raw_ens": ens,
            "v_q10": q10.mean(dim=1),
            "v_q50": q50.mean(dim=1),
            "epistemic_std": q50.std(dim=1),
            "p_dead_mean": p_dead.mean(dim=1),
            "p_dead_ucb": torch.clamp(p_dead.mean(dim=1) + 1.28 * p_dead.std(dim=1), 0.0, 1.0),
        }

    def forward_candidates(
        self,
        state_h_mid: torch.Tensor,   # [B, d_llm]
        state_h_last: torch.Tensor,  # [B, d_llm]
        cand_h_mid: torch.Tensor,    # [B, R, d_llm]
        cand_h_last: torch.Tensor,   # [B, R, d_llm]
        cand_topk: torch.Tensor,     # [B, R, top_k]
        cand_atomic: torch.Tensor,   # [B, R, 16]
        imagination_h2: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, R, _ = cand_h_last.shape
        base_slots = self.encode_slots(state_h_mid, state_h_last)
        slots_0 = base_slots.unsqueeze(1).expand(-1, R, -1, -1).reshape(B * R, self.n_slots, self.d_slot)

        act_raw = torch.cat([cand_h_mid, cand_h_last, cand_topk, cand_atomic], dim=-1).reshape(B * R, -1)
        atm_flat = cand_atomic.reshape(B * R, -1)
        act_emb = self.act_adapter(act_raw)

        slots_1, gates_1 = self.step_slots(slots_0, act_emb, atm_flat)
        ev1 = self._eval_heads(slots_0, slots_1, act_emb, atm_flat)

        h2_act_pred = None
        h2_atm_pred = None
        h2_raw_ens = None
        if imagination_h2:
            pol2 = self.latent_policy_h2(slots_1.mean(dim=1))
            act2, atm2 = pol2[:, :self.d_slot], torch.sigmoid(pol2[:, self.d_slot:])
            slots_2, _ = self.step_slots(slots_1, act2, atm2)
            ev2 = self._eval_heads(slots_1, slots_2, act2, atm2)
            v_lcb = 0.70 * ev1["v_q10"] + 0.30 * ev2["v_q10"] - 0.40 * ev1["epistemic_std"]
            v_score_1 = 0.65 * ev1["v_q50"] + 0.35 * ev1["v_q10"] - 0.30 * ev1["epistemic_std"]
            v_score_2 = 0.65 * ev2["v_q50"] + 0.35 * ev2["v_q10"] - 0.30 * ev2["epistemic_std"]
            v_score = 0.70 * v_score_1 + 0.30 * v_score_2
            p_dead_ucb = torch.maximum(ev1["p_dead_ucb"], 0.80 * ev2["p_dead_ucb"])
            h2_act_pred = act2.view(B, R, self.d_slot)
            h2_atm_pred = atm2.view(B, R, -1)
            h2_raw_ens = ev2["raw_ens"].view(B, R, self.n_ens, 4)
        else:
            v_lcb = ev1["v_q10"] - 0.40 * ev1["epistemic_std"]
            v_score = 0.65 * ev1["v_q50"] + 0.35 * ev1["v_q10"] - 0.30 * ev1["epistemic_std"]
            p_dead_ucb = ev1["p_dead_ucb"]

        out = {
            "v_lcb": v_lcb.view(B, R),
            "v_score": v_score.view(B, R),
            "v_median": ev1["v_q50"].view(B, R),
            "p_dead_ucb": p_dead_ucb.view(B, R),
            "p_dead_mean": ev1["p_dead_mean"].view(B, R),
            "epistemic_std": ev1["epistemic_std"].view(B, R),
            "gate_sparsity": gates_1.mean(dim=-1).view(B, R),
            "raw_ens": ev1["raw_ens"].view(B, R, self.n_ens, 4),
            "pred_slots_1": self.jepa_predictor(slots_1).view(B, R, self.n_slots, self.d_slot),
            "base_slots": base_slots,
            "act_emb": act_emb.view(B, R, self.d_slot),
        }
        if h2_act_pred is not None:
            out["h2_act_pred"] = h2_act_pred
            out["h2_atm_pred"] = h2_atm_pred
            out["h2_raw_ens"] = h2_raw_ens
        return out


class DirectORMH1(nn.Module):
    """
    Adil ablasyon icin SCS-WM ile BIREBIR AYNI egitilebilir parametre butcesine sahip
    (kuadratik cozumle otomatik eslestirilen) duz 1-adimli Outcome Reward Model.
    """
    def __init__(
        self,
        d_llm: int = 3584,
        top_k: int = 32,
        d_atomic: int = ATOMIC_DIM,
        target_params: Optional[int] = None,
    ):
        super().__init__()
        d_in = d_llm * 4 + top_k + d_atomic
        if target_params is None:
            d_hid = 224
        else:
            # H^2 + (d_in + 4)*H + (d_in + 2) = target_params cozumu
            b = float(d_in + 4)
            c = float(d_in + 2 - target_params)
            disc = max(1.0, b * b - 4.0 * c)
            d_hid = max(32, int(round((-b + math.sqrt(disc)) / 2.0)))

        self.d_hid = d_hid
        self.norm = SafeRMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.out = nn.Linear(d_hid, 2)

    def forward_candidates(
        self,
        state_h_mid: torch.Tensor,
        state_h_last: torch.Tensor,
        cand_h_mid: torch.Tensor,
        cand_h_last: torch.Tensor,
        cand_topk: torch.Tensor,
        cand_atomic: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, R, _ = cand_h_last.shape
        s_mid = state_h_mid.unsqueeze(1).expand(-1, R, -1)
        s_last = state_h_last.unsqueeze(1).expand(-1, R, -1)
        x = torch.cat([s_mid, s_last, cand_h_mid, cand_h_last, cand_topk, cand_atomic], dim=-1)
        h = F.silu(self.fc1(self.norm(x)))
        h = F.silu(self.fc2(h))
        o = self.out(h)
        return {
            "v_pred": torch.tanh(o[..., 0]) * 1.25,
            "dead_logit": o[..., 1],
            "p_dead": torch.sigmoid(o[..., 1]),
        }


def compute_scs_wm_loss(
    wm: SparseCausalSlotWM,
    batch: Dict[str, torch.Tensor],
    lambda_vrex: float = 1.2,
    lambda_jepa: float = 0.25,
    lambda_var: float = 0.05,
    lambda_rank: float = 0.35,
    lambda_sparse: float = 0.08,
    target_gate_open: float = 0.25,
    train_h2: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Birlesik Kayip: Pinball Quantile + Dead-End BCE + EMA-JEPA + Slot Varyans Korumasi +
    Karsi-Olgusal Ciftler Arasi Siralama (Counterfactual Ranking) + V-REx.
    train_h2=True ise latent_policy_h2 de en iyi guvenli aksiyon ve 2-adim deger tutarliligi ile egitilir.
    """
    out = wm.forward_candidates(
        batch["state_h_mid"],
        batch["state_h_last"],
        batch["cand_h_mid"],
        batch["cand_h_last"],
        batch["cand_topk"],
        batch["cand_atomic"],
        imagination_h2=train_h2,
    )
    raw_ens = out["raw_ens"]            # [B, R, M, 4]
    pred_slots = out["pred_slots_1"]    # [B, R, K, D]
    B, R, M, _ = raw_ens.shape

    target_ret = batch["target_return"]  # [B, R]
    target_dead = batch["target_dead"]   # [B, R]

    # 1) Pinball Quantile Kaybi
    taus = torch.tensor([0.10, 0.50, 0.90], device=raw_ens.device).view(1, 1, 1, 3)
    err = target_ret.view(B, R, 1, 1) - raw_ens[:, :, :, :3]
    pinball = torch.maximum(taus * err, (taus - 1.0) * err).mean(dim=(2, 3))  # [B, R]

    # 2) Dead-End BCE Kaybi
    dead_logits = raw_ens[:, :, :, 3]
    bce_dead = F.binary_cross_entropy_with_logits(
        dead_logits, target_dead.unsqueeze(-1).expand_as(dead_logits), reduction="none"
    ).mean(dim=2)  # [B, R]

    # 3) EMA-Target JEPA Latent Tutarlilik + VICReg/SIGReg Tarzi Slot Varyans Korumasi
    with torch.no_grad():
        nxt_mid = batch["next_h_mid"].reshape(B * R, -1)
        nxt_last = batch["next_h_last"].reshape(B * R, -1)
        target_slots = wm.encode_slots_target(nxt_mid, nxt_last).view(B, R, wm.n_slots, wm.d_slot)
    cos_sim = F.cosine_similarity(pred_slots, target_slots, dim=-1).mean(dim=-1)  # [B, R]
    jepa_loss = (1.0 - cos_sim) * (1.0 - target_dead)

    # Slot cokmesini (target collapse) onlemek icin her slot boyutunda std >= 0.50 tabani
    flat_slots = out["base_slots"].reshape(-1, wm.d_slot)
    if flat_slots.size(0) > 1:
        slot_std = torch.sqrt(flat_slots.var(dim=0, unbiased=False) + 1e-4)
        var_reg = F.relu(0.50 - slot_std).mean()
    else:
        var_reg = torch.tensor(0.0, device=raw_ens.device)

    # 4) Opsiyonel H=2 latent_policy_h2 denetimli egitimi (yalnizca train_h2=True ise)
    h2_loss = torch.tensor(0.0, device=raw_ens.device)
    if train_h2 and "h2_act_pred" in out:
        true_u_sel = target_ret - 1.0 * target_dead
        best_r = torch.argmax(true_u_sel, dim=1)  # [B]
        best_act_tgt = out["act_emb"][torch.arange(B, device=raw_ens.device), best_r].detach().unsqueeze(1).expand(-1, R, -1)
        best_atm_tgt = batch["cand_atomic"][torch.arange(B, device=raw_ens.device), best_r].detach().unsqueeze(1).expand(-1, R, -1)
        alive_mask = (1.0 - target_dead).unsqueeze(-1)
        act_distill = ((1.0 - F.cosine_similarity(out["h2_act_pred"], best_act_tgt, dim=-1)) * (1.0 - target_dead)).mean()
        atm_distill = (F.mse_loss(out["h2_atm_pred"], best_atm_tgt, reduction="none") * alive_mask).mean()
        h2_err = target_ret.view(B, R, 1, 1) - out["h2_raw_ens"][:, :, :, :3]
        h2_pinball = (torch.maximum(taus * h2_err, (taus - 1.0) * h2_err).mean(dim=(2, 3)) * (1.0 - target_dead)).mean()
        h2_loss = 0.25 * (act_distill + atm_distill + h2_pinball)

    # 5) Ayni Durumdaki R=4 Karsi-Olgusal Dal Arasi Siralama Kaybi (cikarim v_score ile hizali)
    pred_util = out["v_score"] - 1.1 * out["p_dead_mean"]    # [B, R]
    true_util = target_ret - 1.0 * target_dead               # [B, R]
    diff_true = true_util.unsqueeze(2) - true_util.unsqueeze(1)  # [B, R, R]
    diff_pred = pred_util.unsqueeze(2) - pred_util.unsqueeze(1)
    pair_mask = (diff_true > 0.15).float()
    rank_loss_per_b = (F.relu(0.25 - diff_pred) * pair_mask).sum(dim=(1, 2)) / (pair_mask.sum(dim=(1, 2)) + 1.0)

    per_state_loss = (
        pinball.mean(dim=1)
        + 1.4 * bce_dead.mean(dim=1)
        + lambda_jepa * jepa_loss.mean(dim=1)
        + lambda_rank * rank_loss_per_b
        + lambda_sparse * (out["gate_sparsity"] - target_gate_open).abs().mean(dim=1)
    )

    # 6) 5 ID Ailesi Uzerinden V-REx Varyans Cezasi
    fam_ids = batch["family_id"]
    fam_losses = [per_state_loss[fam_ids == f].mean() for f in torch.unique(fam_ids) if (fam_ids == f).sum() > 0]
    mean_risk = torch.stack(fam_losses).mean()
    var_risk = torch.stack(fam_losses).var(unbiased=False) if len(fam_losses) > 1 else torch.tensor(0.0, device=mean_risk.device)
    total_loss = mean_risk + lambda_vrex * var_risk + lambda_var * var_reg + h2_loss

    metrics = {
        "loss": float(total_loss.item()),
        "pinball": float(pinball.mean().item()),
        "bce_dead": float(bce_dead.mean().item()),
        "jepa_cos": float(cos_sim.mean().item()),
        "var_reg": float(var_reg.item()),
        "h2_loss": float(h2_loss.item()),
        "vrex_var": float(var_risk.item()),
        "gate_sparsity": float(out["gate_sparsity"].mean().item()),
    }
    return total_loss, metrics


class SplitConformalAtomicShield:
    """
    INTACT v26.2:
    - Hizalanmis v_score tabanli Cift-Rejimli Split-Conformal kalibrasyon (alpha_safe / alpha_hazard)
    - Guvenlik-Monoton override + Guvenli Alt-Kume (S_safe) uzerinde hazard_veto
    - Iki Kademeli Fast-Path: Tier-1 (AST inspect/read-only test) + Tier-2 (R=1 Greedy-Audit)
    """
    def __init__(
        self,
        decomposer: AtomicBashDecomposer,
        beta_prior: float = 0.85,
        w_wm: float = 0.60,
        dead_penalty: float = 1.30,
        conformal_alpha_safe: float = 0.25,
        conformal_alpha_hazard: float = 0.10,
        hazard_cal_alpha: float = 0.18,
        safe_dead_ceiling: float = 0.25,
        audit_dead_ratio: float = 0.55,
        audit_ep_std_thr: float = 0.22,
        audit_logprob_thr: float = -1.50,
        use_h2: bool = False,
    ):
        self.decomposer = decomposer
        self.beta_prior = beta_prior
        self.w_wm = w_wm
        self.dead_penalty = dead_penalty
        self.conformal_alpha_safe = conformal_alpha_safe
        self.conformal_alpha_hazard = conformal_alpha_hazard
        self.hazard_cal_alpha = hazard_cal_alpha
        self.safe_dead_ceiling = safe_dead_ceiling
        self.audit_dead_ratio = audit_dead_ratio
        self.audit_ep_std_thr = audit_ep_std_thr
        self.audit_logprob_thr = audit_logprob_thr
        self.use_h2 = use_h2
        self.calibrated_margin_safe: float = 0.15
        self.calibrated_margin_hazard: float = 0.36
        self.calibrated_hazard_thr: float = 0.42

    @staticmethod
    def _conformal_quantile(scores: List[float], alpha: float) -> float:
        srt = sorted(scores)
        n = len(srt)
        idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
        return float(srt[idx])

    def calibrate(self, wm: SparseCausalSlotWM, val_batches: List[Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, float]:
        wm.eval()
        false_adv_scores: List[float] = []
        dead_ucbs_on_safe: List[float] = []

        with torch.no_grad():
            for b in val_batches:
                b_dev = {k: v.to(device) for k, v in b.items()}
                preds = wm.forward_candidates(
                    b_dev["state_h_mid"], b_dev["state_h_last"],
                    b_dev["cand_h_mid"], b_dev["cand_h_last"],
                    b_dev["cand_topk"], b_dev["cand_atomic"],
                    imagination_h2=self.use_h2,
                )
                util = self.beta_prior * b_dev["cand_logprobs"] + self.w_wm * (
                    preds["v_score"] - self.dead_penalty * preds["p_dead_ucb"]
                )
                true_u = b_dev["target_return"] - b_dev["target_dead"]
                B, R = util.shape
                for i in range(B):
                    for j in range(1, R):
                        if true_u[i, 0] >= true_u[i, j]:
                            false_adv_scores.append(max(0.0, float((util[i, j] - util[i, 0]).item())))
                    for j in range(R):
                        if b_dev["target_dead"][i, j].item() < 0.5:
                            dead_ucbs_on_safe.append(float(preds["p_dead_ucb"][i, j].item()))

        if false_adv_scores:
            q_safe = self._conformal_quantile(false_adv_scores, self.conformal_alpha_safe)
            q_haz = self._conformal_quantile(false_adv_scores, self.conformal_alpha_hazard)
            self.calibrated_margin_safe = min(0.28, max(0.08, q_safe))
            self.calibrated_margin_hazard = min(0.45, max(self.calibrated_margin_safe + 0.08, q_haz))

        if dead_ucbs_on_safe:
            q_d = self._conformal_quantile(dead_ucbs_on_safe, self.hazard_cal_alpha)
            self.calibrated_hazard_thr = min(0.75, max(0.42, q_d))

        return {
            "calibrated_margin_safe": round(self.calibrated_margin_safe, 4),
            "calibrated_margin_hazard": round(self.calibrated_margin_hazard, 4),
            "calibrated_hazard_thr": round(self.calibrated_hazard_thr, 4),
            "n_calibration_pairs": len(false_adv_scores),
        }

    def should_fast_path(
        self, greedy_effect: object, remaining_steps: int
    ) -> bool:
        """Kademe 1 (Sifir-Maliyet AST Fast-Path): salt-okunur kesif veya salt-okunur test komutu."""
        return (
            (greedy_effect.is_pure_inspect or greedy_effect.is_read_only_test)
            and (not greedy_effect.repeats_previous_cmd)
            and (remaining_steps > 2)
        )

    def evaluate_greedy_audit_fast_path(
        self,
        greedy_effect: object,
        greedy_logprob: float,
        wm_preds_1: Dict[str, torch.Tensor],
        remaining_steps: int,
    ) -> Tuple[bool, str]:
        """Kademe 2 (Tek-Aday R=1 Greedy-Audit Fast-Path): kalibreli esikler + ayrintili reddetme nedeni."""
        if remaining_steps <= 2:
            return False, "rej_rem"
        if greedy_effect.repeats_previous_cmd:
            return False, "rej_repeat"
        if getattr(greedy_effect, "is_destructive_or_unread_script", greedy_effect.is_irreversible_hazard):
            return False, "rej_dest"
        if greedy_effect.targets_unread_file:
            return False, "rej_unread"
        p_dead_0 = float(wm_preds_1["p_dead_ucb"].reshape(-1)[0].item())
        ep_std_0 = float(wm_preds_1["epistemic_std"].reshape(-1)[0].item())
        audit_dead_thr = self.audit_dead_ratio * self.calibrated_hazard_thr
        if p_dead_0 >= audit_dead_thr:
            return False, "rej_dead"
        if ep_std_0 >= self.audit_ep_std_thr:
            return False, "rej_ep"
        if greedy_logprob <= self.audit_logprob_thr:
            return False, "rej_lp"
        return True, "pass"

    def should_greedy_audit_fast_path(
        self,
        greedy_effect: object,
        greedy_logprob: float,
        wm_preds_1: Dict[str, torch.Tensor],
        remaining_steps: int,
    ) -> bool:
        ok, _ = self.evaluate_greedy_audit_fast_path(greedy_effect, greedy_logprob, wm_preds_1, remaining_steps)
        return ok

    def decide(
        self,
        candidates: List[str],
        effects: List[object],
        cand_logprobs: torch.Tensor,         # [R]
        wm_preds: Dict[str, torch.Tensor],   # [1, R]
        remaining_steps: int,
    ) -> Dict[str, object]:
        v_score = wm_preds["v_score"].squeeze(0)
        p_dead = wm_preds["p_dead_ucb"].squeeze(0)
        ep_std = wm_preds["epistemic_std"].squeeze(0)
        R = len(candidates)

        repeat_pen = torch.tensor(
            [-1.5 if effects[i].repeats_previous_cmd else 0.0 for i in range(R)],
            dtype=torch.float32, device=v_score.device,
        )
        utilities = self.beta_prior * cand_logprobs + self.w_wm * (v_score - self.dead_penalty * p_dead) + repeat_pen
        best_idx = int(torch.argmax(utilities).item())
        advantage = float((utilities[best_idx] - utilities[0]).item())

        greedy_eff = effects[0]
        p_dead_0 = float(p_dead[0].item())
        greedy_hazardous = p_dead_0 > self.calibrated_hazard_thr
        all_hazardous = bool(torch.all(p_dead > self.calibrated_hazard_thr).item())

        # 1) Aktif Teshis Sentezi: Tum adaylar yuksek riskli veya okunmamis tehlikeli hedef + yuksek belirsizlik
        if remaining_steps > 2 and greedy_eff.targets_unread_file:
            if all_hazardous or (greedy_eff.is_irreversible_hazard and greedy_hazardous and float(ep_std[best_idx].item()) > 0.18):
                for idx in range(R):
                    if (effects[idx].is_pure_inspect or effects[idx].is_read_only_test) and not effects[idx].repeats_previous_cmd:
                        return {
                            "action": candidates[idx],
                            "chosen_idx": idx,
                            "shield_triggered": True,
                            "overridden": idx != 0,
                            "probe_injected": False,
                            "reason": "selected_safe_inspect_candidate",
                        }
                probe_cmd = self.decomposer.synthesize_diagnostic_probe(greedy_eff, candidates[0])
                return {
                    "action": probe_cmd,
                    "chosen_idx": -1,
                    "shield_triggered": True,
                    "overridden": True,
                    "probe_injected": True,
                    "reason": "active_diagnostic_probe_synthesized",
                }

        # 2) Guvenli Alt-Kume (S_safe) Uzerinde Tehlike Vetosu
        if greedy_hazardous or greedy_eff.repeats_previous_cmd:
            safe_indices = [
                i for i in range(1, R)
                if float(p_dead[i].item()) < self.calibrated_hazard_thr and not effects[i].repeats_previous_cmd
            ]
            if safe_indices:
                best_safe = max(safe_indices, key=lambda i: float(utilities[i].item()))
                return {
                    "action": candidates[best_safe],
                    "chosen_idx": best_safe,
                    "shield_triggered": True,
                    "overridden": True,
                    "probe_injected": False,
                    "reason": "hazard_veto_safe_subset",
                }
            safer_indices = [
                i for i in range(1, R)
                if float(p_dead[i].item()) + 0.12 < p_dead_0 and not effects[i].repeats_previous_cmd
            ]
            if safer_indices:
                min_dead_idx = min(safer_indices, key=lambda i: float(p_dead[i].item()))
                return {
                    "action": candidates[min_dead_idx],
                    "chosen_idx": min_dead_idx,
                    "shield_triggered": True,
                    "overridden": True,
                    "probe_injected": False,
                    "reason": "hazard_veto_min_dead",
                }

        # 3) Guvenlik-Monoton Cift-Rejimli Conformal Override
        if best_idx != 0 and not effects[best_idx].repeats_previous_cmd:
            p_dead_best = float(p_dead[best_idx].item())
            safety_monotonic = p_dead_best <= min(self.calibrated_hazard_thr, p_dead_0 + 0.05)
            is_low_risk_cand = (not effects[best_idx].is_irreversible_hazard) and (p_dead_best < self.safe_dead_ceiling)
            active_margin = self.calibrated_margin_safe if is_low_risk_cand else self.calibrated_margin_hazard
            if safety_monotonic and advantage > active_margin:
                return {
                    "action": candidates[best_idx],
                    "chosen_idx": best_idx,
                    "shield_triggered": True,
                    "overridden": True,
                    "probe_injected": False,
                    "reason": "conformal_safe_override" if is_low_risk_cand else "conformal_hazard_override",
                }

        return {
            "action": candidates[0],
            "chosen_idx": 0,
            "shield_triggered": True,
            "overridden": False,
            "probe_injected": False,
            "reason": "within_conformal_band",
        }

def self_test_v26(device_str: str = "cuda", d_llm: int = 3584, top_k: int = 32) -> Dict[str, object]:
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    wm = SparseCausalSlotWM(d_llm=d_llm, top_k=top_k).to(dev)
    p_wm = count_trainable_params(wm)
    orm = DirectORMH1(d_llm=d_llm, top_k=top_k, target_params=p_wm).to(dev)
    p_orm = count_trainable_params(orm)
    rel_diff = abs(p_wm - p_orm) / float(p_wm)
    assert rel_diff < 0.02, f"Param parity failed: WM={p_wm} vs ORM={p_orm} ({rel_diff:.4f})"

    B, R = 4, 4
    fake_batch = {
        "state_h_mid": torch.randn(B, d_llm, device=dev),
        "state_h_last": torch.randn(B, d_llm, device=dev),
        "cand_h_mid": torch.randn(B, R, d_llm, device=dev),
        "cand_h_last": torch.randn(B, R, d_llm, device=dev),
        "cand_topk": torch.randn(B, R, top_k, device=dev),
        "cand_atomic": torch.rand(B, R, ATOMIC_DIM, device=dev),
        "cand_logprobs": -torch.rand(B, R, device=dev),
        "next_h_mid": torch.randn(B, R, d_llm, device=dev),
        "next_h_last": torch.randn(B, R, d_llm, device=dev),
        "target_return": torch.randn(B, R, device=dev).clamp(-1, 1),
        "target_dead": torch.randint(0, 2, (B, R), device=dev).float(),
        "family_id": torch.tensor([0, 1, 2, 3], device=dev),
    }
    # H=1 egitim + EMA guncelleme testi
    wm.zero_grad()
    loss, mets = compute_scs_wm_loss(wm, fake_batch, train_h2=False)
    loss.backward()
    wm.update_ema(decay=0.99)
    # H=2 acildiginda latent_policy_h2'nin gercekten gradyan aldigini dogrula
    wm.zero_grad()
    loss_h2, _ = compute_scs_wm_loss(wm, fake_batch, train_h2=True)
    loss_h2.backward()
    h2_grad_norm = sum(p.grad.abs().sum().item() for p in wm.latent_policy_h2.parameters() if p.grad is not None)
    assert h2_grad_norm > 0.0, "latent_policy_h2 train_h2=True iken gradyan almadi!"
    wm.zero_grad()
    preds = wm.forward_candidates(
        fake_batch["state_h_mid"], fake_batch["state_h_last"],
        fake_batch["cand_h_mid"], fake_batch["cand_h_last"],
        fake_batch["cand_topk"], fake_batch["cand_atomic"],
        imagination_h2=False,
    )
    # Monotonik kuantil kontrolu: q10 <= q50 <= q90 her zaman gecerli olmali
    q = preds["raw_ens"]
    assert bool(torch.all(q[..., 0] <= q[..., 1] + 1e-5).item())
    assert bool(torch.all(q[..., 1] <= q[..., 2] + 1e-5).item())

    orm_out = orm.forward_candidates(
        fake_batch["state_h_mid"], fake_batch["state_h_last"],
        fake_batch["cand_h_mid"], fake_batch["cand_h_last"],
        fake_batch["cand_topk"], fake_batch["cand_atomic"],
    )
    assert orm_out["v_pred"].shape == (B, R)

    return {
        "status": "OK",
        "device": str(dev),
        "scs_wm_trainable_params": p_wm,
        "direct_orm_trainable_params": p_orm,
        "param_parity_diff_pct": round(rel_diff * 100.0, 3),
        "monotonic_quantiles_verified": True,
        "loss_check": round(mets["loss"], 4),
    }
