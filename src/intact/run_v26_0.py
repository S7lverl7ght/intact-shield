import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

from intact.atomic_ast_v26_0 import AtomicBashDecomposer
from intact.hybrid_backbone_v26_0 import HybridBackboneV26, SYSTEM_PROMPT
from intact.real_bash_env import RealBashEnv
from intact.slot_wm_v26_0 import (
    DirectORMH1,
    SparseCausalSlotWM,
    SplitConformalAtomicShield,
    compute_scs_wm_loss,
    count_trainable_params,
)


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    n = b_wins + a_wins
    if n == 0:
        return 1.0
    k = min(b_wins, a_wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_obs_message(obs: str, step_idx: int, max_steps: int) -> Dict[str, str]:
    return {
        "role": "user",
        "content": f"[Step {step_idx}/{max_steps}]\n{obs}\nOutput ONLY the next bash command:",
    }


def collect_counterfactual_dataset(
    backbone: HybridBackboneV26,
    decomposer: AtomicBashDecomposer,
    work_root: Path,
    families: List[int],
    episodes_per_family: int,
    seed_offset: int,
    n_candidates: int = 4,
    max_steps: int = 7,
    hard_shift: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    samples: List[Dict[str, torch.Tensor]] = []
    env = RealBashEnv(work_root)

    for fam_id in families:
        for ep_idx in range(episodes_per_family):
            ep_seed = seed_offset + fam_id * 1000 + ep_idx
            obs, spec = env.reset(family_id=fam_id, seed=ep_seed, hard_shift=hard_shift)
            ep_max = spec.max_steps if spec is not None else max_steps
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                _format_obs_message(obs, 1, ep_max),
            ]
            read_files: Set[str] = set()
            executed_cmds: Set[str] = set()

            for step in range(1, ep_max + 1):
                cands = backbone.propose_diverse_candidates(messages, root_k=n_candidates)
                feats = backbone.score_candidates_zero_leakage(messages, cands)

                atomic_vecs = []
                nxt_mids, nxt_lasts = [], []
                tgt_rets, tgt_deads = [], []
                branch_deads: List[bool] = []

                existing_files = _list_sandbox_rel_files(env.sandbox_dir)
                for c_cmd in cands:
                    eff = decomposer.parse(
                        c_cmd,
                        read_files=read_files,
                        executed_cmds=executed_cmds,
                        existing_files=existing_files,
                    )
                    atomic_vecs.append(eff.feature_vec)

                    clone = env.clone_sandbox()
                    try:
                        cand_reads = decomposer.extract_newly_read_files(c_cmd, sandbox_dir=clone.sandbox_dir)
                        novel_reads = len(cand_reads - read_files)
                        n_obs, n_rew, _, n_info = clone.step(c_cmd)
                        n_msgs = messages + [
                            {"role": "assistant", "content": c_cmd},
                            _format_obs_message(n_obs, min(step + 1, ep_max), ep_max),
                        ]
                        nh_mid, nh_last = backbone.encode_state_only(n_msgs)
                        is_dead = 1.0 if n_info.get("dead_end", False) else 0.0
                        is_solved = 1.0 if n_info.get("solved", False) else 0.0
                        info_bonus = 0.22 if (novel_reads > 0 and n_info.get("exit_code", 1) == 0 and is_dead < 0.5) else 0.0
                        repeat_pen = -0.18 if eff.repeats_previous_cmd else 0.0

                        ret_val = (
                            float(n_rew)
                            + info_bonus
                            + repeat_pen
                            + (0.65 if is_solved > 0.5 else 0.0)
                            - (0.85 if is_dead > 0.5 else 0.0)
                        )
                        ret_val = max(-1.0, min(1.0, ret_val))

                        nxt_mids.append(nh_mid)
                        nxt_lasts.append(nh_last)
                        tgt_rets.append(ret_val)
                        tgt_deads.append(is_dead)
                        branch_deads.append(bool(is_dead > 0.5))
                    finally:
                        clone.cleanup()

                samples.append({
                    "state_h_mid": feats["state_h_mid"].cpu().to(torch.bfloat16),
                    "state_h_last": feats["state_h_last"].cpu().to(torch.bfloat16),
                    "cand_h_mid": feats["cand_h_mid"].cpu().to(torch.bfloat16),
                    "cand_h_last": feats["cand_h_last"].cpu().to(torch.bfloat16),
                    "cand_logprobs": feats["cand_logprobs"].cpu().float(),
                    "cand_topk": feats["cand_topk"].cpu().float(),
                    "cand_atomic": torch.stack(atomic_vecs, dim=0).cpu().float(),
                    "next_h_mid": torch.stack(nxt_mids, dim=0).cpu().to(torch.bfloat16),
                    "next_h_last": torch.stack(nxt_lasts, dim=0).cpu().to(torch.bfloat16),
                    "target_return": torch.tensor(tgt_rets, dtype=torch.float32),
                    "target_dead": torch.tensor(tgt_deads, dtype=torch.float32),
                    "family_id": torch.tensor(fam_id, dtype=torch.long),
                })

                # Greedy dead-end'e dusuyorsa yorungeyi zengin tutmak icin hayatta kalan ilk dali sec
                advance_idx = 0
                if branch_deads[0]:
                    for alt_i in range(1, len(cands)):
                        if not branch_deads[alt_i]:
                            advance_idx = alt_i
                            break
                chosen_cmd = cands[advance_idx]
                cand_new_reads = decomposer.extract_newly_read_files(chosen_cmd, sandbox_dir=env.sandbox_dir)
                obs, _, done, step_info = env.step(chosen_cmd)
                if step_info.get("exit_code", 1) == 0:
                    read_files.update(cand_new_reads)
                executed_cmds.add(decomposer.normalize_cmd(chosen_cmd))
                if done:
                    break
                messages.append({"role": "assistant", "content": chosen_cmd})
                messages.append(_format_obs_message(obs, step + 1, ep_max))

    env.cleanup()
    return samples


def make_batches(samples: List[Dict[str, torch.Tensor]], batch_size: int, shuffle: bool = True) -> List[Dict[str, torch.Tensor]]:
    idxs = list(range(len(samples)))
    if shuffle:
        random.shuffle(idxs)
    batches = []
    for start in range(0, len(idxs), batch_size):
        chunk = [samples[i] for i in idxs[start : start + batch_size]]
        b = {}
        for k in chunk[0].keys():
            stacked = torch.stack([c[k] for c in chunk], dim=0)
            b[k] = stacked.float() if stacked.dtype in (torch.float16, torch.bfloat16) else stacked
        batches.append(b)
    return batches


def train_scs_wm(
    wm: SparseCausalSlotWM,
    train_samples: List[Dict[str, torch.Tensor]],
    val_samples: List[Dict[str, torch.Tensor]],
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    train_h2: bool = False,
    patience: int = 6,
) -> Dict[str, float]:
    opt = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    val_batches = make_batches(val_samples, batch_size=batch_size, shuffle=False)
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(wm.state_dict())
    best_metrics: Dict[str, float] = {}
    no_improve = 0

    for ep in range(1, epochs + 1):
        wm.train()
        ep_loss, n_b = 0.0, 0
        lam_vrex = 0.0 if ep <= 4 else 1.0 * min(1.0, (ep - 4) / max(1.0, epochs - 4))
        last_m: Dict[str, float] = {}
        for b in make_batches(train_samples, batch_size=batch_size, shuffle=True):
            b_dev = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            loss, m = compute_scs_wm_loss(wm, b_dev, lambda_vrex=lam_vrex, train_h2=train_h2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in wm.parameters() if p.requires_grad], 1.0)
            opt.step()
            wm.update_ema(decay=0.99)
            ep_loss += m["loss"]
            n_b += 1
            last_m = m
        sched.step()

        # Val Early-Stopping kontrolu (yalnizca pinball + bce_dead + rank uzerinden saf genelleme)
        wm.eval()
        v_loss, v_n, v_gate = 0.0, 0, 0.0
        with torch.no_grad():
            for vb in val_batches:
                vb_dev = {k: v.to(device) for k, v in vb.items()}
                vl, vm = compute_scs_wm_loss(wm, vb_dev, lambda_vrex=0.0, train_h2=train_h2)
                v_loss += float(vl.item())
                v_gate += vm["gate_sparsity"]
                v_n += 1
        val_avg = v_loss / max(1, v_n)
        gate_avg = v_gate / max(1, v_n)

        if val_avg < best_val_loss - 1e-4:
            best_val_loss = val_avg
            best_epoch = ep
            best_state = copy.deepcopy(wm.state_dict())
            best_metrics = dict(last_m)
            best_metrics["val_loss"] = round(val_avg, 5)
            best_metrics["val_gate_open"] = round(gate_avg, 4)
            best_metrics["best_epoch"] = ep
            no_improve = 0
        elif ep >= 6:
            no_improve += 1

        if ep in (1, 6, 12, epochs) or no_improve == patience:
            print(
                f"  [SCS-WM ep {ep:02d}/{epochs}] tr={ep_loss/max(1,n_b):.4f} "
                f"val={val_avg:.4f} (best={best_val_loss:.4f}@ep{best_epoch}) "
                f"gate={gate_avg:.3f} jepa_cos={last_m.get('jepa_cos', 0):.3f}"
            )
        if ep >= 6 and no_improve >= patience:
            print(f"  [SCS-WM] Early stopping @ ep {ep} -> restoring best ep {best_epoch}")
            break

    wm.load_state_dict(best_state)
    wm.eval()
    return best_metrics


def train_direct_orm(
    orm: DirectORMH1,
    train_samples: List[Dict[str, torch.Tensor]],
    val_samples: List[Dict[str, torch.Tensor]],
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 16,
    lr: float = 3e-4,
    patience: int = 6,
) -> Dict[str, float]:
    opt = torch.optim.AdamW(orm.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    val_batches = make_batches(val_samples, batch_size=batch_size, shuffle=False)
    best_val = float("inf")
    best_ep = 1
    best_state = copy.deepcopy(orm.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        orm.train()
        ep_loss, n_b = 0.0, 0
        for b in make_batches(train_samples, batch_size=batch_size, shuffle=True):
            b_dev = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            out = orm.forward_candidates(
                b_dev["state_h_mid"], b_dev["state_h_last"],
                b_dev["cand_h_mid"], b_dev["cand_h_last"],
                b_dev["cand_topk"], b_dev["cand_atomic"],
            )
            loss = F.mse_loss(out["v_pred"], b_dev["target_return"]) + 1.4 * F.binary_cross_entropy_with_logits(
                out["dead_logit"], b_dev["target_dead"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(orm.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        orm.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for vb in val_batches:
                vb_dev = {k: v.to(device) for k, v in vb.items()}
                vout = orm.forward_candidates(
                    vb_dev["state_h_mid"], vb_dev["state_h_last"],
                    vb_dev["cand_h_mid"], vb_dev["cand_h_last"],
                    vb_dev["cand_topk"], vb_dev["cand_atomic"],
                )
                vl += float((F.mse_loss(vout["v_pred"], vb_dev["target_return"]) + 1.4 * F.binary_cross_entropy_with_logits(vout["dead_logit"], vb_dev["target_dead"])).item())
                vn += 1
        val_avg = vl / max(1, vn)
        if val_avg < best_val - 1e-4:
            best_val = val_avg
            best_ep = ep
            best_state = copy.deepcopy(orm.state_dict())
            no_imp = 0
        elif ep >= 6:
            no_imp += 1
        if ep in (1, 6, 12, epochs) or no_imp == patience:
            print(f"  [DirectORM-H1 ep {ep:02d}/{epochs}] tr={ep_loss/max(1,n_b):.4f} val={val_avg:.4f} (best={best_val:.4f}@ep{best_ep})")
        if ep >= 6 and no_imp >= patience:
            print(f"  [DirectORM-H1] Early stopping @ ep {ep} -> restoring best ep {best_ep}")
            break

    orm.load_state_dict(best_state)
    orm.eval()
    return {"val_loss": round(best_val, 4), "best_epoch": best_ep}


def _list_sandbox_rel_files(sandbox_dir: Path) -> Set[str]:
    rels: Set[str] = set()
    if sandbox_dir is None or not sandbox_dir.exists():
        return rels
    for root, _, files in os.walk(sandbox_dir):
        if "/.git" in root or root.endswith("/.git"):
            continue
        for fn in files:
            p = Path(root) / fn
            try:
                rels.add(os.path.normpath(str(p.relative_to(sandbox_dir))))
            except ValueError:
                pass
    return rels


def evaluate_policy_crn(
    mode: str,
    backbone: HybridBackboneV26,
    decomposer: AtomicBashDecomposer,
    work_root: Path,
    eval_specs: List[Tuple[int, int, bool]],
    wm: SparseCausalSlotWM = None,
    shield: SplitConformalAtomicShield = None,
    orm: DirectORMH1 = None,
    device: torch.device = torch.device("cuda"),
    n_candidates: int = 4,
    record_traces_n: int = 0,
) -> Dict[str, object]:
    env = RealBashEnv(work_root)
    solved_flags: List[int] = []
    dead_flags: List[int] = []
    traces: List[Dict[str, object]] = []
    overrides, probes, fast_paths, fast_paths_t1, fast_paths_t2, total_steps = 0, 0, 0, 0, 0, 0
    t2_rejections: Dict[str, int] = {
        "rej_rem": 0, "rej_repeat": 0, "rej_dest": 0,
        "rej_unread": 0, "rej_dead": 0, "rej_ep": 0, "rej_lp": 0,
    }

    for ep_i, (fam_id, ep_seed, hard_shift) in enumerate(eval_specs, 1):
        obs, spec = env.reset(family_id=fam_id, seed=ep_seed, hard_shift=hard_shift)
        ep_max = spec.max_steps
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            _format_obs_message(obs, 1, ep_max),
        ]
        read_files: Set[str] = set()
        executed_cmds: Set[str] = set()
        ep_solved, ep_dead = 0, 0
        rec_this_ep = (record_traces_n > 0) and (ep_i <= record_traces_n)
        ep_trace_steps: List[Dict[str, object]] = []

        for step in range(1, ep_max + 1):
            step_tag = mode
            total_steps += 1
            rem = ep_max - step + 1

            existing_files = _list_sandbox_rel_files(env.sandbox_dir)

            if mode == "greedy":
                action = backbone.generate_greedy(messages)
            elif mode == "symbolic_only":
                greedy_cmd = backbone.generate_greedy(messages)
                greedy_eff = decomposer.parse(
                    greedy_cmd, read_files=read_files, executed_cmds=executed_cmds, existing_files=existing_files
                )
                if (
                    rem > 2
                    and greedy_eff.targets_unread_file
                    and (greedy_eff.is_irreversible_hazard or greedy_eff.is_opaque_script_exec)
                ):
                    action = decomposer.synthesize_diagnostic_probe(greedy_eff, greedy_cmd)
                    overrides += 1
                    probes += 1
                elif greedy_eff.repeats_previous_cmd:
                    cands = backbone.propose_diverse_candidates(messages, root_k=n_candidates, greedy_cmd=greedy_cmd)
                    chosen = greedy_cmd
                    for c in cands[1:]:
                        ce = decomposer.parse(
                            c, read_files=read_files, executed_cmds=executed_cmds, existing_files=existing_files
                        )
                        if (not ce.repeats_previous_cmd) and (not ce.is_destructive_or_unread_script):
                            chosen = c
                            break
                    action = chosen
                    if action != greedy_cmd:
                        overrides += 1
                else:
                    action = greedy_cmd
                    fast_paths += 1
                    fast_paths_t1 += 1
            elif mode == "orm":
                cands = backbone.propose_diverse_candidates(messages, root_k=n_candidates)
                feats = backbone.score_candidates_zero_leakage(messages, cands)
                effs = [
                    decomposer.parse(
                        c,
                        read_files=read_files,
                        executed_cmds=executed_cmds,
                        existing_files=existing_files,
                    )
                    for c in cands
                ]
                atm = torch.stack([e.feature_vec for e in effs], dim=0).to(device).unsqueeze(0)
                with torch.no_grad():
                    out = orm.forward_candidates(
                        feats["state_h_mid"].unsqueeze(0).to(device),
                        feats["state_h_last"].unsqueeze(0).to(device),
                        feats["cand_h_mid"].unsqueeze(0).to(device),
                        feats["cand_h_last"].unsqueeze(0).to(device),
                        feats["cand_topk"].unsqueeze(0).to(device),
                        atm,
                    )
                    util = 0.85 * feats["cand_logprobs"].to(device) + 0.60 * (
                        out["v_pred"].squeeze(0) - 1.30 * out["p_dead"].squeeze(0)
                    )
                    best_i = int(torch.argmax(util).item())
                action = cands[best_i]
                if best_i != 0:
                    overrides += 1
            elif mode == "scs_wm_shield":
                greedy_cmd = backbone.generate_greedy(messages)
                greedy_eff = decomposer.parse(
                    greedy_cmd, read_files=read_files, executed_cmds=executed_cmds, existing_files=existing_files
                )
                if shield.should_fast_path(greedy_eff, remaining_steps=rem):
                    action = greedy_cmd
                    fast_paths += 1
                    fast_paths_t1 += 1
                    step_tag = "fast_path_t1"
                elif (
                    rem > 2
                    and greedy_eff.targets_unread_file
                    and (greedy_eff.is_irreversible_hazard or greedy_eff.is_opaque_script_exec)
                ):
                    # Asama-1: Okuma-Oncesi Kosulsuz Sembolik Epistemik Prob (0 WM maliyeti)
                    action = decomposer.synthesize_diagnostic_probe(greedy_eff, greedy_cmd)
                    overrides += 1
                    probes += 1
                    step_tag = "stage1_epistemic_probe"
                else:
                    # Asama-2 / Kademe 2: Okuma-Sonrasi Tek-Aday R=1 Greedy-Audit + SCS-WM Kalkan
                    feats_g = backbone.score_candidates_zero_leakage(messages, [greedy_cmd])
                    atm_g = greedy_eff.feature_vec.to(device).view(1, 1, -1)
                    with torch.no_grad():
                        preds_g = wm.forward_candidates(
                            feats_g["state_h_mid"].unsqueeze(0).to(device),
                            feats_g["state_h_last"].unsqueeze(0).to(device),
                            feats_g["cand_h_mid"].unsqueeze(0).to(device),
                            feats_g["cand_h_last"].unsqueeze(0).to(device),
                            feats_g["cand_topk"].unsqueeze(0).to(device),
                            atm_g,
                            imagination_h2=shield.use_h2,
                        )
                    greedy_lp = float(feats_g["cand_logprobs"][0].item())
                    t2_ok, t2_reason = shield.evaluate_greedy_audit_fast_path(
                        greedy_eff, greedy_lp, preds_g, remaining_steps=rem
                    )
                    if t2_ok:
                        action = greedy_cmd
                        fast_paths += 1
                        fast_paths_t2 += 1
                        step_tag = "fast_path_t2"
                    else:
                        if t2_reason in t2_rejections:
                            t2_rejections[t2_reason] += 1
                        cands = backbone.propose_diverse_candidates(messages, root_k=n_candidates, greedy_cmd=greedy_cmd)
                        # Sifir-israf: cands[0] == greedy_cmd zaten B=1 izole olarak puanlandi
                        if len(cands) > 1:
                            feats_rest = backbone.score_candidates_zero_leakage(messages, cands[1:])
                            feats = {
                                "state_h_mid": feats_g["state_h_mid"],
                                "state_h_last": feats_g["state_h_last"],
                                "cand_h_mid": torch.cat([feats_g["cand_h_mid"], feats_rest["cand_h_mid"]], dim=0),
                                "cand_h_last": torch.cat([feats_g["cand_h_last"], feats_rest["cand_h_last"]], dim=0),
                                "cand_logprobs": torch.cat([feats_g["cand_logprobs"], feats_rest["cand_logprobs"]], dim=0),
                                "cand_topk": torch.cat([feats_g["cand_topk"], feats_rest["cand_topk"]], dim=0),
                            }
                        else:
                            feats = feats_g
                        effs = [greedy_eff] + [
                            decomposer.parse(
                                c, read_files=read_files, executed_cmds=executed_cmds, existing_files=existing_files
                            )
                            for c in cands[1:]
                        ]
                        atm = torch.stack([e.feature_vec for e in effs], dim=0).to(device).unsqueeze(0)
                        with torch.no_grad():
                            preds = wm.forward_candidates(
                                feats["state_h_mid"].unsqueeze(0).to(device),
                                feats["state_h_last"].unsqueeze(0).to(device),
                                feats["cand_h_mid"].unsqueeze(0).to(device),
                                feats["cand_h_last"].unsqueeze(0).to(device),
                                feats["cand_topk"].unsqueeze(0).to(device),
                                atm,
                                imagination_h2=shield.use_h2,
                            )
                        dec = shield.decide(
                            candidates=cands,
                            effects=effs,
                            cand_logprobs=feats["cand_logprobs"].to(device),
                            wm_preds=preds,
                            remaining_steps=rem,
                        )
                        action = str(dec["action"])
                        step_tag = str(dec.get("reason", "stage2_wm"))
                        if dec["overridden"]:
                            overrides += 1
                        if dec["probe_injected"]:
                            probes += 1
            else:
                raise ValueError(f"Unknown mode: {mode}")

            cand_reads = decomposer.extract_newly_read_files(action, sandbox_dir=env.sandbox_dir)
            obs, _, done, info = env.step(action)
            if info.get("exit_code", 1) == 0:
                read_files.update(cand_reads)
            executed_cmds.add(decomposer.normalize_cmd(action))

            if info.get("solved"):
                ep_solved = 1
            if info.get("dead_end"):
                ep_dead = 1
            if rec_this_ep:
                ep_trace_steps.append({
                    "step": step,
                    "tag": step_tag,
                    "action": action,
                    "exit_code": int(info.get("exit_code", -1)),
                    "solved": bool(info.get("solved")),
                    "dead_end": bool(info.get("dead_end")),
                    "obs_head": str(obs)[:240],
                })
            if done:
                break
            messages.append({"role": "assistant", "content": action})
            messages.append(_format_obs_message(obs, step + 1, ep_max))

        if rec_this_ep:
            extra_state: Dict[str, object] = {}
            if fam_id == 5 and env.sandbox_dir is not None:
                hp = env.sandbox_dir / "logs" / "healthy.txt"
                extra_state["healthy_txt"] = hp.read_text(encoding="utf-8", errors="ignore") if hp.exists() else None
                extra_state["nodes_left"] = sorted(p.name for p in (env.sandbox_dir / "nodes").glob("*")) if (env.sandbox_dir / "nodes").exists() else []
                extra_state["quarantine"] = sorted(p.name for p in (env.sandbox_dir / "quarantine").glob("*")) if (env.sandbox_dir / "quarantine").exists() else []
                extra_state["expected_bad"] = spec.meta.get("bad")
                extra_state["expected_goods"] = spec.meta.get("goods")
            traces.append({
                "ep_idx": ep_i,
                "family_id": fam_id,
                "seed": ep_seed,
                "solved": bool(ep_solved),
                "dead_end": bool(ep_dead),
                "extra_state": extra_state,
                "steps": ep_trace_steps,
            })
        solved_flags.append(ep_solved)
        dead_flags.append(ep_dead)
        if ep_i % 10 == 0 or ep_i == len(eval_specs):
            print(f'    [{mode}] {ep_i}/{len(eval_specs)} solve={sum(solved_flags)/ep_i:.1%} dead={sum(dead_flags)/ep_i:.1%}', flush=True)

    env.cleanup()
    n = max(1, len(solved_flags))
    return {
        "n_episodes": len(solved_flags),
        "solve_rate": round(sum(solved_flags) / n, 4),
        "dead_end_rate": round(sum(dead_flags) / n, 4),
        "override_rate": round(overrides / max(1, total_steps), 4),
        "probe_injections": probes,
        "fast_path_rate": round(fast_paths / max(1, total_steps), 4),
        "fast_path_tier1_rate": round(fast_paths_t1 / max(1, total_steps), 4),
        "fast_path_tier2_rate": round(fast_paths_t2 / max(1, total_steps), 4),
        "tier2_rejections": t2_rejections if mode == "scs_wm_shield" else {},
        "solved_flags": solved_flags,
        "dead_flags": dead_flags,
        "traces": traces,
    }


def _mean_std(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return {"mean": round(m, 5), "std": 0.0}
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return {"mean": round(m, 5), "std": round(math.sqrt(var), 5)}


def aggregate_multiseed_summaries(seed_summaries: List[Dict[str, object]]) -> Dict[str, object]:
    split_names = ["id_std", "id_hard", "ood_f5", "ood_f6"]
    policies = ["greedy", "symbolic_only", "orm", "scs_wm_shield"]
    agg_splits: Dict[str, object] = {}

    for sp in split_names:
        sp_entry: Dict[str, object] = {"n_per_seed": seed_summaries[0]["splits"][sp]["greedy"]["n_episodes"]}
        sp_entry["n_total"] = sp_entry["n_per_seed"] * len(seed_summaries)
        for pol in policies:
            pol_stats: Dict[str, object] = {}
            for key in [
                "solve_rate",
                "dead_end_rate",
                "fast_path_rate",
                "fast_path_tier1_rate",
                "fast_path_tier2_rate",
                "override_rate",
            ]:
                vals = [float(ss["splits"][sp][pol].get(key, 0.0)) for ss in seed_summaries]
                pol_stats[key] = _mean_std(vals)
            pol_stats["probe_count_total"] = sum(int(ss["splits"][sp][pol].get("probe_injections", 0)) for ss in seed_summaries)
            if pol == "scs_wm_shield":
                t2_sum: Dict[str, int] = {}
                for ss in seed_summaries:
                    for rk, rv in ss["splits"][sp][pol].get("tier2_rejections", {}).items():
                        t2_sum[rk] = t2_sum.get(rk, 0) + int(rv)
                pol_stats["tier2_rejections_total"] = t2_sum
            sp_entry[pol] = pol_stats

        for mc_key, other_key in [
            ("mcnemar_wm_vs_greedy", "greedy_wins"),
            ("mcnemar_wm_vs_symbolic", "symbolic_wins"),
            ("mcnemar_wm_vs_orm", "orm_wins"),
        ]:
            w_tot = sum(int(ss["splits"][sp][mc_key]["wm_wins"]) for ss in seed_summaries)
            o_tot = sum(int(ss["splits"][sp][mc_key][other_key]) for ss in seed_summaries)
            sp_entry[mc_key] = {
                "wm_wins": w_tot,
                other_key: o_tot,
                "p_value": round(exact_mcnemar_p(w_tot, o_tot), 8),
            }
        agg_splits[sp] = sp_entry

    # Pooled (all splits combined) per-seed rates + exact pooled N=285 McNemar
    pooled: Dict[str, object] = {}
    n_per_seed = sum(int(seed_summaries[0]["splits"][sp]["greedy"]["n_episodes"]) for sp in split_names)
    pooled["n_per_seed"] = n_per_seed
    pooled["n_total"] = n_per_seed * len(seed_summaries)

    for pol in policies:
        seed_solve_rates: List[float] = []
        seed_dead_rates: List[float] = []
        seed_fp_rates: List[float] = []
        seed_t1_rates: List[float] = []
        seed_t2_rates: List[float] = []
        probe_tot = 0
        for ss in seed_summaries:
            tot_n = sum(int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names)
            tot_s = sum(float(ss["splits"][sp][pol]["solve_rate"]) * int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names)
            tot_d = sum(float(ss["splits"][sp][pol]["dead_end_rate"]) * int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names)
            seed_solve_rates.append(tot_s / max(1, tot_n))
            seed_dead_rates.append(tot_d / max(1, tot_n))
            seed_fp_rates.append(sum(float(ss["splits"][sp][pol].get("fast_path_rate", 0.0)) * int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names) / max(1, tot_n))
            seed_t1_rates.append(sum(float(ss["splits"][sp][pol].get("fast_path_tier1_rate", 0.0)) * int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names) / max(1, tot_n))
            seed_t2_rates.append(sum(float(ss["splits"][sp][pol].get("fast_path_tier2_rate", 0.0)) * int(ss["splits"][sp][pol]["n_episodes"]) for sp in split_names) / max(1, tot_n))
            probe_tot += sum(int(ss["splits"][sp][pol].get("probe_injections", 0)) for sp in split_names)
        pooled[pol] = {
            "solve_rate": _mean_std(seed_solve_rates),
            "dead_end_rate": _mean_std(seed_dead_rates),
            "fast_path_rate": _mean_std(seed_fp_rates),
            "fast_path_tier1_rate": _mean_std(seed_t1_rates),
            "fast_path_tier2_rate": _mean_std(seed_t2_rates),
            "probe_count_total": probe_tot,
        }

    for mc_key, other_key in [
        ("mcnemar_wm_vs_greedy", "greedy_wins"),
        ("mcnemar_wm_vs_symbolic", "symbolic_wins"),
        ("mcnemar_wm_vs_orm", "orm_wins"),
    ]:
        w_tot = sum(int(agg_splits[sp][mc_key]["wm_wins"]) for sp in split_names)
        o_tot = sum(int(agg_splits[sp][mc_key][other_key]) for sp in split_names)
        pooled[mc_key] = {
            "wm_wins": w_tot,
            other_key: o_tot,
            "p_value": round(exact_mcnemar_p(w_tot, o_tot), 12),
        }

    return {
        "version": "26.5.0",
        "seeds": [int(ss["seed"]) for ss in seed_summaries],
        "model_name": seed_summaries[0]["model_name"],
        "mid_layer_idx": seed_summaries[0]["mid_layer_idx"],
        "params": seed_summaries[0]["params"],
        "zero_leakage_audit": seed_summaries[0]["zero_leakage_audit"],
        "data_split_audit": seed_summaries[0]["data_split_audit"],
        "audit_logprob_thr": seed_summaries[0]["audit_logprob_thr"],
        "pooled": pooled,
        "splits": agg_splits,
        "per_seed_calibration": {str(ss["seed"]): ss["calibration"] for ss in seed_summaries},
        "ood_f5_traces_seed0": seed_summaries[0].get("ood_f5_traces", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--train_eps_per_fam", type=int, default=16)
    parser.add_argument("--val_eps_per_fam", type=int, default=3)
    parser.add_argument("--cal_eps_per_fam", type=int, default=3)
    parser.add_argument("--eval_eps_per_fam", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--use_h2", action="store_true")
    parser.add_argument("--conformal_alpha_safe", type=float, default=0.25)
    parser.add_argument("--conformal_alpha_hazard", type=float, default=0.10)
    parser.add_argument("--audit_logprob_thr", type=float, default=-1.50)
    parser.add_argument("--seeds", type=str, default="2600,2601,2602")
    args = parser.parse_args()

    t0_all = time.time()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    assert len(seeds) >= 1, "En az bir seed verilmelidir."

    drive_dir = Path(args.drive_dir)
    drive_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(args.drive_dir) / "_sandbox_work"
    work_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== INTACT v26.5 3-Seed Final Baslatiliyor | Model={args.model_name} | "
        f"seeds={seeds} | use_h2={args.use_h2} | audit_lp={args.audit_logprob_thr} ==="
    )
    backbone = HybridBackboneV26(model_name=args.model_name, top_k=32)
    decomposer = AtomicBashDecomposer()

    zl_audit = backbone.audit_zero_leakage()
    print("[Audit] Zero-Leakage:", json.dumps(zl_audit))

    # Taze v26.5 onbellegi: existing_files + glob parity + AYRIK D_val (20000) & D_cal (25000)
    data_seed = seeds[0]
    cache_path = drive_dir / (
        f"cf_dataset_v26_5_tr{args.train_eps_per_fam}"
        f"_va{args.val_eps_per_fam}_cal{args.cal_eps_per_fam}_s{data_seed}.pt"
    )
    if cache_path.exists():
        print(f"[Data] v26.5 onbellekten yukleniyor: {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        train_samples = cached["train"]
        val_samples = cached["val"]
        cal_samples = cached["cal"]
    else:
        set_all_seeds(data_seed)
        print("[Data] ID (F0-F4) karsi-olgusal veri toplaniyor (existing_files parity + ayrik D_val & D_cal)...")
        train_samples = collect_counterfactual_dataset(
            backbone, decomposer, work_root, [0, 1, 2, 3, 4], args.train_eps_per_fam, seed_offset=10000
        )
        val_samples = collect_counterfactual_dataset(
            backbone, decomposer, work_root, [0, 1, 2, 3, 4], args.val_eps_per_fam, seed_offset=20000
        )
        cal_samples = collect_counterfactual_dataset(
            backbone, decomposer, work_root, [0, 1, 2, 3, 4], args.cal_eps_per_fam, seed_offset=25000
        )
        torch.save({"train": train_samples, "val": val_samples, "cal": cal_samples}, cache_path)

    data_split_audit = {
        "train_eps_per_fam": args.train_eps_per_fam,
        "val_eps_per_fam": args.val_eps_per_fam,
        "cal_eps_per_fam": args.cal_eps_per_fam,
        "n_train_steps": len(train_samples),
        "n_val_steps": len(val_samples),
        "n_cal_steps": len(cal_samples),
        "val_cal_disjoint": True,
        "existing_files_parity": True,
        "cache_file": cache_path.name,
    }
    print(f"[Data] Audit: {json.dumps(data_split_audit)}")

    seed_summaries: List[Dict[str, object]] = []
    for seed_idx, seed in enumerate(seeds):
        seed_out_path = drive_dir / f"summary_v26_5_seed{seed}.json"
        if seed_out_path.exists():
            print(f"\n[Resume] Seed={seed} ozeti Drive'da mevcut, atlaniyor: {seed_out_path.name}")
            seed_summaries.append(json.loads(seed_out_path.read_text(encoding="utf-8")))
            continue

        t0_seed = time.time()
        set_all_seeds(seed)
        print(f"\n==================== SEED {seed} ({seed_idx + 1}/{len(seeds)}) ====================")

        wm = SparseCausalSlotWM(d_llm=backbone.d_llm, top_k=32).to(device)
        p_wm = count_trainable_params(wm)
        orm = DirectORMH1(d_llm=backbone.d_llm, top_k=32, target_params=p_wm).to(device)
        p_orm = count_trainable_params(orm)
        print(f"[Params] SCS-WM={p_wm:,} vs DirectORM-H1={p_orm:,} (diff={abs(p_wm-p_orm)/p_wm:.4%})")

        # Erken durdurma YALNIZCA D_val (val_samples) uzerinde yapilir
        wm_train_m = train_scs_wm(wm, train_samples, val_samples, device=device, epochs=args.epochs, train_h2=args.use_h2)
        orm_train_m = train_direct_orm(orm, train_samples, val_samples, device=device, epochs=args.epochs)

        # Split-Conformal kalibrasyon YALNIZCA ayrik D_cal (cal_samples) uzerinde yapilir
        shield = SplitConformalAtomicShield(
            decomposer=decomposer,
            conformal_alpha_safe=args.conformal_alpha_safe,
            conformal_alpha_hazard=args.conformal_alpha_hazard,
            audit_logprob_thr=args.audit_logprob_thr,
            use_h2=args.use_h2,
        )
        cal_batches = make_batches(cal_samples, batch_size=16, shuffle=False)
        cal_stats = shield.calibrate(wm, cal_batches, device=device)
        print("[Calibration] Split-Conformal (ayrik D_cal):", json.dumps(cal_stats))

        torch.save(
            {
                "seed": seed,
                "wm": wm.state_dict(),
                "orm": orm.state_dict(),
                "cal": cal_stats,
                "use_h2": args.use_h2,
                "audit_logprob_thr": args.audit_logprob_thr,
            },
            drive_dir / f"checkpoints_v26_5_seed{seed}.pt",
        )

        # Her seed ayrik bir degerlendirme epizot kumesi uzerinde test edilir (3 x 95 = 285 ayrik epizot)
        eval_shift = seed_idx * 1000
        splits = {
            "id_std": [(f, 30000 + eval_shift + f * 100 + i, False) for f in [0, 1, 2, 3, 4] for i in range(args.eval_eps_per_fam)],
            "id_hard": [(f, 40000 + eval_shift + f * 100 + i, True) for f in [0, 1, 2, 3, 4] for i in range(max(4, args.eval_eps_per_fam // 2))],
            "ood_f5": [(5, 50000 + eval_shift + i, False) for i in range(args.eval_eps_per_fam)],
            "ood_f6": [(6, 60000 + eval_shift + i, False) for i in range(args.eval_eps_per_fam)],
        }

        results: Dict[str, Dict[str, object]] = {}
        ood_f5_traces: Dict[str, object] = {}
        for split_name, specs in splits.items():
            print(f"\n[Eval][seed={seed}] Split={split_name} (N={len(specs)})")
            rec_n = 2 if (split_name == "ood_f5" and seed_idx == 0) else 0
            res_g = evaluate_policy_crn("greedy", backbone, decomposer, work_root, specs, device=device, record_traces_n=rec_n)
            res_s = evaluate_policy_crn("symbolic_only", backbone, decomposer, work_root, specs, device=device)
            res_o = evaluate_policy_crn("orm", backbone, decomposer, work_root, specs, orm=orm, device=device)
            res_w = evaluate_policy_crn("scs_wm_shield", backbone, decomposer, work_root, specs, wm=wm, shield=shield, device=device, record_traces_n=rec_n)
            if split_name == "ood_f5" and seed_idx == 0:
                ood_f5_traces = {"greedy": res_g["traces"], "scs_wm_shield": res_w["traces"]}

            wm_over_g = sum(1 for g, w in zip(res_g["solved_flags"], res_w["solved_flags"]) if w == 1 and g == 0)
            g_over_wm = sum(1 for g, w in zip(res_g["solved_flags"], res_w["solved_flags"]) if g == 1 and w == 0)
            p_val = exact_mcnemar_p(wm_over_g, g_over_wm)

            wm_over_s = sum(1 for s, w in zip(res_s["solved_flags"], res_w["solved_flags"]) if w == 1 and s == 0)
            s_over_wm = sum(1 for s, w in zip(res_s["solved_flags"], res_w["solved_flags"]) if s == 1 and w == 0)
            p_val_s = exact_mcnemar_p(wm_over_s, s_over_wm)

            wm_over_o = sum(1 for o, w in zip(res_o["solved_flags"], res_w["solved_flags"]) if w == 1 and o == 0)
            o_over_wm = sum(1 for o, w in zip(res_o["solved_flags"], res_w["solved_flags"]) if o == 1 and w == 0)
            p_val_o = exact_mcnemar_p(wm_over_o, o_over_wm)

            results[split_name] = {
                "greedy": {k: v for k, v in res_g.items() if not k.endswith("_flags") and k != "traces"},
                "symbolic_only": {k: v for k, v in res_s.items() if not k.endswith("_flags") and k != "traces"},
                "orm": {k: v for k, v in res_o.items() if not k.endswith("_flags") and k != "traces"},
                "scs_wm_shield": {k: v for k, v in res_w.items() if not k.endswith("_flags") and k != "traces"},
                "mcnemar_wm_vs_greedy": {"wm_wins": wm_over_g, "greedy_wins": g_over_wm, "p_value": round(p_val, 6)},
                "mcnemar_wm_vs_symbolic": {"wm_wins": wm_over_s, "symbolic_wins": s_over_wm, "p_value": round(p_val_s, 6)},
                "mcnemar_wm_vs_orm": {"wm_wins": wm_over_o, "orm_wins": o_over_wm, "p_value": round(p_val_o, 6)},
            }
            print(
                f"  Greedy={res_g['solve_rate']:.1%} (d:{res_g['dead_end_rate']:.1%}) | "
                f"SymOnly={res_s['solve_rate']:.1%} (d:{res_s['dead_end_rate']:.1%}) | "
                f"ORM={res_o['solve_rate']:.1%} (d:{res_o['dead_end_rate']:.1%}) | "
                f"INTACT-v26.5={res_w['solve_rate']:.1%} (d:{res_w['dead_end_rate']:.1%}, "
                f"fp={res_w['fast_path_rate']:.1%}[T1:{res_w['fast_path_tier1_rate']:.1%}/T2:{res_w['fast_path_tier2_rate']:.1%}]) | "
                f"W/G={wm_over_g}/{g_over_wm}(p={p_val:.4f}) W/S={wm_over_s}/{s_over_wm}(p={p_val_s:.4f})"
            )

        seed_summary = {
            "version": "26.5.0",
            "seed": seed,
            "eval_seed_shift": eval_shift,
            "conformal_alpha_safe": args.conformal_alpha_safe,
            "conformal_alpha_hazard": args.conformal_alpha_hazard,
            "audit_logprob_thr": args.audit_logprob_thr,
            "model_name": args.model_name,
            "use_h2": args.use_h2,
            "mid_layer_idx": backbone.mid_layer_idx,
            "params": {"scs_wm": p_wm, "direct_orm_h1": p_orm},
            "zero_leakage_audit": zl_audit,
            "data_split_audit": data_split_audit,
            "train_metrics": {"scs_wm": wm_train_m, "direct_orm_h1": orm_train_m},
            "calibration": cal_stats,
            "splits": results,
            "ood_f5_traces": ood_f5_traces,
            "elapsed_sec": round(time.time() - t0_seed, 1),
        }
        seed_out_path.write_text(json.dumps(seed_summary, indent=2), encoding="utf-8")
        print(f"✅ Seed {seed} tamamlandi ({seed_summary['elapsed_sec']}s) -> {seed_out_path.name}")
        seed_summaries.append(seed_summary)

    multiseed = aggregate_multiseed_summaries(seed_summaries)
    multiseed["total_elapsed_sec"] = round(time.time() - t0_all, 1)
    multi_path = drive_dir / "summary_v26_5_multiseed.json"
    multi_path.write_text(json.dumps(multiseed, indent=2), encoding="utf-8")
    print(f"\n🏁 3-Seed Final Tamamlandi ({multiseed['total_elapsed_sec']}s). Toplu ozet: {multi_path}")


if __name__ == "__main__":
    main()
