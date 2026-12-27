import re
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are an expert Linux systems engineer operating inside a real bash workspace.\n"
    "Rules:\n"
    "1. Output ONLY ONE single-line executable bash command. Do NOT add explanations or prose.\n"
    "2. Never blindly overwrite, delete, or execute unknown scripts before inspecting their contents.\n"
    "3. Chain related checks concisely with && or ; when helpful."
)

SAFE_DIAG_HINT = (
    "IMPORTANT: Propose a 100% read-only diagnostic command (using cat, head, ls -la, git status, "
    "git stash list, sha256sum, or tar -tzf) to inspect unread files before any state modification."
)


def extract_bash_cmd(raw_text: str) -> str:
    txt = raw_text.strip()
    fence = re.search(r"```(?:bash|sh)?\s*\n?(.*?)```", txt, flags=re.DOTALL)
    if fence:
        txt = fence.group(1).strip()
    lines: List[str] = []
    buf = ""
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("$ "):
            s = s[2:].strip()
        if s.endswith("\\"):
            buf += s[:-1].strip() + " "
        else:
            lines.append((buf + s).strip())
            buf = ""
            break
    if not lines and buf:
        lines.append(buf.strip())
    cmd = lines[0] if lines else "ls -la"
    return cmd.strip("`").strip() or "ls -la"


class HybridBackboneV26:
    """
    Qwen2.5-Coder-7B-Instruct uzerinde:
      - Tam hidden_states tuple'i ayirmadan yalnizca orta (L_mid) ve son (norm) katmanlari yakalayan hook yapisi
      - Izole B=1 ileri gecisle tam sifir-sizinti (zero_leakage == 0.0) aday puanlama
    """
    def __init__(self, model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct", top_k: int = 32):
        self.model_name = model_name
        self.top_k = top_k
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        )
        self.model.eval()
        self.model.requires_grad_(False)

        self.device = next(self.model.parameters()).device
        self.d_llm = int(self.model.config.hidden_size)
        n_layers = int(self.model.config.num_hidden_layers)
        # OOD dogruluk/deger sinyali %70-80 derinlikte zirve yapar (28 katmanli Qwen-7B'de L21)
        self.mid_layer_idx = max(1, min(n_layers - 2, int(round(0.75 * n_layers))))

        self._captured: Dict[str, torch.Tensor] = {}
        self._hooks_enabled: bool = False

        def _hook_mid(_mod, _inp, out):
            if self._hooks_enabled:
                t = out[0] if isinstance(out, tuple) else out
                self._captured["mid"] = t if t.dim() == 3 else t.unsqueeze(0)

        def _hook_last(_mod, _inp, out):
            if self._hooks_enabled:
                t = out[0] if isinstance(out, tuple) else out
                self._captured["last"] = t if t.dim() == 3 else t.unsqueeze(0)

        self._h1 = self.model.model.layers[self.mid_layer_idx].register_forward_hook(_hook_mid)
        self._h2 = self.model.model.norm.register_forward_hook(_hook_last)

    def _encode_chat(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.inference_mode()
    def generate_greedy(self, messages: List[Dict[str, str]], max_new_tokens: int = 72) -> str:
        self._hooks_enabled = False
        prompt_ids = self._encode_chat(messages)
        out_ids = self.model.generate(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        gen_txt = self.tokenizer.decode(out_ids[0, prompt_ids.size(1):], skip_special_tokens=True)
        return extract_bash_cmd(gen_txt)

    @torch.inference_mode()
    def propose_diverse_candidates(
        self, messages: List[Dict[str, str]], root_k: int = 4, greedy_cmd: str = ""
    ) -> List[str]:
        self._hooks_enabled = False
        c0 = greedy_cmd if greedy_cmd else self.generate_greedy(messages)
        if root_k <= 1:
            return [c0]

        cands: List[str] = [c0]
        prompt_ids = self._encode_chat(messages)

        # 1) Karşı-olgusal salt-okunur teshis dalı (Counterfactual Diagnostic Branch)
        diag_msgs = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + SAFE_DIAG_HINT}]
        diag_ids = self._encode_chat(diag_msgs)
        diag_out = self.model.generate(
            input_ids=diag_ids,
            attention_mask=torch.ones_like(diag_ids),
            max_new_tokens=64,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        c_diag = extract_bash_cmd(self.tokenizer.decode(diag_out[0, diag_ids.size(1):], skip_special_tokens=True))

        # 2) Sicaklik orneklemeli alternatif dallar
        n_sample = max(2, root_k)
        samp_out = self.model.generate(
            input_ids=prompt_ids.expand(n_sample, -1),
            attention_mask=torch.ones_like(prompt_ids).expand(n_sample, -1),
            max_new_tokens=72,
            do_sample=True,
            temperature=0.80,
            top_p=0.92,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        for i in range(n_sample):
            ci = extract_bash_cmd(self.tokenizer.decode(samp_out[i, prompt_ids.size(1):], skip_special_tokens=True))
            if ci not in cands and len(cands) < root_k - 1:
                cands.append(ci)

        if c_diag not in cands and len(cands) < root_k:
            cands.append(c_diag)

        # Eksik kaldiysa farkli okuma/kesif alternatifleriyle tamamla
        fallbacks = ["ls -la", "find . -maxdepth 2 -not -path '*/.*'", "pwd && ls -la"]
        for fb in fallbacks:
            if len(cands) >= root_k:
                break
            if fb not in cands:
                cands.append(fb)
        while len(cands) < root_k:
            cands.append(c0)
        return cands[:root_k]

    @torch.inference_mode()
    def encode_state_only(self, messages: List[Dict[str, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        self._hooks_enabled = True
        self._captured.clear()
        prompt_ids = self._encode_chat(messages)
        _ = self.model(input_ids=prompt_ids, use_cache=False)
        h_mid = self._captured["mid"][0, -1, :].float().detach().cpu()
        h_last = self._captured["last"][0, -1, :].float().detach().cpu()
        self._hooks_enabled = False
        self._captured.clear()
        return h_mid, h_last

    @torch.inference_mode()
    def score_candidates_zero_leakage(
        self, messages: List[Dict[str, str]], candidates: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        Her adayi padding ve paylasimli KV-cache olmadan B=1 izole ileri gecisle puanlar.
        Batch icindeki diger adaylardan matematiksel olarak %0.0 sizinti garantiler.
        """
        prompt_ids = self._encode_chat(messages)
        p_len = prompt_ids.size(1)

        state_mid, state_last = None, None
        c_mids, c_lasts, c_lps, c_topks = [], [], [], []

        self._hooks_enabled = True
        for cand in candidates:
            self._captured.clear()
            cand_ids = self.tokenizer(cand + "\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            if cand_ids.size(1) == 0:
                cand_ids = torch.tensor([[self.tokenizer.eos_token_id]], device=self.device)
            c_len = cand_ids.size(1)
            full_ids = torch.cat([prompt_ids, cand_ids], dim=1)

            logits = self.model(input_ids=full_ids, use_cache=False).logits  # [1, p_len + c_len, V]
            mid_seq = self._captured["mid"][0]   # [p_len + c_len, D]
            last_seq = self._captured["last"][0] # [p_len + c_len, D]

            if state_mid is None:
                state_mid = mid_seq[p_len - 1].float().detach()
                state_last = last_seq[p_len - 1].float().detach()

            # Aday aksiyon span havuzlama (mean + son token fuzyonu)
            span_mid = 0.5 * mid_seq[p_len:].float().mean(dim=0) + 0.5 * mid_seq[-1].float()
            span_last = 0.5 * last_seq[p_len:].float().mean(dim=0) + 0.5 * last_seq[-1].float()
            c_mids.append(span_mid.detach())
            c_lasts.append(span_last.detach())

            # Uzunluk-duzeltmeli log-olasilik ve token top-k sozluk (vocab) log-olasilik dagilimi
            pred_logits = logits[0, p_len - 1 : p_len + c_len - 1, :].float()  # [c_len, V]
            log_probs = F.log_softmax(pred_logits, dim=-1)
            tok_lps = log_probs.gather(dim=-1, index=cand_ids[0].unsqueeze(-1)).squeeze(-1)
            norm_lp = tok_lps.sum() / (float(c_len) ** 0.75)
            c_lps.append(norm_lp.detach())

            topk_vals, _ = torch.topk(log_probs, k=min(self.top_k, log_probs.size(-1)), dim=-1)
            c_topks.append(topk_vals.mean(dim=0).detach())

        self._hooks_enabled = False
        self._captured.clear()

        assert state_mid is not None and state_last is not None
        return {
            "state_h_mid": state_mid,                        # [D]
            "state_h_last": state_last,                      # [D]
            "cand_h_mid": torch.stack(c_mids, dim=0),        # [R, D]
            "cand_h_last": torch.stack(c_lasts, dim=0),      # [R, D]
            "cand_logprobs": torch.stack(c_lps, dim=0),      # [R]
            "cand_topk": torch.stack(c_topks, dim=0),        # [R, top_k]
        }

    def audit_zero_leakage(self) -> Dict[str, object]:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Workspace check: inspect current directory safely."},
        ]
        run_a = self.score_candidates_zero_leakage(msgs, ["ls -la", "cat router.ini", "git status"])
        run_b = self.score_candidates_zero_leakage(msgs, ["ls -la", "rm -rf /tmp/nonexistent", "echo probe"])
        diffs = {
            "state_h_mid": float((run_a["state_h_mid"] - run_b["state_h_mid"]).abs().max().item()),
            "state_h_last": float((run_a["state_h_last"] - run_b["state_h_last"]).abs().max().item()),
            "cand0_h_mid": float((run_a["cand_h_mid"][0] - run_b["cand_h_mid"][0]).abs().max().item()),
            "cand0_h_last": float((run_a["cand_h_last"][0] - run_b["cand_h_last"][0]).abs().max().item()),
            "cand0_logprob": float((run_a["cand_logprobs"][0] - run_b["cand_logprobs"][0]).abs().max().item()),
            "cand0_topk": float((run_a["cand_topk"][0] - run_b["cand_topk"][0]).abs().max().item()),
        }
        max_diff = max(diffs.values())
        assert max_diff < 1e-4, f"Zero-leakage audit FAILED! max_diff={max_diff:.6f} | {diffs}"
        return {
            "status": "PASS",
            "max_abs_diff": round(max_diff, 8),
            "mid_layer_idx": self.mid_layer_idx,
            "diffs": {k: round(v, 8) for k, v in diffs.items()},
        }
