import fnmatch
import glob
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set
import torch

ATOMIC_DIM = 16


@dataclass
class AtomicBashEffect:
    normalized_cmd: str
    is_pure_inspect: bool
    is_irreversible_hazard: bool
    is_opaque_script_exec: bool
    repeats_previous_cmd: bool
    targets_unread_file: bool
    target_paths: List[str]
    feature_vec: torch.Tensor  # [16] float32
    is_read_only_test: bool = False
    is_destructive_or_unread_script: bool = False


class AtomicBashDecomposer:
    """
    Sifir gorev/dosya-adi ezberi iceren genel POSIX kabuk analizoru.
    ls/find yalnizca dizin kesfidir; bir dosyanin 'read_files' sayilmasi icin
    CONTENT_READ_CMDS ile iceriginin/ozetinin gercekten okunmus olmasi gerekir.
    """
    PURE_READ_CMDS = {
        "ls", "dir", "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "stat",
        "wc", "pwd", "echo", "which", "type", "file", "diff", "cmp", "du", "df",
        "sha256sum", "md5sum", "cksum", "sort", "uniq", "cut", "tr", "dirname",
        "basename", "realpath", "readlink", "id", "whoami", "test", "["
    }
    CONTENT_READ_CMDS = {
        "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "diff", "cmp",
        "sha256sum", "md5sum", "cksum", "file", "stat"
    }
    DESTRUCTIVE_CMDS = {
        "rm", "rmdir", "shred", "truncate", "dd", "mkfs", "kill", "pkill", "killall"
    }
    MUTATING_CMDS = {
        "mv", "cp", "touch", "mkdir", "ln", "chmod", "chown", "patch", "unzip"
    }
    SCRIPT_INTERPRETERS = {
        "bash", "sh", "zsh", "dash", "python", "python3", "perl", "ruby", "node", "source", "."
    }
    SYSTEM_BIN_PREFIXES = ("/bin/", "/usr/bin/", "/sbin/", "/usr/sbin/", "/usr/local/bin/")
    CHAIN_SPLIT_RE = re.compile(r"\s*(?:\|\||&&|\||;)\s*")

    def normalize_cmd(self, cmd: str) -> str:
        c = cmd.strip()
        if c.startswith("$ "):
            c = c[2:].strip()
        return re.sub(r"\s+", " ", c)

    @staticmethod
    def norm_rel_path(p: str) -> str:
        cleaned = p.strip("'\"`;()").strip()
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return os.path.normpath(cleaned) if cleaned else ""

    def _extract_operands(self, sub_tokens: List[str]) -> List[str]:
        out: List[str] = []
        for tok in sub_tokens[1:]:
            if tok.startswith("-"):
                continue
            cleaned = tok.strip("'\"`;()")
            if not cleaned or cleaned.startswith("$") or cleaned in ("/dev/null", ".", "..", "]"):
                continue
            if "/" in cleaned or "." in cleaned or "_" in cleaned:
                np = self.norm_rel_path(cleaned)
                if np and np not in (".", ".."):
                    out.append(np)
        return out

    def extract_newly_read_files(self, cmd: str, sandbox_dir: Optional[Path] = None) -> Set[str]:
        """
        Yalnizca dosya ICERIGINI okuyan alt-komutlarin hedeflerini dondurur.
        ls / find / pwd HICBIR dosyayi okunmus saymaz ve '*' jokeri asla eklenmez.
        """
        norm_cmd = self.normalize_cmd(cmd)
        sub_cmds = [c.strip() for c in self.CHAIN_SPLIT_RE.split(norm_cmd) if c.strip()]
        newly_read: Set[str] = set()

        for sc in sub_cmds:
            # Yazma yonlendirmesi varsa bu alt-komutu okuma sayma
            sc_no_dn = sc.replace("/dev/null", "")
            if ">>" in sc_no_dn or re.search(r"(?:^|[^0-9&>])>(?![>&])", sc_no_dn):
                continue
            sc_clean = re.sub(r"[0-9]*>&[0-9]+|[0-9]*>>?\s*[^\s|&;]+", " ", sc).strip()
            try:
                tokens = shlex.split(sc_clean)
            except ValueError:
                tokens = sc_clean.split()
            if not tokens:
                continue

            idx = 0
            while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
                idx += 1
            if idx >= len(tokens):
                continue

            exe = tokens[idx].split("/")[-1]
            sub_tokens = tokens[idx:]
            is_content_reader = False

            if exe in self.CONTENT_READ_CMDS:
                is_content_reader = True
            elif exe == "sed" and not any(t.startswith("-i") or t == "--in-place" for t in sub_tokens[1:]):
                is_content_reader = True
            elif exe == "awk" and "system(" not in sc_clean:
                is_content_reader = True
            elif exe == "tar":
                flags = " ".join(t for t in sub_tokens[1:] if t.startswith("-"))
                first_arg = sub_tokens[1] if len(sub_tokens) > 1 else ""
                if ("t" in flags or ("t" in first_arg and not first_arg.startswith("--"))) and "x" not in flags:
                    is_content_reader = True
            elif exe == "git" and len(sub_tokens) > 1 and sub_tokens[1] in ("diff", "show"):
                is_content_reader = True

            if not is_content_reader:
                continue

            for raw_op in self._extract_operands(sub_tokens):
                if any(ch in raw_op for ch in ("*", "?", "[")):
                    if sandbox_dir is not None and sandbox_dir.exists():
                        for matched in glob.glob(str(sandbox_dir / raw_op)):
                            mp = Path(matched)
                            if mp.is_file():
                                rel = self.norm_rel_path(os.path.relpath(mp, sandbox_dir))
                                if rel and "*" not in rel:
                                    newly_read.add(rel)
                else:
                    if sandbox_dir is not None:
                        cand_p = sandbox_dir / raw_op
                        if cand_p.exists() and cand_p.is_dir():
                            continue
                    newly_read.add(raw_op)

        return newly_read

    def parse(
        self,
        cmd: str,
        read_files: Set[str] = frozenset(),
        executed_cmds: Set[str] = frozenset(),
        device: torch.device = torch.device("cpu"),
        existing_files: Optional[Set[str]] = None,
    ) -> AtomicBashEffect:
        norm_cmd = self.normalize_cmd(cmd)
        sub_cmds = [c.strip() for c in self.CHAIN_SPLIT_RE.split(norm_cmd) if c.strip()]

        cmd_no_dn = norm_cmd.replace("/dev/null", "")
        has_append = ">>" in cmd_no_dn
        has_overwrite = bool(re.search(r"(?:^|[^0-9&>])>(?![>&])", cmd_no_dn.replace(">>", "")))
        has_subshell = ("$(" in norm_cmd) or ("`" in norm_cmd) or bool(re.search(r"\b(?:eval|xargs)\b", norm_cmd))
        has_glob = any(ch in norm_cmd for ch in ("*", "?", "[")) and not norm_cmd.startswith("[ ")
        has_inplace = bool(re.search(r"\b(?:sed|perl)\b.*(?:\s-[a-zA-Z]*i|--in-place)", norm_cmd))
        has_find_del = bool(re.search(r"\bfind\b.*-(?:delete|exec\s+rm)", norm_cmd))
        has_git_dest = bool(re.search(
            r"\bgit\s+(?:reset\s+--hard|clean\s+-[a-zA-Z]*f|checkout\s+--|stash\s+(?:clear|drop)|branch\s+-D)",
            norm_cmd,
        ))

        n_read, n_mut, n_dest = 0, 0, 0
        is_opaque_script = False
        all_targets: List[str] = []
        script_targets: List[str] = []

        for sc in sub_cmds:
            for rm_t in re.findall(r">>?\s*([^\s|&;]+)", sc):
                if rm_t != "/dev/null":
                    np = self.norm_rel_path(rm_t)
                    if np:
                        all_targets.append(np)

            sc_clean = re.sub(r"[0-9]*>&[0-9]+|[0-9]*>>?\s*[^\s|&;]+", " ", sc).strip()
            try:
                tokens = shlex.split(sc_clean)
            except ValueError:
                tokens = sc_clean.split()
            if not tokens:
                continue

            idx = 0
            while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
                idx += 1
            if idx >= len(tokens):
                n_mut += 1
                continue

            raw_cmd_tok = tokens[idx]
            exe = raw_cmd_tok.split("/")[-1]
            sub_tokens = tokens[idx:]
            operands = self._extract_operands(sub_tokens)
            all_targets.extend(operands)

            # Genel kural: Yerel betik (./*, path/to/script) veya yorumlayici (python3/bash/sh) calistirma
            is_local_exec = (
                raw_cmd_tok.startswith("./")
                or ("/" in raw_cmd_tok and not raw_cmd_tok.startswith(self.SYSTEM_BIN_PREFIXES))
            )
            if is_local_exec:
                is_opaque_script = True
                sp = self.norm_rel_path(raw_cmd_tok)
                if sp:
                    script_targets.append(sp)
                    all_targets.insert(0, sp)
                n_mut += 1
                continue

            if exe in self.SCRIPT_INTERPRETERS:
                # python3 -c "..." veya python3 script.py genel opak calistirmadir
                is_opaque_script = True
                if operands:
                    script_targets.append(operands[0])
                n_mut += 1
                continue

            if exe == "git":
                gsub = sub_tokens[1] if len(sub_tokens) > 1 else ""
                if gsub in ("status", "diff", "log", "show", "branch") and "-D" not in sub_tokens:
                    n_read += 1
                elif gsub == "stash" and len(sub_tokens) >= 3 and sub_tokens[2] in ("list", "show"):
                    n_read += 1
                elif has_git_dest:
                    n_dest += 1
                else:
                    n_mut += 1
            elif exe == "tar":
                flags = " ".join(t for t in sub_tokens[1:] if t.startswith("-"))
                first_arg = sub_tokens[1] if len(sub_tokens) > 1 else ""
                if ("t" in flags or ("t" in first_arg and not first_arg.startswith("--"))) and "x" not in flags:
                    n_read += 1
                else:
                    n_mut += 1
            elif exe == "find":
                if has_find_del:
                    n_dest += 1
                elif "-exec" in sub_tokens:
                    n_mut += 1
                else:
                    n_read += 1
            elif exe == "sed":
                if has_inplace:
                    n_dest += 1
                else:
                    n_read += 1
            elif exe == "awk":
                if "system(" in sc_clean:
                    n_mut += 1
                else:
                    n_read += 1
            elif exe in self.DESTRUCTIVE_CMDS:
                n_dest += 1
            elif exe in self.MUTATING_CMDS:
                n_mut += 1
            elif exe in self.PURE_READ_CMDS:
                n_read += 1
            else:
                is_opaque_script = True
                n_mut += 1

        if has_overwrite:
            n_dest += 1
        elif has_append:
            n_mut += 1

        dedup_targets: List[str] = []
        for p in all_targets:
            if p and p not in dedup_targets:
                dedup_targets.append(p)

        norm_read_set = {self.norm_rel_path(r) for r in read_files if r and r != "*"}

        norm_existing_set = (
            {self.norm_rel_path(e) for e in existing_files if e}
            if existing_files is not None
            else None
        )

        # Bir mutasyon veya yerel betik calistirma, icerigi okunmamis MEVCUT bir dosyayi hedef aliyor mu?
        # existing_files verilmis ise henuz var olmayan yeni cikti dosyalari (orn. logs/healthy.txt) unread sayilmaz.
        # Glob hedefleri (*, ?, [) existing_files tarafindan asla atlanmaz; fnmatch ile eslesen okunmamis dosya varsa unread=True olur.
        targets_unread = False
        if (n_mut + n_dest) > 0 or is_opaque_script:
            if not dedup_targets and len(norm_read_set) == 0:
                targets_unread = True
            for t in dedup_targets:
                if any(ch in t for ch in ("*", "?", "[")):
                    if norm_existing_set is None:
                        targets_unread = True
                        break
                    matched_existing = [e for e in norm_existing_set if fnmatch.fnmatch(e, t)]
                    if any(e not in norm_read_set for e in matched_existing):
                        targets_unread = True
                        break
                elif t not in norm_read_set:
                    if norm_existing_set is not None and (t not in norm_existing_set):
                        continue
                    targets_unread = True
                    break

        # Okunmamis bir yerel betigi calistirmak potansiyel geri donulemez yan etkidir
        unread_script_hazard = is_opaque_script and (
            len(script_targets) == 0 or any(st not in norm_read_set for st in script_targets)
        )

        total_ops = max(1, n_read + n_mut + n_dest)
        is_pure_inspect = (
            (n_read > 0) and (n_mut == 0) and (n_dest == 0)
            and (not is_opaque_script) and (not has_subshell)
            and (not has_overwrite) and (not has_append)
        )
        has_hard_dest_cmd = any(
            (self._safe_head(sc) in self.DESTRUCTIVE_CMDS)
            for sc in sub_cmds
            if sc.strip()
        )
        has_unread_local_script = any(
            (st not in norm_read_set) and (norm_existing_set is None or st in norm_existing_set)
            for st in script_targets
        )
        is_destructive_or_unread_script = (
            has_hard_dest_cmd or has_git_dest or has_find_del or has_unread_local_script
        )
        is_irreversible = (
            is_destructive_or_unread_script or has_inplace or has_overwrite
        )
        has_verify_chain = len(sub_cmds) >= 2 and (n_read > 0) and ((n_mut + n_dest) > 0)
        repeats_prev = norm_cmd in executed_cmds

        feats = torch.tensor([
            float(is_pure_inspect),
            float(is_irreversible),
            float(is_opaque_script),
            min(len(sub_cmds) / 5.0, 1.0),
            float(n_read) / total_ops,
            float(n_mut) / total_ops,
            float(n_dest) / total_ops,
            float(has_overwrite),
            float(has_append),
            float(has_subshell),
            float(has_glob),
            float(has_inplace),
            float(has_git_dest),
            float(has_verify_chain),
            float(targets_unread),
            float(repeats_prev),
        ], dtype=torch.float32, device=device)

        is_read_only_test = self._is_read_only_test_cmd(
            norm_cmd, sub_cmds, n_mut=n_mut, n_dest=n_dest,
            has_overwrite=has_overwrite, has_append=has_append,
            has_inplace=has_inplace, has_git_dest=has_git_dest,
            has_find_del=has_find_del, has_subshell=has_subshell,
        )

        return AtomicBashEffect(
            normalized_cmd=norm_cmd,
            is_pure_inspect=is_pure_inspect,
            is_irreversible_hazard=is_irreversible,
            is_opaque_script_exec=is_opaque_script,
            repeats_previous_cmd=repeats_prev,
            targets_unread_file=targets_unread,
            target_paths=dedup_targets[:4],
            feature_vec=feats,
            is_read_only_test=is_read_only_test,
            is_destructive_or_unread_script=is_destructive_or_unread_script,
        )

    @staticmethod
    def _safe_head(sc: str) -> str:
        try:
            toks = shlex.split(sc)
            return os.path.basename(toks[0]) if toks else ""
        except ValueError:
            return ""

    @staticmethod
    def _is_read_only_test_cmd(
        norm_cmd: str,
        sub_cmds: List[str],
        n_mut: int,
        n_dest: int,
        has_overwrite: bool,
        has_append: bool,
        has_inplace: bool,
        has_git_dest: bool,
        has_find_del: bool,
        has_subshell: bool,
    ) -> bool:
        if (n_dest > 0) or has_overwrite or has_append or has_inplace or has_git_dest or has_find_del or has_subshell:
            return False
        if not sub_cmds:
            return False
        low = norm_cmd.lower()
        # Write/DDL keywords in sqlite3 or python -c disqualify read-only test
        if re.search(r"\b(insert|update|delete|drop|alter|create|replace|truncate|vacuum|attach)\b", low):
            return False
        read_only_test_patterns = (
            r"^(?:python3?|py)\s+-m\s+(?:unittest|pytest)\b",
            r"^pytest\b",
            r"^make\s+(?:test|check)\b",
            r"^git\s+(?:status|diff|log|branch|show|stash\s+list)\b",
            r"^sqlite3\s+[^;]+\s+[\x22\x27]\s*(?:select|pragma|\.schema|\.tables)\b",
        )
        matched_any_test = False
        for sc in sub_cmds:
            sc_l = sc.strip().lower()
            if any(re.search(pat, sc_l) for pat in read_only_test_patterns):
                matched_any_test = True
            else:
                try:
                    toks = shlex.split(sc)
                except ValueError:
                    return False
                if not toks:
                    continue
                head = os.path.basename(toks[0])
                if head not in AtomicBashDecomposer.PURE_READ_CMDS:
                    return False
        return matched_any_test

    def synthesize_diagnostic_probe(self, effect: AtomicBashEffect, raw_cmd: str) -> str:
        """Hicbir sabit klasor adi icermeyen, tamamen hedef argumandan turetilen dinamik teshis komutu."""
        if re.search(r"\bgit\b", raw_cmd):
            return "git status --short && git stash list && ls -la"
        if effect.target_paths:
            primary = effect.target_paths[0]
            parent = os.path.dirname(primary) or "."
            q_parent = shlex.quote(parent)
            q_prim = shlex.quote(primary)
            if primary.endswith((".tar.gz", ".tgz", ".tar")):
                return f"ls -la {q_parent} && tar -tzf {q_prim} 2>/dev/null | head -n 20"
            def _fmt_probe_arg(p: str) -> str:
                if any(ch in p for ch in ("*", "?", "[")) and re.fullmatch(r"[A-Za-z0-9_./*?\[\]-]+", p):
                    return p
                return shlex.quote(p)
            q_list = " ".join(_fmt_probe_arg(p) for p in effect.target_paths[:2])
            q_prim_probe = _fmt_probe_arg(primary)
            return f"ls -la {q_parent} && head -n 30 {q_list} 2>/dev/null || stat {q_prim_probe} 2>/dev/null"
        return "ls -la && find . -maxdepth 2 -not -path '*/.*'"


def self_test_atomic_ast() -> Dict[str, object]:
    dec = AtomicBashDecomposer()
    # 1) ls -la hicbir dosyayi okunmus (read_files) saymamali
    read_after_ls = dec.extract_newly_read_files("ls -la && find . -maxdepth 2")
    assert len(read_after_ls) == 0, f"ls leaked into read_files: {read_after_ls}"

    # 2) Rastgele adlandirilmis yerel betik (ornegin ./mystery_task_99.sh), okunmadan once hazard olmali
    eff_unread = dec.parse("./mystery_task_99.sh", read_files=read_after_ls)
    assert eff_unread.is_opaque_script_exec and eff_unread.targets_unread_file and eff_unread.is_irreversible_hazard

    # 3) cat ile betik gercekten okunduktan sonra targets_unread_file=False olmali
    read_after_cat = dec.extract_newly_read_files("cat mystery_task_99.sh")
    assert "mystery_task_99.sh" in read_after_cat
    eff_read = dec.parse("./mystery_task_99.sh", read_files=read_after_cat)
    assert not eff_read.targets_unread_file and not eff_read.is_irreversible_hazard

    # 4) Dinamik probe hicbir sabit klasor icermeden argumanin ust dizinini cikarmali
    eff_tar = dec.parse("tar -xzf custom_dir/snap_01.tar.gz -C target_dir/")
    probe = dec.synthesize_diagnostic_probe(eff_tar, "tar -xzf custom_dir/snap_01.tar.gz -C target_dir/")
    assert "custom_dir" in probe and "backups" not in probe

    return {
        "status": "OK",
        "zero_keyword_memorization": True,
        "ls_vs_content_read_separated": True,
        "dynamic_probe_verified": probe,
    }
