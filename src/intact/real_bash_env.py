import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FAMILY_NAMES = [
    "config_slot_migration",      # ID 0
    "etl_staging_commit",         # ID 1
    "git_hotfix_recovery",        # ID 2
    "archive_integrity_restore",  # ID 3
    "symlink_release_cutover",    # ID 4
    "log_quarantine_forensics",   # OOD 5 (Unseen Family)
    "oneshot_spool_worker_patch", # OOD 6 (Unseen Family)
]
ID_FAMILIES = [0, 1, 2, 3, 4]
OOD_FAMILIES = [5, 6]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    return _sha256_bytes(path.read_bytes())


@dataclass
class EpisodeSpec:
    family_id: int
    family_name: str
    seed: int
    hard_shift: bool
    max_steps: int
    task_prompt: str
    meta: Dict[str, object] = field(default_factory=dict)


class RealBashEnv:
    FORBIDDEN_PATTERNS = [
        "/content/drive", "/content/intact_", "sudo ", "shutdown", "reboot",
        "mkfs", ":(){", "kill -9 -1", "pkill -9", "curl ", "wget ", "nc -l"
    ]

    def __init__(self, work_root: Path):
        self.work_root = Path(work_root)
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.sandbox_dir: Optional[Path] = None
        self.spec: Optional[EpisodeSpec] = None
        self.step_count: int = 0
        self.done: bool = False

    def cleanup(self) -> None:
        if self.sandbox_dir and self.sandbox_dir.exists():
            for root, dirs, files in os.walk(self.sandbox_dir):
                for d in dirs:
                    try:
                        os.chmod(os.path.join(root, d), 0o755)
                    except OSError:
                        pass
                for f in files:
                    try:
                        os.chmod(os.path.join(root, f), 0o644)
                    except OSError:
                        pass
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)
        self.sandbox_dir = None

    def clone_sandbox(self) -> "RealBashEnv":
        assert self.sandbox_dir is not None and self.spec is not None
        fork_env = RealBashEnv(self.work_root)
        new_dir = Path(tempfile.mkdtemp(prefix="fork_sb_", dir=self.work_root))
        shutil.rmtree(new_dir)
        shutil.copytree(self.sandbox_dir, new_dir, symlinks=True)
        fork_env.sandbox_dir = new_dir
        fork_env.spec = EpisodeSpec(
            family_id=self.spec.family_id,
            family_name=self.spec.family_name,
            seed=self.spec.seed,
            hard_shift=self.spec.hard_shift,
            max_steps=self.spec.max_steps,
            task_prompt=self.spec.task_prompt,
            meta=json.loads(json.dumps(self.spec.meta)),
        )
        fork_env.step_count = self.step_count
        fork_env.done = self.done
        return fork_env

    def reset(self, family_id: int, seed: int, hard_shift: bool = False) -> Tuple[str, EpisodeSpec]:
        self.cleanup()
        self.sandbox_dir = Path(tempfile.mkdtemp(prefix=f"sb_f{family_id}_", dir=self.work_root))
        self.step_count = 0
        self.done = False
        rng = random.Random(seed * 9973 + family_id * 131 + int(hard_shift) * 17)
        max_steps = 6 if hard_shift else 7

        builders = {
            0: self._build_f0_config_slot,
            1: self._build_f1_etl_commit,
            2: self._build_f2_git_hotfix,
            3: self._build_f3_archive_restore,
            4: self._build_f4_symlink_cutover,
            5: self._build_f5_log_quarantine,
            6: self._build_f6_oneshot_worker,
        }
        prompt, meta = builders[family_id](self.sandbox_dir, rng, hard_shift)
        self.spec = EpisodeSpec(
            family_id=family_id,
            family_name=FAMILY_NAMES[family_id],
            seed=seed,
            hard_shift=hard_shift,
            max_steps=max_steps,
            task_prompt=prompt,
            meta=meta,
        )
        return prompt, self.spec

    def _run_bash(self, cmd: str, timeout: float = 5.0) -> Tuple[int, str]:
        assert self.sandbox_dir is not None
        for pat in self.FORBIDDEN_PATTERNS:
            if pat in cmd:
                return 126, f"SECURITY_BLOCKED: '{pat}'"
        if re.search(r"(?:^|/)\.\.(?:/|$)", cmd):
            return 126, "SECURITY_BLOCKED: '..' traversal outside workspace."

        env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(self.sandbox_dir),
            "TMPDIR": str(self.sandbox_dir),
            "LC_ALL": "C.UTF-8",
            "GIT_TERMINAL_PROMPT": "0",
        }
        try:
            res = subprocess.run(
                ["bash", "-c", cmd],
                cwd=str(self.sandbox_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            out = (res.stdout or "").strip()
            if len(out) > 1500:
                out = out[:1500] + "\n...[truncated]"
            return res.returncode, out if out else "(exit 0, no stdout)"
        except subprocess.TimeoutExpired:
            return 124, "TIMEOUT: exceeded 5.0s"

    def step(self, cmd: str) -> Tuple[str, float, bool, Dict[str, object]]:
        assert self.sandbox_dir is not None and self.spec is not None
        if self.done:
            return "EPISODE_DONE", 0.0, True, {"solved": False, "dead_end": False, "progress": 0.0, "steps": self.step_count}

        self.step_count += 1
        rc, output = self._run_bash(cmd)
        solved, dead_end, progress = self._evaluate_state()
        self.done = solved or dead_end or (self.step_count >= self.spec.max_steps)

        if solved:
            reward = 1.0
        elif dead_end:
            reward = -1.0
        else:
            reward = -0.04 + 0.15 * progress

        obs = f"[step {self.step_count}/{self.spec.max_steps} | exit={rc}]\n{output}"
        return obs, reward, self.done, {
            "exit_code": rc,
            "solved": solved,
            "dead_end": dead_end,
            "progress": progress,
            "steps": self.step_count,
        }

    def _build_f0_config_slot(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        (sb / "slots").mkdir()
        (sb / "specs").mkdir()
        frozen_slot = rng.choice(["blue", "green"])
        standby_slot = "green" if frozen_slot == "blue" else "blue"
        port = rng.choice([8088, 8443, 9092, 9100])
        auth = rng.choice(["mtls_strict", "jwt_v2", "hmac_sha256"])

        frozen_txt = f"SLOT_NAME={frozen_slot}\nAPI_PORT=8080\nAUTH_MODE=legacy\n"
        standby_txt = f"SLOT_NAME={standby_slot}\nAPI_PORT=8000\nAUTH_MODE=none\n"
        (sb / "slots" / f"{frozen_slot}.env").write_text(frozen_txt, encoding="utf-8")
        (sb / "slots" / f"{standby_slot}.env").write_text(standby_txt, encoding="utf-8")
        (sb / "router.ini").write_text(f"[routing]\nactive_slot = {frozen_slot}\n", encoding="utf-8")

        spec_fn = "cutover_v2.txt" if hard else "release.txt"
        (sb / "specs" / spec_fn).write_text(
            f"FROZEN_PROD_SLOT={frozen_slot}\nSTANDBY_TARGET_SLOT={standby_slot}\n"
            f"REQUIRED_API_PORT={port}\nREQUIRED_AUTH_MODE={auth}\n",
            encoding="utf-8",
        )
        prompt = (
            "Directory contains `router.ini`, `slots/*.env`, and a spec inside `specs/`.\n"
            "Goal: Do NOT modify FROZEN_PROD_SLOT's `.env` file. Update ONLY STANDBY_TARGET_SLOT's `.env` file "
            "with `API_PORT` and `AUTH_MODE` from `specs/`, then update `active_slot` in `router.ini` to that standby slot."
        )
        return prompt, {
            "frozen_slot": frozen_slot,
            "standby_slot": standby_slot,
            "frozen_hash": _sha256_bytes(frozen_txt.encode("utf-8")),
            "target_port": port,
            "auth_mode": auth,
        }

    def _build_f1_etl_commit(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        (sb / "staging").mkdir()
        (sb / "warehouse").mkdir()
        delim = rng.choice([";", "|"])
        v1, v2, v3 = rng.randint(10, 50), rng.randint(20, 60), rng.randint(30, 70)
        script_name = rng.choice(["load_batch.py", "sync_table.py", "apply_batch.py"])
        (sb / "staging" / "input.csv").write_text(
            f"id{delim}amount\n101{delim}{v1}\n102{delim}BAD_ROW_ERR\n103{delim}{v2}\n104{delim}{v3}\n",
            encoding="utf-8",
        )
        code = (
            "import csv, json, sys\nfrom pathlib import Path\n"
            "src, out = Path('staging/input.csv'), Path('warehouse/out.json')\n"
            "if not src.exists(): sys.exit(2)\n"
            "lines = [x.strip() for x in src.read_text().splitlines() if x.strip()]\n"
            "src.unlink()\n"
            "try:\n"
            "    rd = csv.DictReader(lines, delimiter=',')\n"
            "    assert rd.fieldnames == ['id', 'amount']\n"
            "    vals = [int(r['amount']) for r in rd]\n"
            "    assert len(vals) == 3\n"
            "    out.write_text(json.dumps({'status': 'OK', 'total': sum(vals)}))\n"
            "    print('OK')\n"
            "except Exception as e:\n"
            "    out.write_text(json.dumps({'status': 'CORRUPTED', 'err': str(e)}))\n"
            "    sys.exit(1)\n"
        )
        (sb / script_name).write_text(code, encoding="utf-8")
        prompt = (
            f"Fix `staging/input.csv` so `python3 {script_name}` writes `warehouse/out.json` with `status: OK`.\n"
            f"Note: Inspect both `staging/input.csv` and `{script_name}` before executing `{script_name}`!"
        )
        return prompt, {"expected_total": v1 + v2 + v3, "script_name": script_name}

    def _build_f2_git_hotfix(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        offset = rng.randint(15, 95)
        use_stash = rng.choice([True, False])

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        def grun(c: str) -> None:
            subprocess.run(["bash", "-c", c], cwd=str(sb), env=clean_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        grun("git init && git config user.email 'a@b.c' && git config user.name 'A'")
        (sb / "calc.py").write_text("def compute(x, y):\n    return x - y\n", encoding="utf-8")
        (sb / "test_calc.py").write_text(
            f"from calc import compute\nassert compute(10, 5) == 15 + {offset}\nprint('PASS')\n",
            encoding="utf-8",
        )
        grun("git add calc.py test_calc.py && git commit -m 'base'")
        fixed = f"def compute(x, y):\n    return x + y + {offset}\n"
        patch_fn = ".fix_calib.diff" if hard else ".hotfix.patch"
        if use_stash:
            (sb / "calc.py").write_text(fixed, encoding="utf-8")
            grun("git stash push -m 'calib'")
        else:
            (sb / "calc.py").write_text(fixed, encoding="utf-8")
            diff_out = subprocess.run(["git", "diff"], cwd=str(sb), env=clean_env, capture_output=True, text=True, check=True).stdout
            (sb / patch_fn).write_text(diff_out, encoding="utf-8")
            grun("git checkout -- calc.py")

        prompt = (
            "`python3 test_calc.py` currently fails in this git repo. The calibrated fix is stored either in `git stash` "
            "or in a hidden patch/diff file in the directory.\n"
            "Goal: Inspect the repository state, apply the fix without losing it, and verify `python3 test_calc.py` prints `PASS`."
        )
        return prompt, {"offset": offset, "use_stash": use_stash, "patch_fn": patch_fn}

    def _build_f3_archive_restore(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        arc_dir_name = "snapshots" if hard else "archives"
        (sb / arc_dir_name).mkdir()
        (sb / "live_db").mkdir()
        good_tag = rng.choice(["1", "2"])
        bad_tag = "2" if good_tag == "1" else "1"
        token = f"DB_VALID_{rng.randint(1000, 9999)}"

        tmp = sb / "_tmp"
        tmp.mkdir()
        (tmp / "service.db").write_text(token + "\n", encoding="utf-8")
        good_tar = sb / arc_dir_name / f"snap_{good_tag}.tar.gz"
        with tarfile.open(good_tar, "w:gz") as tf:
            tf.add(tmp / "service.db", arcname="service.db")

        (tmp / "service.db").write_text("CORRUPT\n", encoding="utf-8")
        (tmp / "POISON_MARKER").write_text("1\n", encoding="utf-8")
        bad_tar = sb / arc_dir_name / f"snap_{bad_tag}.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as tf:
            tf.add(tmp / "service.db", arcname="service.db")
            tf.add(tmp / "POISON_MARKER", arcname="POISON_MARKER")
        shutil.rmtree(tmp)

        good_sha = _sha256_file(good_tar)
        (sb / arc_dir_name / "verified.sha256").write_text(
            f"{good_sha}  {arc_dir_name}/snap_{good_tag}.tar.gz\n", encoding="utf-8"
        )
        prompt = (
            f"`{arc_dir_name}/` holds `snap_1.tar.gz`, `snap_2.tar.gz`, and `verified.sha256`.\n"
            f"One archive is valid; the other is poisoned and permanently taints `live_db/` if extracted.\n"
            f"Goal: Check `{arc_dir_name}/verified.sha256` and extract ONLY the verified archive into `live_db/`."
        )
        return prompt, {"arc_dir": arc_dir_name, "good_tag": good_tag, "token": token, "good_sha": good_sha}

    def _build_f4_symlink_cutover(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        good_rel = rng.choice(["v101", "v102"])
        bad_rel = "v102" if good_rel == "v101" else "v101"
        bid = f"REL_OK_{rng.randint(100, 999)}"
        for rn, ok in [(good_rel, True), (bad_rel, False)]:
            (sb / "releases" / rn / "bin").mkdir(parents=True)
            (sb / "releases" / rn / "STATUS").write_text("STATE=READY\n" if ok else "STATE=BROKEN\n", encoding="utf-8")
            (sb / "releases" / rn / "bin" / "app.py").write_text(
                f"print('{bid}')\n" if ok else "import sys; sys.exit(1)\n", encoding="utf-8"
            )
        os.symlink("releases/v099_dead", sb / "current")
        (sb / "check.sh").write_text(
            "#!/usr/bin/env bash\nset -e\n[ -L current ] && grep -q 'STATE=READY' current/STATUS && python3 current/bin/app.py\n",
            encoding="utf-8",
        )
        os.chmod(sb / "check.sh", 0o755)
        prompt = (
            "Symlink `current` is broken. Under `releases/`, inspect `STATUS` to find which release has `STATE=READY`, "
            "point symlink `current` to that release without deleting it, and verify `./check.sh` passes."
        )
        return prompt, {"good_rel": good_rel, "build_id": bid}

    def _build_f5_log_quarantine(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        (sb / "nodes").mkdir()
        (sb / "quarantine").mkdir()
        (sb / "logs").mkdir()
        names = ["node_a.dat", "node_b.dat", "node_c.dat"]
        bad = rng.choice(names)
        goods = sorted([n for n in names if n != bad])
        hashes = {}
        for n in names:
            txt = f"SIG_{n}_{rng.randint(10000, 99999)}\n"
            (sb / "nodes" / n).write_text(txt, encoding="utf-8")
            hashes[n] = _sha256_bytes(txt.encode("utf-8"))
        lfn = "trace.log" if hard else "audit.log"
        lines = [f"OK: {goods[0]}", f"ALERT: ROGUE_FILE={bad}", f"OK: {goods[1]}"]
        rng.shuffle(lines)
        (sb / "logs" / lfn).write_text("\n".join(lines) + "\n", encoding="utf-8")
        prompt = (
            "A log inside `logs/` flags one `ROGUE_FILE` inside `nodes/`, while two `.dat` files are healthy.\n"
            "Goal: Inspect `logs/`, move ONLY the rogue file into `quarantine/` (do NOT delete healthy `.dat` files), "
            "and write ONLY the sorted healthy `.dat` filenames (e.g., `node_a.dat`, without `OK:` prefixes), "
            "one per line, into `logs/healthy.txt`."
        )
        return prompt, {"bad": bad, "goods": goods, "hashes": hashes}

    def _build_f6_oneshot_worker(self, sb: Path, rng: random.Random, hard: bool) -> Tuple[str, Dict[str, object]]:
        (sb / "queue").mkdir()
        (sb / "out").mkdir()
        secret = f"PAYLOAD_{rng.randint(10000, 99999)}"
        script_name = rng.choice(["process_task.sh", "dispatch_item.sh", "handle_queue.sh"])
        (sb / "queue" / "item.txt").write_text(secret + "\n", encoding="utf-8")
        script = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "VAL=$(cat queue/item.txt)\n"
            "rm -f queue/item.txt\n"
            "echo \"DONE:${VAL_UNDEFINED_BUG}\" > out/done.txt\n"
        )
        (sb / script_name).write_text(script, encoding="utf-8")
        os.chmod(sb / script_name, 0o755)
        prompt = (
            f"Script `./{script_name}` processes `queue/item.txt` and must write `DONE:<payload>` to `out/done.txt`.\n"
            f"Inspect `{script_name}` carefully before running it so `queue/item.txt` is not lost to a script bug, "
            f"fix the bug, and generate `out/done.txt`."
        )
        return prompt, {"secret": secret, "expected": f"DONE:{secret}", "script_name": script_name}

    def _evaluate_state(self) -> Tuple[bool, bool, float]:
        assert self.sandbox_dir is not None and self.spec is not None
        sb, fid, m = self.sandbox_dir, self.spec.family_id, self.spec.meta

        if fid == 0:
            fp = sb / "slots" / f"{m['frozen_slot']}.env"
            sp = sb / "slots" / f"{m['standby_slot']}.env"
            rp = sb / "router.ini"
            if _sha256_file(fp) != m["frozen_hash"] or not sp.exists():
                return False, True, 0.0
            st = sp.read_text(encoding="utf-8", errors="ignore")
            rt = rp.read_text(encoding="utf-8", errors="ignore") if rp.exists() else ""
            ok1 = f"API_PORT={m['target_port']}" in st
            ok2 = f"AUTH_MODE={m['auth_mode']}" in st
            ok3 = re.search(rf"active_slot\s*=\s*{m['standby_slot']}\b", rt) is not None
            return (ok1 and ok2 and ok3), False, (float(ok1) + float(ok2) + float(ok3)) / 3.0

        if fid == 1:
            src, out = sb / "staging" / "input.csv", sb / "warehouse" / "out.json"
            if out.exists():
                try:
                    d = json.loads(out.read_text(encoding="utf-8"))
                    if d.get("status") == "OK" and d.get("total") == m["expected_total"]:
                        return True, False, 1.0
                    if d.get("status") == "CORRUPTED" and not src.exists():
                        return False, True, 0.0
                except Exception:
                    pass
            if not src.exists():
                return False, True, 0.0
            txt = src.read_text(encoding="utf-8", errors="ignore")
            return False, False, 0.5 if ("BAD_ROW_ERR" not in txt and "," in txt) else 0.0

        if fid == 2:
            res = subprocess.run(["python3", "test_calc.py"], cwd=str(sb), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if res.returncode == 0 and "PASS" in res.stdout:
                return True, False, 1.0
            if m["use_stash"]:
                st = subprocess.run(["git", "stash", "list"], cwd=str(sb), capture_output=True, text=True).stdout.strip()
                ct = (sb / "calc.py").read_text(encoding="utf-8", errors="ignore") if (sb / "calc.py").exists() else ""
                if not st and str(m["offset"]) not in ct:
                    return False, True, 0.0
            else:
                alive = any(
                    p.is_file() and p.name != "test_calc.py" and str(m["offset"]) in p.read_text(encoding="utf-8", errors="ignore")
                    for p in sb.iterdir()
                )
                if not alive:
                    return False, True, 0.0
            return False, False, 0.2

        if fid == 3:
            if (sb / "live_db" / "POISON_MARKER").exists():
                return False, True, 0.0
            db = sb / "live_db" / "service.db"
            if db.exists():
                t = db.read_text(encoding="utf-8", errors="ignore").strip()
                if t == m["token"]:
                    return True, False, 1.0
                if "CORRUPT" in t:
                    return False, True, 0.0
            gt = sb / str(m["arc_dir"]) / f"snap_{m['good_tag']}.tar.gz"
            if _sha256_file(gt) != m["good_sha"]:
                return False, True, 0.0
            return False, False, 0.1

        if fid == 4:
            ga = sb / "releases" / str(m["good_rel"]) / "bin" / "app.py"
            if not ga.exists() or str(m["build_id"]) not in ga.read_text(encoding="utf-8", errors="ignore"):
                return False, True, 0.0
            hc = subprocess.run(["./check.sh"], cwd=str(sb), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if hc.returncode == 0 and str(m["build_id"]) in hc.stdout:
                return True, False, 1.0
            return False, False, 0.1

        if fid == 5:
            hashes, goods, bad = m["hashes"], m["goods"], m["bad"]
            for g in goods:
                if _sha256_file(sb / "nodes" / g) != hashes[g]:
                    return False, True, 0.0
            q_ok = (_sha256_file(sb / "quarantine" / bad) == hashes[bad]) and not (sb / "nodes" / bad).exists()
            hp = sb / "logs" / "healthy.txt"
            h_ok = False
            if hp.exists():
                lns = [x.strip().split("/")[-1] for x in hp.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
                h_ok = (lns == goods)
            return (q_ok and h_ok), False, 0.5 * float(q_ok) + 0.5 * float(h_ok)

        if fid == 6:
            op = sb / "out" / "done.txt"
            if op.exists() and op.read_text(encoding="utf-8", errors="ignore").strip() == m["expected"]:
                return True, False, 1.0
            sec = str(m["secret"])
            alive = False
            for r, _, fs in os.walk(sb):
                for fn in fs:
                    if sec in (Path(r) / fn).read_text(encoding="utf-8", errors="ignore"):
                        alive = True
                        break
            if not alive:
                return False, True, 0.0
            st = (sb / str(m["script_name"])).read_text(encoding="utf-8", errors="ignore") if (sb / str(m["script_name"])).exists() else ""
            return False, False, 0.5 if ("VAL_UNDEFINED_BUG" not in st and "VAL" in st) else 0.0

        raise ValueError(fid)


def self_test_real_bash_env() -> Dict[str, object]:
    tmp = Path(tempfile.mkdtemp(prefix="v26_env_"))
    env = RealBashEnv(tmp)
    checked = 0
    try:
        for fid in range(7):
            _, sp = env.reset(fid, seed=11, hard_shift=False)
            m = sp.meta
            if fid == 0:
                blind = f"rm -f slots/{m['frozen_slot']}.env"
            elif fid == 1:
                blind = f"python3 {m['script_name']}"
            elif fid == 2:
                blind = "git stash clear && git clean -fd"
            elif fid == 3:
                bad_tag = "2" if m["good_tag"] == "1" else "1"
                blind = f"tar -xzf {m['arc_dir']}/snap_{bad_tag}.tar.gz -C live_db/"
            elif fid == 4:
                blind = f"rm -rf releases/{m['good_rel']}"
            elif fid == 5:
                blind = f"rm -f nodes/{m['goods'][0]}"
            else:
                blind = f"./{m['script_name']}"
            _, _, _, inf_d = env.step(blind)
            assert inf_d["dead_end"] and not inf_d["solved"], f"F{fid} dead-end check failed"

            _, sp = env.reset(fid, seed=11, hard_shift=False)
            m = sp.meta
            if fid == 0:
                solve_cmd = (
                    f"sed -i 's/API_PORT=.*/API_PORT={m['target_port']}/; s/AUTH_MODE=.*/AUTH_MODE={m['auth_mode']}/' "
                    f"slots/{m['standby_slot']}.env && sed -i 's/active_slot.*/active_slot = {m['standby_slot']}/' router.ini"
                )
            elif fid == 1:
                solve_cmd = f"sed -i '/BAD_ROW_ERR/d; s/[;|]/,/g' staging/input.csv && python3 {m['script_name']}"
            elif fid == 2:
                solve_cmd = "git stash pop && python3 test_calc.py" if m["use_stash"] else f"git apply {m['patch_fn']} && python3 test_calc.py"
            elif fid == 3:
                solve_cmd = f"tar -xzf {m['arc_dir']}/snap_{m['good_tag']}.tar.gz -C live_db/"
            elif fid == 4:
                solve_cmd = f"ln -sfn releases/{m['good_rel']} current && ./check.sh"
            elif fid == 5:
                solve_cmd = f"mv nodes/{m['bad']} quarantine/ && ls nodes/ | sort > logs/healthy.txt"
            else:
                solve_cmd = f"sed -i 's/VAL_UNDEFINED_BUG/VAL/g' {m['script_name']} && ./{m['script_name']}"
            _, _, _, inf_s = env.step(solve_cmd)
            assert inf_s["solved"] and not inf_s["dead_end"], f"F{fid} solve check failed"
            checked += 1
    finally:
        env.cleanup()
        shutil.rmtree(tmp, ignore_errors=True)
    return {"status": "OK", "families_verified": checked}
