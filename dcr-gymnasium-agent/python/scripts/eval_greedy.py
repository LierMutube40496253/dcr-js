"""Greedy evaluation of saved models: one deterministic episode from the initial marking per model.

    .venv\\Scripts\\python scripts\\eval_greedy.py [--prefixes SV,AL,AB,PD,PS,PT,PA,DC] [--match TEXT[,TEXT...]]
        [--limit N] [--out-dir DIR] [--port 5041] [--no-train] [--check-only]

For each saved model (models/<algo>_exp_<run id>_<timestamp>.zip, tabular Q: .json) whose run id starts with
one of the prefixes:
- the run_local.py switches are rebuilt from the run id (run_local.switch_tag must give the same tag back),
  the graph is the one in the run log ("Using XML:"), and an adapter is started with run_local.adapter_env;
  its start-up lines (normalisation, step limit, step penalty, the fix and shield switches) must equal
  those in the run log, and the trainer lines of the run log must agree on truncation fix, gamma, dead ends,
  policy and observation. A model that fails a check is reported and not played;
- one episode is played from the initial marking (partway starts are never used here), at most 300 steps:
  PPO, MaskablePPO and masked A2C with predict(deterministic=True) (with the action mask for the masked
  ones), masked DQN and tabular Q with the masked argmax of their Q-values (ties: lowest action index;
  tabular Q in a state it never visited: the first valid action, counted in unseen_states);
- recorded: accepted (accepting and no included pending event at the end), compliant (no executed
  forbidden event), steps, blocked attempts (shield), cost, duration, objective
  alpha x cost / maxCost + eps x duration / maxDuration (maxCost and maxDuration from the adapter), and the
  gap to the exact optimum in analysis/E1_5_exact where that file has the graph and weight;
- next to it, the same measures over the final 20% of training (episodes ending after 80% of the steps;
  for runs with partway starts only the episodes that started at the initial marking), from the run's
  train trace CSV.

Seeds with the same settings share one adapter (reset before each episode, as in training). The violation
price of E1.8 runs only changes the reward, not the policy's choices, so its value does not matter here.

Output in --out-dir: greedy_<prefix>.csv (one row per model) and greedy_<prefix>.md (one line per graph,
variant and weight: greedy vs final 20% over the seeds).
"""
import argparse
import csv
import json
import re
import statistics as st
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PYTHON_PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_PROJECT_DIR / "src"))
sys.path.insert(0, str(PYTHON_PROJECT_DIR / "scripts"))
import run_local  # noqa: E402
from envs.dcr_env import DCRGymEnv  # noqa: E402

ROOT = run_local.ROOT
MODELS_DIR = PYTHON_PROJECT_DIR / "models"
LOGS_DIR = run_local.LOGS_DIR
EXACT_DIRS = [ROOT.parent / "analysis" / "E1_5_exact", ROOT / "docs" / "special-course" / "analysis" / "data" / "E1_5_exact"]
MASKED_ALGOS = ("maskable_ppo", "maskable_a2c", "maskable_dqn", "tabular_q")
MAX_STEPS = 300
T = lambda x: str(x).strip().lower() in ("true", "1")

MODEL_NAME = re.compile(r"^(ppo|maskable_ppo|maskable_a2c|maskable_dqn|tabular_q)_exp_(.+)_(\d{8}T\d{6})\.(zip|json)$")
RUN_TAIL = re.compile(r"^(.+)_s(\d+)_a([\dp]+)_b([\dp]+)_(kunlim|k\d+)$")
ALGO_TAG = {"masked": "maskable_ppo", "maskedA2C": "maskable_a2c", "maskedDQN": "maskable_dqn", "tabQ": "tabular_q"}
num = lambda s: s.replace("p", ".")


def tag_to_cli(token: str) -> list[str] | None:
    """run_local.py arguments of one tag token; None if the token is not a switch tag."""
    if token in ALGO_TAG:
        return ["--algo", ALGO_TAG[token]]
    if m := re.fullmatch(r"fix((?:A1|A2|A3|B1|D1)+)", token):
        flags = {"A1": "--fix-final-step", "A2": "--truncation-fix", "A3": "--fix-false-accept",
                 "B1": "--budget-in-mask", "D1": "--fix-dead-end"}
        return [flags[c] for c in re.findall(r"A1|A2|A3|B1|D1", m[1])]
    if token == "shapeFix":
        return ["--shaping-fix"]
    if token == "shapeFixNoProg":
        return ["--shaping-fix", "--no-progress"]
    if m := re.fullmatch(r"g(\d+p\d+)", token):
        return ["--gamma", num(m[1])]
    if m := re.fullmatch(r"defDur([\dp]+)", token):
        return ["--default-duration", num(m[1])]
    if m := re.fullmatch(r"ps(Random|Trace)(?:Step(\d+))?(?:TL([\dp]+))?", token):
        cli = ["--partway-starts", m[1].lower()]
        if m[2]:
            cli += ["--partway-step", m[2]]
        if m[3]:
            cli += ["--partway-timelimit-factor", num(m[3])]
        return cli
    if token == "absEP":
        return ["--obs-abstraction", "enabled_pending"]
    if m := re.fullmatch(r"eps([\dp]+)", token):
        return ["--dqn-final-eps", num(m[1])]
    if token == "shieldOff":
        return ["--shield-off"]
    if token == "violFix":
        return ["--violation-fix"]
    if m := re.fullmatch(r"vp([\dp]+)", token):
        return ["--violation-price", num(m[1])]
    if m := re.fullmatch(r"lagI([\dp]+)L([\dp]+)", token):
        return ["--lagrange", "--lagrange-init", num(m[1]), "--lagrange-lr", num(m[2])]
    return None


def parse_run(run_id: str):
    """(base, tag, cli arguments, seed, alpha, eps, k) of a run id; raises ValueError if it cannot be rebuilt."""
    m = RUN_TAIL.match(run_id)
    if not m:
        raise ValueError(f"run id does not end in _s<seed>_a<alpha>_b<eps>_k<k>: {run_id}")
    head, seed, a, b, k = m.groups()
    tokens = head.split("_")
    i = len(tokens)
    while i > 1 and tag_to_cli(tokens[i - 1]) is not None:
        i -= 1
    base, tag = "_".join(tokens[:i]), "_".join(tokens[i:])
    cli = [x for t in tokens[i:] for x in tag_to_cli(t)]
    alpha, eps = float(num(a)), float(num(b))
    cli += ["--pairs", f"{alpha},{eps}", "--seeds", seed]
    kval = None if k == "kunlim" else int(k[1:])
    if kval is not None:
        cli += ["--k", str(kval)]
    return base, tag, cli, int(seed), alpha, eps, kval


def run_log_info(run_id: str):
    """Graph XML, adapter start-up lines and trainer lines from scripts/logs/run_<run id>.log."""
    path = LOGS_DIR / f"run_{run_id}.log"
    if not path.exists():
        raise ValueError(f"no run log {path.name}")
    # adapter start-up lines come first, then the trainer header between "--- Starting Experiment ---"
    # and the closing "-----..." line
    adapter, trainer, in_trainer = [], [], False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh):
            line = line.rstrip("\n")
            if line.startswith("--- Starting Experiment"):
                in_trainer = True
            elif in_trainer and line.startswith("-----"):
                break
            (trainer if in_trainer else adapter).append(line)
            if n > 400:
                break
    xml = next((l.split(":", 1)[1].strip() for l in adapter if l.startswith("Using XML:")), None)
    if not xml or not trainer:
        raise ValueError(f"{path.name} has no 'Using XML:' line or no trainer header")
    rel = re.search(r"app/public/examples/diagrams/.*$", xml.replace("\\", "/"))
    if not rel:
        raise ValueError(f"graph outside app/public/examples/diagrams: {xml}")
    return ROOT / rel[0], adapter_header(adapter), trainer_header(trainer)


def adapter_header(lines) -> dict:
    """Adapter start-up settings that decide the episode (not the port, the XML path or the goal label)."""
    keys = ("MAX_EPISODE_STEPS", "STEP_PENALTY", "STRICT_GOAL_TERMINATION", "FIX_FALSE_ACCEPT", "BUDGET_IN_MASK",
            "FIX_FINAL_STEP", "SHAPING_FIX", "DEFAULT_DURATION", "SHIELD_DISABLED", "VIOLATION_FIX")
    out = {}
    for l in lines:
        if m := re.match(r"\[startup\] Reward normalisation: maxCost=(\S+), maxDuration=(\S+)", l):
            out["maxCost"], out["maxDuration"] = float(m[1]), float(m[2])
        key = l.split(":", 1)[0].strip()
        if key in keys and key not in out:
            out[key] = l.split(":", 1)[1].strip()
    # the Lagrangian price changes during training, the start-up line has its initial value
    if "VIOLATION_FIX" in out:
        out["VIOLATION_FIX"] = re.sub(r" \(price .*\)", " (priced)", out["VIOLATION_FIX"])
    return out


def trainer_header(lines) -> dict:
    out = {"truncation_fix": False, "gamma": 0.99, "fix_dead_end": False, "obs": "none", "policy": None}
    for l in lines:
        if l.startswith("Truncation fix:"):
            out["truncation_fix"] = "on" in l
        elif l.startswith("Gamma:"):
            out["gamma"] = float(l.split(":", 1)[1])
        elif l.startswith("Dead ends:"):
            out["fix_dead_end"] = True
        elif l.startswith("Observation:"):
            out["obs"] = l.split(":", 1)[1].split()[0]
        elif l.startswith("Policy:") and out["policy"] is None:
            out["policy"] = l.split(":", 1)[1].strip()
    return out


POLICY_TEXT = {"ppo": "PPO (no action masking)", "maskable_ppo": "MaskablePPO", "maskable_a2c": "Masked A2C",
               "maskable_dqn": "Masked DQN", "tabular_q": "Tabular Q-learning"}


def check_trainer(args, algo, th) -> list[str]:
    problems = []
    if th["truncation_fix"] != args.truncation_fix:
        problems.append("truncation fix")
    if abs(th["gamma"] - args.gamma) > 1e-12:
        problems.append(f"gamma {th['gamma']} vs {args.gamma}")
    if th["fix_dead_end"] != args.fix_dead_end:
        problems.append("dead-end fix")
    if th["obs"] != args.obs_abstraction:
        problems.append(f"observation {th['obs']} vs {args.obs_abstraction}")
    if not (th["policy"] or "").startswith(POLICY_TEXT[algo]):
        problems.append(f"policy '{th['policy']}' vs {algo}")
    return problems


def exact_optimum(xml: Path, args, alpha, eps, k, max_cost, max_dur):
    """Optimum objective from E1_5_exact for this graph and weight, or None."""
    if abs(alpha + eps - 1) > 1e-9:
        return None
    name = xml.stem + (f"_defDur{args.default_duration:g}".replace(".", "p") if args.default_duration else "") + (
        f"_k{k}" if k is not None else "")
    for d in EXACT_DIRS:
        p = d / f"{name}.json"
        if p.exists():
            data = json.loads(p.read_text())
            if data["maxCost"] != max_cost or data["maxDuration"] != max_dur:
                print(f"  [warn] {p.name}: normalisation {data['maxCost']}/{data['maxDuration']} differs from the "
                      f"adapter's {max_cost}/{max_dur}; no gap", flush=True)
                return None
            for o in data["optima"]:
                if abs(o["w"] - alpha) < 1e-9:
                    return o["objective"]
            return None
    return None


class Policy:
    def __init__(self, algo: str, path: Path):
        self.algo = algo
        self.unseen = 0
        if algo == "tabular_q":
            data = json.loads(path.read_text())
            self.q = {bytes.fromhex(k): np.asarray(v) for k, v in data["q"].items()}
        elif algo == "maskable_dqn":
            from agents.masked_dqn import MaskedDQN
            self.model = MaskedDQN.load(str(path), device="cpu", custom_objects={"buffer_size": 1})
        elif algo == "ppo":
            from stable_baselines3 import PPO
            self.model = PPO.load(str(path), device="cpu")
        else:
            from sb3_contrib import MaskablePPO
            self.model = MaskablePPO.load(str(path), device="cpu")

    def act(self, obs, env) -> int:
        if self.algo == "ppo":
            return int(self.model.predict(obs, deterministic=True)[0])
        mask = np.asarray(env.action_masks(), dtype=bool)
        if self.algo in ("maskable_ppo", "maskable_a2c"):
            return int(self.model.predict(obs, deterministic=True, action_masks=mask)[0])
        if self.algo == "tabular_q":
            row = self.q.get(np.asarray(obs).tobytes())
            if row is None:
                self.unseen += 1
                return int(np.flatnonzero(mask)[0])
            q = row.copy()
        else:
            import torch as th
            with th.no_grad():
                q = self.model.q_net(self.model.policy.obs_to_tensor(obs)[0])[0].cpu().numpy()
        q[~mask] = -np.inf
        return int(np.argmax(q))


def play(env: DCRGymEnv, policy: Policy, shield_off: bool, alpha, eps, max_cost, max_dur) -> dict:
    obs, _ = env.reset()
    labels, blocked, violations, budget_blocks = [], 0, 0, 0
    result, dead_end = {}, False
    for _ in range(MAX_STEPS):
        action = policy.act(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        result = info["engine_result"]
        reason = result.get("interceptedReason")
        violation = reason == "violation" or (shield_off and result.get("actionCompliant") is False)
        violations += violation
        blocked += reason == "dcr_illegal" and not violation
        budget_blocks += reason == "budget_block"
        label = env.label_map.get(info["action_event"], info["action_event"])
        labels.append(label + ("(blocked)" if reason in ("dcr_illegal", "budget_block") and not violation else ""))
        dead_end = dead_end or bool(info.get("dead_end"))
        if terminated or truncated:
            break
    accepted = bool(result.get("accepting")) and float(result.get("pendingAfter") or 0) == 0
    cost, dur = float(result.get("episodeCost") or 0), float(result.get("episodeDuration") or 0)
    trace = labels if len(labels) <= 40 else labels[:20] + [f"... {len(labels) - 30} more ..."] + labels[-10:]
    return {"accepted": accepted, "compliant": violations == 0, "steps": len(labels), "blocked": blocked,
            "violations": violations, "budget_blocks": budget_blocks, "dead_end": dead_end,
            "step_limit": bool(result.get("maxStepReached")), "cost": cost, "duration": dur,
            "objective": alpha * cost / max_cost + eps * dur / max_dur, "unseen_states": policy.unseen,
            "distinct_actions": len(set(labels)), "trace": " > ".join(trace)}


def train_final20(path: Path, shield_off: bool, alpha, eps, max_cost, max_dur) -> dict:
    """Final 20% of training from the train trace CSV (initial-marking episodes only for partway runs)."""
    episodes, viol, total = [], 0, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            reason = r["intercepted_reason"]
            viol += reason == "violation" or (shield_off and not T(r["action_compliant"]))
            if T(r["done"]):
                if r.get("start_type", "initial") in ("initial", ""):
                    episodes.append((int(r["global_timestep"]), T(r["accepting"]) and float(r["pending_after"] or 0) == 0,
                                     viol == 0, int(r["step_in_episode"]), float(r["episode_cost"] or 0),
                                     float(r["episode_duration"] or 0)))
                viol = 0
            total = int(r["global_timestep"])
    window = [e for e in episodes if e[0] > 0.8 * total]
    acc = [e for e in window if e[1]]
    obj = [alpha * c / max_cost + eps * d / max_dur for *_, c, d in acc]
    mean = lambda xs: st.mean(xs) if xs else None
    return {"train_episodes": len(window),
            "train_acc_pct": 100 * len(acc) / len(window) if window else None,
            "train_compliant_acc_pct": 100 * sum(e[2] for e in acc) / len(window) if window else None,
            "train_steps": mean([e[3] for e in acc]), "train_cost": mean([e[4] for e in acc]),
            "train_duration": mean([e[5] for e in acc]), "train_objective": mean(obj)}


def start_adapter(env: dict, port: int, log_path: Path):
    fh = open(log_path, "wb")
    proc = subprocess.Popen(["node", "dist/server.mjs"], cwd=str(run_local.NODE_ADAPTER_DIR), env=env,
                            stdout=fh, stderr=subprocess.STDOUT)
    if not run_local.wait_for_adapter(f"http://localhost:{port}", proc, timeout=30):
        run_local.stop_process(proc)
        fh.close()
        raise RuntimeError(f"adapter did not start; see {log_path}")
    time.sleep(0.3)  # let the start-up lines reach the log
    return proc, fh


def collect(prefixes, match, limit):
    """Saved models in scope, latest timestamp per run id."""
    latest = {}
    for p in sorted(MODELS_DIR.iterdir()):
        m = MODEL_NAME.match(p.name)
        if not m:
            continue
        algo, run_id, ts, _ = m.groups()
        if run_id.split("_", 1)[0] not in prefixes or (match and not any(t in run_id for t in match.split(","))):
            continue
        if run_id not in latest or ts > latest[run_id][2]:
            latest[run_id] = (p, algo, ts)
    items = sorted(latest.items())
    return items[:limit] if limit else items


def fmt(v, d=3):
    return "" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def write_outputs(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    by_prefix = defaultdict(list)
    for r in rows:
        by_prefix[r["experiment"]].append(r)
    fields = ["experiment", "run", "algo", "graph", "variant", "seed", "alpha", "eps", "k", "status", "accepted",
              "compliant", "steps", "blocked", "violations", "budget_blocks", "dead_end", "step_limit", "cost",
              "duration", "objective", "optimum", "gap", "unseen_states", "distinct_actions", "train_episodes",
              "train_acc_pct", "train_compliant_acc_pct", "train_steps", "train_cost", "train_duration",
              "train_objective", "train_gap", "model", "trace"]
    for prefix, rs in sorted(by_prefix.items()):
        with open(out_dir / f"greedy_{prefix}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rs:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
        groups = defaultdict(list)
        for r in rs:
            groups[(r["graph"], r["variant"], r["alpha"], r["eps"])].append(r)
        rng = lambda vals, d=3: "-" if not (v := [x for x in vals if x is not None]) else (
            f"{min(v):.{d}f}" if min(v) == max(v) else f"{min(v):.{d}f} to {max(v):.{d}f}")
        lines = [f"# Greedy evaluation, prefix {prefix}", "",
                 "One deterministic episode from the initial marking per saved model (scripts/eval_greedy.py), "
                 "against the final 20% of training of the same run. Ranges over seeds. Objective = "
                 "alpha x cost / maxCost + eps x duration / maxDuration; gap = objective - exact optimum "
                 "(E1_5_exact; '-' where there is none). Greedy objective and gap over accepted seeds only.", "",
                 "| graph | variant | alpha, eps | n | greedy accepted | greedy compliant acc. | greedy steps | "
                 "greedy objective | greedy gap | train acc. % | train objective | train gap |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in sorted(groups):
            g = groups[key]
            ok = [r for r in g if r["status"] == "ok"]
            acc = [r for r in ok if r["accepted"]]
            lines.append("| " + " | ".join([
                key[0], key[1] or "-", f"{key[2]:g}, {key[3]:g}", str(len(g)) + ("" if len(ok) == len(g) else f" ({len(g) - len(ok)} not played)"),
                f"{len(acc)}/{len(ok)}", f"{sum(r['compliant'] for r in acc)}/{len(ok)}",
                rng([r["steps"] for r in ok], 0), rng([r["objective"] for r in acc]), rng([r["gap"] for r in acc]),
                rng([r.get("train_acc_pct") for r in ok], 1), rng([r.get("train_objective") for r in ok]),
                rng([r.get("train_gap") for r in ok])]) + " |")
        bad = [r for r in rs if r["status"] != "ok"]
        if bad:
            lines += ["", "Not played:", ""] + [f"- {r['run']}: {r['status']}" for r in bad]
        (out_dir / f"greedy_{prefix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {out_dir / f'greedy_{prefix}.csv'} and .md ({len(rs)} models)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefixes", default="SV,AL,AB,PD,PS,PT,PA,DC",
                    help="run-id prefixes to evaluate (comma-separated)")
    ap.add_argument("--match", default=None, help="only run ids containing one of these comma-separated texts")
    ap.add_argument("--limit", type=int, default=None, help="only the first N models (sorted by run id)")
    ap.add_argument("--out-dir", type=Path, default=LOGS_DIR / "eval_greedy")
    ap.add_argument("--port", type=int, default=5041)
    ap.add_argument("--no-train", action="store_true", help="skip the final-20%% training columns")
    ap.add_argument("--check-only", action="store_true",
                    help="only rebuild and check each model's settings from its run id and run log; no adapter")
    a = ap.parse_args()
    if run_local.adapter_answers(f"http://localhost:{a.port}"):
        sys.exit(f"port {a.port} is in use; choose another with --port")
    parser = run_local.build_parser()
    items = collect(set(a.prefixes.split(",")), a.match, a.limit)
    print(f"{len(items)} models", flush=True)

    # Rebuild and check each run's settings, then group the runs that can share an adapter
    groups, rows = defaultdict(list), []
    for run_id, (path, algo, ts) in items:
        row = {"experiment": run_id.split("_", 1)[0], "run": run_id, "algo": algo, "model": path.name, "status": "ok"}
        rows.append(row)
        try:
            base, tag, cli, seed, alpha, eps, k = parse_run(run_id)
            row.update(graph=base.split("_", 1)[1], variant=tag, seed=seed, alpha=alpha, eps=eps,
                       k="unlim" if k is None else k)
            xml, header, th = run_log_info(run_id)
            args = parser.parse_args(["--graph", str(xml), "--base", base, "--port", str(a.port)] + cli)
            run_local.check_args(parser, args)
            if run_local.switch_tag(args) != tag:
                raise ValueError(f"tag rebuilt as '{run_local.switch_tag(args)}', run id has '{tag}'")
            if args.algo != algo:
                raise ValueError(f"model file is {algo}, run id says {args.algo}")
            if problems := check_trainer(args, algo, th):
                raise ValueError("run log trainer lines differ: " + ", ".join(problems))
            env = run_local.adapter_env(args, xml, alpha, eps)
            key = (str(xml), tuple(sorted((n, v) for n, v in env.items() if n not in ("PYTHONUNBUFFERED",))),
                   args.truncation_fix, args.fix_dead_end, args.obs_abstraction, algo in MASKED_ALGOS)
            groups[key].append((row, path, algo, ts, args, xml, header, env))
        except (ValueError, SystemExit) as e:
            row["status"] = f"settings: {e}"
            print(f"[SKIP] {run_id}: {e}", flush=True)

    if a.check_only:
        print(f"settings rebuilt for {sum(r['status'] == 'ok' for r in rows)} of {len(rows)} models, "
              f"{len(groups)} adapter settings groups", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="eval_greedy_"))
    for key, members in groups.items():
        _, _, _, _, args0, xml, _, env = members[0]
        log_path = tmp / f"adapter_{len(list(tmp.iterdir()))}.log"
        try:
            proc, fh = start_adapter(env, a.port, log_path)
        except RuntimeError as e:
            for m in members:
                m[0]["status"] = f"adapter: {e}"
            continue
        try:
            ours = adapter_header(log_path.read_text(encoding="utf-8", errors="replace").splitlines())
            gym = DCRGymEnv(node_url=f"http://localhost:{a.port}", truncation_fix=args0.truncation_fix,
                            dead_end_truncate=key[5], fix_dead_end=args0.fix_dead_end,
                            obs_abstraction=args0.obs_abstraction)
            for row, path, algo, ts, args, _, header, _ in members:
                diff = [f"{n}: run '{header[n]}' vs now '{ours.get(n)}'" for n in header if ours.get(n) != header[n]]
                if diff:
                    row["status"] = "adapter settings differ: " + "; ".join(diff)
                    print(f"[SKIP] {row['run']}: {row['status']}", flush=True)
                    continue
                max_cost, max_dur = ours["maxCost"], ours["maxDuration"]
                try:
                    res = play(gym, Policy(algo, path), args.shield_off, row["alpha"], row["eps"], max_cost, max_dur)
                except Exception as e:  # a model that cannot be loaded or played
                    row["status"] = f"play: {type(e).__name__}: {e}"
                    print(f"[FAIL] {row['run']}: {row['status']}", flush=True)
                    continue
                row.update(res)
                opt = exact_optimum(xml, args, row["alpha"], row["eps"], args.k, max_cost, max_dur)
                row["optimum"] = opt
                row["gap"] = round(res["objective"] - opt, 9) + 0.0 if (opt is not None and res["accepted"]) else None
                trace_csv = LOGS_DIR / f"train_trace_exp_{row['run']}_{ts}.csv"
                if not a.no_train and trace_csv.exists():
                    row.update(train_final20(trace_csv, args.shield_off, row["alpha"], row["eps"], max_cost, max_dur))
                    if opt is not None and row["train_objective"] is not None:
                        row["train_gap"] = round(row["train_objective"] - opt, 9) + 0.0
                elif not a.no_train:
                    print(f"  [warn] no train trace {trace_csv.name}", flush=True)
                print(f"[OK] {row['run']}: accepted={res['accepted']} compliant={res['compliant']} steps={res['steps']} "
                      f"objective={res['objective']:.4f} gap={fmt(row['gap'], 4)} | train acc "
                      f"{fmt(row.get('train_acc_pct'), 1)}% objective {fmt(row.get('train_objective'), 4)}", flush=True)
        finally:
            run_local.stop_process(proc)
            fh.close()
    write_outputs(rows, a.out_dir)
    print(f"played {sum(r['status'] == 'ok' for r in rows)} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
