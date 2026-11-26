"""Cross-platform (Windows/Linux/macOS) replacement for run_experiments.py.

Runs one adapter + PPO training per (seed, alpha, epsilon) with the thesis
settings, without bash/nvm/lsof. Experiment ids match run_experiments.py so
the analysis scripts parse them:

    <base>_s<seed>_a<alpha>_b<eps>_<kunlim|k<k>>   e.g. ExpenseReport_Diaz_s1_a1p0_b0p0_kunlim

Special-course switches add a tag after <base>, e.g. ExpenseReport_Diaz_fixA2_shapeFix_g1p0_s1_...

Example (from anywhere):
    .venv\\Scripts\\python scripts\\run_local.py \\
        --graph ..\\..\\app\\public\\examples\\diagrams\\Expense_Report_Diaz.xml \\
        --base ExpenseReport_Diaz
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # repo root
NODE_ADAPTER_DIR = ROOT / "node-adapter"
PYTHON_PROJECT_DIR = Path(__file__).resolve().parents[1]
LOGS_DIR = PYTHON_PROJECT_DIR / "scripts" / "logs"
TB_DIR = PYTHON_PROJECT_DIR / "dcr_tensorboard"  # train_agent.py default


def parse_pairs(raw: str) -> list[tuple[float, float]]:
    pairs = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        alpha, eps = chunk.split(",")
        pairs.append((float(alpha), float(eps)))
    return pairs


def parse_seeds(raw: str) -> list[int]:
    return [int(s.strip()) for s in raw.split(",") if s.strip()]


def weights_sweep_pairs() -> list[tuple[float, float]]:
    """--weights-sweep: cost weight w = 0, 0.1, ..., 1 with duration weight 1 - w."""
    return [(round(i / 10, 1), round(1 - i / 10, 1)) for i in range(11)]


def switch_tag(args) -> str:
    """Short tag for the special-course switches, '' when all are off (her baseline).
    e.g. masked_fixA2A3B1 = MaskablePPO + truncation fix + false-accept fix + budget in mask;
    shapeFix (shapeFixNoProg without the progress term); g<gamma> when gamma is not 0.99;
    psRandom / psTrace for partway starts (psTraceStep<N> when --partway-step is not 1)."""
    # E1.5 algorithms: maskedA2C, maskedDQN, tabQ (all masked); maskable_ppo keeps its "masked" tag
    parts = {"maskable_ppo": ["masked"], "maskable_a2c": ["maskedA2C"], "maskable_dqn": ["maskedDQN"],
             "tabular_q": ["tabQ"]}.get(args.algo, [])
    fixes = "".join(code for code, on in (("A1", args.fix_final_step), ("A2", args.truncation_fix),
                                          ("A3", args.fix_false_accept), ("B1", args.budget_in_mask),
                                          ("D1", args.fix_dead_end)) if on)
    if fixes:
        parts.append(f"fix{fixes}")
    if args.shaping_fix:
        parts.append("shapeFixNoProg" if args.no_progress else "shapeFix")
    if args.gamma != 0.99:
        parts.append(f"g{float(args.gamma)}".replace(".", "p"))
    if args.default_duration is not None:
        parts.append(f"defDur{args.default_duration:g}".replace(".", "p"))
    if args.partway_starts != "none":
        parts.append("ps" + args.partway_starts.capitalize() + (f"Step{args.partway_step}" if args.partway_step != 1 else "")
                     + (f"TL{args.partway_timelimit_factor:g}".replace(".", "p")
                        if args.partway_timelimit_factor is not None else ""))
    if args.obs_abstraction != "none":
        parts.append("absEP")
    # E1.5 DQN check: final exploration epsilon other than the DQN_SETTINGS value (0.05)
    if args.dqn_final_eps is not None:
        parts.append(f"eps{args.dqn_final_eps:g}".replace(".", "p"))
    # E1.8: shieldOff = her RL-only mode; violFix = violations priced as legal steps; then the price:
    # vp<X> for a fixed price other than 10, lagI<init>L<lr> for the Lagrangian multiplier
    if args.shield_off:
        parts.append("shieldOff")
    if args.violation_fix:
        parts.append("violFix")
        if args.lagrange:
            parts.append(f"lagI{args.lagrange_init:g}L{args.lagrange_lr:g}".replace(".", "p"))
        elif args.violation_price != 10:
            parts.append(f"vp{args.violation_price:g}".replace(".", "p"))
    return "_".join(parts)


def make_exp_id(base: str, seed: int, alpha: float, eps: float, k, tag: str = "") -> str:
    # Same format as run_experiments.py; the switch tag goes into the base name
    weight_tag = f"a{float(alpha)}_b{float(eps)}".replace(".", "p")
    k_tag = "kunlim" if k is None else f"k{k}"
    base = f"{base}_{tag}" if tag else base
    return f"{base}_s{seed}_{weight_tag}_{k_tag}"


def adapter_answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/state", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def wait_for_adapter(url: str, proc: subprocess.Popen, timeout: float = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False  # adapter exited early
        if adapter_answers(url):
            return True
        time.sleep(0.5)
    return False


def stop_process(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def adapter_env(args, xml: Path, alpha: float, eps: float) -> dict:
    """Environment for the adapter and trainer of one run (also used by eval_greedy.py)."""
    env = os.environ.copy()
    env["DCR_XML"] = str(xml)
    env["PORT"] = str(args.port)
    env["MAX_EPISODE_STEPS"] = str(args.max_steps)
    env["STEP_PENALTY"] = str(args.step_penalty)
    env["COST_WEIGHT"] = str(alpha)
    env["DURATION_WEIGHT"] = str(eps)
    env.pop("EXPERT_BUDGET_K", None)
    if args.k is not None:
        env["EXPERT_BUDGET_K"] = str(args.k)
    # Special-course adapter switches: set only when on, so off = her environment exactly
    for name, on in (("FIX_FALSE_ACCEPT", args.fix_false_accept), ("BUDGET_IN_MASK", args.budget_in_mask),
                     ("FIX_FINAL_STEP", args.fix_final_step), ("SHAPING_FIX", args.shaping_fix),
                     ("SHAPING_NO_PROGRESS", args.no_progress)):
        env.pop(name, None)
        if on:
            env[name] = "1"
    env["SHAPING_GAMMA"] = str(args.gamma)  # read by the adapter only with SHAPING_FIX
    env.pop("DEFAULT_DURATION", None)
    if args.default_duration is not None:
        env["DEFAULT_DURATION"] = str(args.default_duration)
    for name in ("SHIELD_DISABLED", "VIOLATION_FIX", "VIOLATION_PRICE"):
        env.pop(name, None)
    if args.shield_off:
        env["SHIELD_DISABLED"] = "1"
    if args.violation_fix:
        env["VIOLATION_FIX"] = "1"
        env["VIOLATION_PRICE"] = str(args.lagrange_init if args.lagrange else args.violation_price)
    # Unbuffered UTF-8 output so the log is live and Windows code pages cannot crash prints
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_one(args, xml: Path, seed: int, alpha: float, eps: float) -> bool:
    exp_id = make_exp_id(args.base, seed, alpha, eps, args.k, switch_tag(args))
    node_url = f"http://localhost:{args.port}"
    # With --fast-io the chatty run log and TensorBoard files are written on a fast local
    # disk and copied into the repo afterwards (WSL: many small writes to /mnt/c are ~10x slower)
    work_dir = args.fast_io if args.fast_io else LOGS_DIR
    run_log = work_dir / f"run_{exp_id}.log"
    tb_dir = args.fast_io / "dcr_tensorboard" if args.fast_io else None

    start = datetime.now()
    print(f"[RUN] {exp_id} | start {start:%Y-%m-%d %H:%M:%S} | alpha={alpha} eps={eps} "
          f"seed={seed} steps={args.steps}", flush=True)

    if adapter_answers(node_url):
        print(f"[ERROR] Port {args.port} is already in use by another adapter; skipping {exp_id}",
              flush=True)
        return False

    env = adapter_env(args, xml, alpha, eps)

    ok = False
    run_log.write_bytes(b"")
    with open(run_log, "ab") as lf:
        lf.write(f"=== {exp_id} started {start.isoformat()} ===\n".encode())
        lf.flush()
        proc = subprocess.Popen(
            ["node", "dist/server.mjs"],
            cwd=str(NODE_ADAPTER_DIR),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        try:
            if not wait_for_adapter(node_url, proc, timeout=30):
                print(f"[ERROR] Node adapter did not answer on {node_url}/state within 30 s. "
                      f"See {run_log}", flush=True)
            else:
                train_cmd = [
                    sys.executable,
                    "src/agents/train_agent.py",
                    "--exp-id", exp_id,
                    "--steps", str(args.steps),
                    "--ent-coef", str(args.ent_coef),
                    "--seed", str(seed),
                    "--node-url", node_url,
                ]
                if args.fast_io:
                    train_cmd += ["--tb-log-dir", str(tb_dir)]
                if args.algo != "ppo":
                    train_cmd += ["--algo", args.algo]
                if args.truncation_fix:
                    train_cmd += ["--truncation-fix"]
                if args.gamma != 0.99:
                    train_cmd += ["--gamma", str(args.gamma)]
                if args.fix_dead_end:
                    train_cmd += ["--fix-dead-end"]
                if args.partway_starts != "none":
                    train_cmd += ["--partway-starts", args.partway_starts,
                                  "--partway-initial-share", str(args.partway_initial_share),
                                  "--partway-prob", str(args.partway_prob),
                                  "--partway-max", str(args.partway_max),
                                  "--partway-graph", xml.stem]
                    if args.partway_trace_file:
                        train_cmd += ["--partway-trace-file", str(args.partway_trace_file.expanduser().resolve())]
                    if args.partway_timelimit_factor is not None:
                        train_cmd += ["--partway-timelimit-factor", str(args.partway_timelimit_factor)]
                    if args.partway_step != 1:
                        train_cmd += ["--partway-step", str(args.partway_step)]
                if args.obs_abstraction != "none":
                    train_cmd += ["--obs-abstraction", args.obs_abstraction]
                if args.dqn_final_eps is not None:
                    train_cmd += ["--dqn-final-eps", str(args.dqn_final_eps)]
                if args.violation_fix:
                    train_cmd += ["--violation-fix"]
                if args.lagrange:
                    train_cmd += ["--lagrange", "--lagrange-init", str(args.lagrange_init),
                                  "--lagrange-lr", str(args.lagrange_lr)]
                print("Launching trainer:", " ".join(train_cmd), flush=True)
                ret = subprocess.run(
                    train_cmd,
                    cwd=str(PYTHON_PROJECT_DIR),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
                if ret.returncode != 0:
                    print(f"[ERROR] Trainer failed (code {ret.returncode}). See {run_log}", flush=True)
                else:
                    ok = True
        except Exception as e:
            print(f"[ERROR] {exp_id}: {e}", flush=True)
        finally:
            stop_process(proc)

    if args.fast_io:
        shutil.copy2(run_log, LOGS_DIR / run_log.name)
        for d in tb_dir.glob(f"exp_{exp_id}_*"):
            shutil.copytree(d, TB_DIR / d.name, dirs_exist_ok=True)
        run_log = LOGS_DIR / run_log.name

    end = datetime.now()
    status = "OK" if ok else "FAILED"
    print(f"[{status}] {exp_id} | start {start:%H:%M:%S} | end {end:%H:%M:%S} | "
          f"duration {end - start} | log {run_log}", flush=True)
    return ok


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", type=Path, required=True, help="path to the DCR XML")
    parser.add_argument("--base", required=True, help="experiment id prefix, e.g. ExpenseReport_Diaz")
    parser.add_argument("--pairs", default=None,
                        help='weight pairs "alpha,eps;alpha,eps;..." (default: the 6 thesis pairs '
                             '"0,0;1,0;0,1;0.5,0.5;2,0.5;0.5,2")')
    parser.add_argument("--weights-sweep", action="store_true",
                        help="instead of --pairs: cost weight w = 0, 0.1, ..., 1, duration weight 1 - w")
    parser.add_argument("--seeds", default="1", help='comma-separated seeds, e.g. "1,2,3"')
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--ent-coef", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--step-penalty", type=float, default=-1.5)
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--k", type=int, default=None, help="Expert budget (omit = unlimited)")
    parser.add_argument("--fast-io", type=Path, default=None,
                        help="write run logs and TensorBoard here first, copy into the repo "
                             "after each run (use a Linux path such as ~/dcr_io under WSL)")
    # Special-course switches, all off by default (= Sofía's baseline); see
    # docs/special-course/CODE_ISSUES_AND_CHANGES.md. Any switch on adds a tag to the run id.
    parser.add_argument("--algo", choices=["ppo", "maskable_ppo", "maskable_a2c", "maskable_dqn", "tabular_q"],
                        default="ppo")
    parser.add_argument("--fix-final-step", action="store_true",
                        help="issue A1: adapter FIX_FINAL_STEP=1 (accepting step priced, plus 100)")
    parser.add_argument("--fix-false-accept", action="store_true",
                        help="issue A3: adapter FIX_FALSE_ACCEPT=1")
    parser.add_argument("--truncation-fix", action="store_true",
                        help="issue A2: step limit reported as truncated")
    parser.add_argument("--budget-in-mask", action="store_true",
                        help="issue B1: adapter BUDGET_IN_MASK=1")
    parser.add_argument("--shaping-fix", action="store_true",
                        help="adapter SHAPING_FIX=1: reward follows the objective (cost/duration "
                             "penalties + potential-based progress, +100 on acceptance; covers A1)")
    parser.add_argument("--default-duration", type=float, default=None, metavar="X",
                        help="adapter DEFAULT_DURATION=X: events with no duration get duration X "
                             "(stated durations, including 0, stay; default off)")
    parser.add_argument("--no-progress", action="store_true",
                        help="with --shaping-fix: adapter SHAPING_NO_PROGRESS=1 (no progress term)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="discount factor for the agent and SHAPING_GAMMA (0.99 = her runs)")
    parser.add_argument("--fix-dead-end", action="store_true",
                        help="issue D1: a dead end ends the episode as terminated, not accepting")
    parser.add_argument("--partway-starts", choices=["none", "random", "trace"], default="none",
                        help="E1.4b: replay a prefix through the engine before each episode "
                             "(none = current behaviour); see train_agent.py for the options")
    parser.add_argument("--partway-initial-share", type=float, default=0.2)
    parser.add_argument("--partway-prob", type=float, default=1.0)
    parser.add_argument("--partway-max", type=int, default=20)
    parser.add_argument("--partway-trace-file", type=Path, default=None)
    parser.add_argument("--partway-timelimit-factor", type=float, default=None)
    parser.add_argument("--partway-step", type=int, default=1)
    # E1.8 safe-RL variants (all off by default)
    parser.add_argument("--shield-off", action="store_true",
                        help="adapter SHIELD_DISABLED=1 (her RL-only mode): forbidden events are executed")
    parser.add_argument("--violation-fix", action="store_true",
                        help="adapter VIOLATION_FIX=1: a violation is priced like a legal step plus the "
                             "violation price; needs --shield-off and --shaping-fix")
    parser.add_argument("--violation-price", type=float, default=10.0,
                        help="fixed violation price with --violation-fix (default 10)")
    parser.add_argument("--lagrange", action="store_true",
                        help="with --violation-fix: the price is a Lagrange multiplier updated per rollout")
    parser.add_argument("--lagrange-init", type=float, default=1.0)
    parser.add_argument("--lagrange-lr", type=float, default=3.0)
    parser.add_argument("--obs-abstraction", choices=["none", "enabled_pending"], default="none",
                        help="E1.6: enabled_pending = markings with the same enabled set and the same "
                             "included-pending set share one observation (tag absEP)")
    parser.add_argument("--dqn-final-eps", type=float, default=None,
                        help="E1.5 DQN check: final exploration epsilon of maskable_dqn (default: 0.05 as "
                             "in DQN_SETTINGS; tag eps<X>)")
    parser.add_argument("--print-ids", action="store_true",
                        help="print the run ids these arguments give, one per line, and exit (runs nothing)")
    return parser


def check_args(parser: argparse.ArgumentParser, args) -> None:
    if args.dqn_final_eps is not None and (args.algo != "maskable_dqn" or not 0 <= args.dqn_final_eps <= 1):
        parser.error("--dqn-final-eps needs --algo maskable_dqn and a value in [0, 1]")
    if args.partway_timelimit_factor is not None and args.partway_starts != "trace":
        parser.error("--partway-timelimit-factor only applies with --partway-starts trace")
    if args.shield_off and args.algo != "ppo":
        parser.error("--shield-off has no effect with masking (no forbidden event is ever chosen)")
    if args.violation_fix and not (args.shield_off and args.shaping_fix):
        parser.error("--violation-fix needs --shield-off and --shaping-fix")
    if args.lagrange and not args.violation_fix:
        parser.error("--lagrange needs --violation-fix")
    if not args.violation_price >= 0 or not args.lagrange_init >= 0 or not args.lagrange_lr >= 0:
        parser.error("--violation-price, --lagrange-init and --lagrange-lr must be >= 0")
    if args.no_progress and not args.shaping_fix:
        parser.error("--no-progress only applies with --shaping-fix")
    if args.default_duration is not None and not args.default_duration > 0:
        parser.error("--default-duration must be above 0")
    if args.partway_step != 1 and args.partway_starts != "trace":
        parser.error("--partway-step only applies with --partway-starts trace")
    if args.weights_sweep and args.pairs is not None:
        parser.error("--weights-sweep replaces --pairs; give one of them")


def main():
    parser = build_parser()
    args = parser.parse_args()
    check_args(parser, args)

    if args.fast_io:
        args.fast_io = args.fast_io.expanduser().resolve()
        args.fast_io.mkdir(parents=True, exist_ok=True)
    xml = args.graph.expanduser().resolve()
    if not xml.exists():
        sys.exit(f"XML not found: {xml}")
    pairs = weights_sweep_pairs() if args.weights_sweep else parse_pairs(
        args.pairs or "0,0;1,0;0,1;0.5,0.5;2,0.5;0.5,2")
    seeds = parse_seeds(args.seeds)
    if args.print_ids:
        for seed in seeds:
            for alpha, eps in pairs:
                print(make_exp_id(args.base, seed, alpha, eps, args.k, switch_tag(args)))
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Repository root: {ROOT}")
    print(f"Graph: {xml}")
    print(f"Runs: {len(seeds) * len(pairs)} (seeds {seeds} x pairs {pairs})", flush=True)

    results = []
    sweep_start = datetime.now()
    for seed in seeds:
        for alpha, eps in pairs:
            ok = run_one(args, xml, seed, alpha, eps)
            results.append((make_exp_id(args.base, seed, alpha, eps, args.k, switch_tag(args)), ok))
            time.sleep(2)

    print(f"\n=== Summary ({datetime.now() - sweep_start} total) ===")
    for exp_id, ok in results:
        print(f"{'OK    ' if ok else 'FAILED'} {exp_id}")
    sys.exit(0 if all(ok for _, ok in results) else 1)


if __name__ == "__main__":
    main()
