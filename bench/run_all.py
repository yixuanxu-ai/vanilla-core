"""Run the whole benchmark suite for every framework, interleaved, and summarise it.

    python bench/run_all.py --threads 6 1 --rounds 3 --out bench/out/results

Each round runs vanilla-core, PyTorch, ONNX Runtime and TensorFlow once over all workloads
(rotating which goes first), so slow drift in machine state (turbo, thermals, battery)
hits every framework alike. The reported time per workload is the median over rounds of
each round's median. Raw JSON lines go to <out>.jsonl, the table to <out>.md.
TensorFlow runs with and without oneDNN and keeps the faster result per workload.

Build the Rust runner first: cargo build --release --example bench
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXE = os.path.join(ROOT, "target", "release", "examples", "bench" + (".exe" if os.name == "nt" else ""))
FW_ORDER = ["vanilla", "torch", "ort", "tf", "mps"]
DEFAULT_FWS = ["vanilla", "torch", "ort", "tf"]
FW_NAME = {"vanilla": "vanilla-core", "torch": "pytorch", "ort": "onnxruntime", "tf": "tensorflow", "mps": "pytorch-mps (GPU)"}
GPU = {"pytorch-mps (GPU)"}


def run(fw, threads, args):
    if fw == "tf":
        # TensorFlow's oneDNN path has a pathological batch-1 conv on some builds (TF 2.22 on
        # Windows: ~1.9 s vs ~1.8 ms without it), while helping elsewhere. Give TF its best:
        # run both configurations and keep the faster one per workload.
        best = {}
        for onednn in ("1", "0"):
            for row in run_one(fw, threads, args, {"TF_ENABLE_ONEDNN_OPTS": onednn}):
                row["tf_onednn"] = onednn
                if row["workload"] not in best or row["median_ms"] < best[row["workload"]]["median_ms"]:
                    best[row["workload"]] = row
        return list(best.values())
    return run_one(fw, threads, args, {})


def run_one(fw, threads, args, extra_env):
    if fw == "vanilla":
        cmd = [EXE, "--threads", str(threads), "--min-time", str(args.min_time)]
    else:
        cmd = [args.python, os.path.join(HERE, "run_py.py"), "--fw", fw, "--threads", str(threads), "--min-time", str(args.min_time)]
    if args.filter:
        cmd += ["--filter", args.filter]
    env = dict(os.environ)
    env.update(extra_env)
    if fw == "vanilla":
        env["VANILLA_NUM_THREADS"] = str(threads)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT)
    rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    if p.returncode != 0 and not rows:
        print(f"  {fw} failed:\n{p.stderr[-2000:]}", file=sys.stderr)
    return rows


def cpu_name():
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout
            return out.strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def summarise(rows, path_md, meta):
    by = {}
    versions = {}
    for r in rows:
        by.setdefault((r["threads"], r["workload"]), {}).setdefault(r["framework"], []).append(r["median_ms"])
        if r.get("version"):
            versions[r["framework"]] = r["version"]
    present = {r["framework"] for r in rows}
    fws = [FW_NAME[f] for f in FW_ORDER if FW_NAME[f] in present]
    lines = [f"Machine: {meta['cpu']} ({meta['os']}), {meta['rounds']} interleaved rounds, median of per-round medians (ms, lower is better).", ""]
    if versions:
        lines += ["Versions: " + ", ".join(f"{k} {v}" for k, v in sorted(versions.items())), ""]
    for T in sorted({k[0] for k in by}, reverse=True):
        lines += [f"### {T} thread{'s' if T > 1 else ''}", ""]
        lines += ["| workload | " + " | ".join(fws) + " | speedup vs best other CPU |", "|---|" + "---:|" * (len(fws) + 1)]
        for (t, w), d in by.items():
            if t != T:
                continue
            med = {f: statistics.median(v) for f, v in d.items()}
            others = [v for f, v in med.items() if f != "vanilla-core" and f not in GPU]
            sp = (min(others) / med["vanilla-core"]) if others and "vanilla-core" in med else None
            cells = [f"{med[f]:.3f}" if f in med else "–" for f in fws]
            mark = "" if sp is None else (f"**{sp:.2f}x**" if sp >= 1 else f"{sp:.2f}x")
            lines.append(f"| {w} | " + " | ".join(cells) + f" | {mark} |")
        lines.append("")
    open(path_md, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--min-time", type=float, default=1.0)
    ap.add_argument("--filter", default=None)
    ap.add_argument("--frameworks", nargs="+", default=DEFAULT_FWS, choices=FW_ORDER)
    ap.add_argument("--python", default=sys.executable, help="interpreter with torch/onnxruntime/tensorflow")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "results"))
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {"cpu": cpu_name(), "os": f"{platform.system()} {platform.release()}", "rounds": args.rounds}
    rows = []
    if args.summarise_only:
        rows = [json.loads(l) for l in open(args.out + ".jsonl", encoding="utf-8")]
    else:
        fws = [f for f in FW_ORDER if f in args.frameworks]
        with open(args.out + ".jsonl", "w", encoding="utf-8") as f:
            for T in args.threads:
                for r in range(args.rounds):
                    order = fws[r % len(fws):] + fws[: r % len(fws)]
                    for fw in order:
                        print(f"[threads={T} round={r + 1}/{args.rounds}] {fw}", file=sys.stderr, flush=True)
                        for row in run(fw, T, args):
                            row["round"] = r
                            rows.append(row)
                            f.write(json.dumps(row) + "\n")
                            f.flush()
    summarise(rows, args.out + ".md", meta)


if __name__ == "__main__":
    main()
