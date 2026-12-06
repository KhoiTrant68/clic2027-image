"""Phase 2 long run for one config (plans/GC_v3_decoder_long_train_2026-12-01.md section 4). Started by run_p2.sh.

rd (only if the config asks for more than the 200k of the phase-1 base) -> gan (1M) -> rate (100k), resumable.
During gan, last.pt is copied at each milestone (it is written exactly at multiples of train.ckpt_every) and
measured with ../measure.sh (Elo estimate at 3 budgets) while training goes on. Stop rules:
  - gan 200k: mean Elo must beat REF (v1 final) by >= GATE200 (40), else gan is stopped (resumable) and the run
    holds for a person: rerun with P2_IGNORE_200K=1 to go on anyway.
  - gan 500k: if mean Elo gained < PLATEAU (10) since 200k, gan ends there and rate starts from the 500k EMA.
  - after 500k: a warning (no stop) if still more than 150 Elo behind Vcoder 2025.
State lives in p2work/NAME/state.json; everything is recomputed from files on a rerun.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent.parent
NAME, DATA = sys.argv[1], Path(sys.argv[2])
PY = os.environ["PY"]
MEAS_GPU = os.environ.get("MEAS_GPU") or os.environ["CUDA_VISIBLE_DEVICES"]
B = ["0.075", "0.15", "0.3"]
REF = [float(x) for x in os.environ.get("REF_ELO", "1626,1821,2019").split(",")]  # v1 final, lab09 30/11 (alloc fix)
VCODER = [1929, 2127, 2247]
GATE200 = float(os.environ.get("GATE200", 40))
PLATEAU = float(os.environ.get("PLATEAU", 10))
POLL = float(os.environ.get("P2_POLL", 60))
MILESTONES = [int(x) for x in os.environ.get("MILESTONES", "200000,500000").split(",")]
M200, M500 = MILESTONES

src_cfg = json.loads((H / "phase2" / "configs" / f"{NAME}.json").read_text())
cfg = json.loads(json.dumps(src_cfg))
cfg["data"]["train_dirs"] = [str(DATA / "patches512_div2k"), str(DATA / "patches512_clic2020")] + cfg["data"].get(
    "extra_dirs", []
)
cfg["data"]["valid_dir"] = str(DATA / "valid30")
CFG = H / "phase2" / "cfg" / f"{NAME}.json"
CFG.parent.mkdir(parents=True, exist_ok=True)
CFG.write_text(json.dumps(cfg, indent=1))
base = cfg["_p2"]["base"]
steps = {s: cfg["stages"][s]["steps"] for s in ("rd", "gan", "rate")}
if cfg.get("train", {}).get("ckpt_every", 5000) and any(
    m % cfg.get("train", {}).get("ckpt_every", 5000) for m in MILESTONES
):
    sys.exit("milestones must be multiples of train.ckpt_every")

W = H / "p2work" / NAME
MEAS = H / "p2meas" / NAME
LOGS = H / "p2logs"
for d in (W / "snap", MEAS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
STATE = W / "state.json"
state = json.loads(STATE.read_text()) if STATE.exists() else {"snap": {}, "decisions": {}}


def lab(n):
    """200000 -> '200k'; 300 -> '300' (smoke tests use small milestones)."""
    return f"{n // 1000}k" if n % 1000 == 0 else str(n)


def save_state():
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE)


def say(msg):
    print(f"[p2 {NAME}] {msg} {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC", flush=True)


def train_cmd(stage, init=None, nsteps=None):
    c = [PY, "-m", "clic27.gc.train", "--config", str(CFG), "--work", str(W), "--stage", stage]
    if nsteps:
        c += ["--steps", str(nsteps)]
    if init:
        c += ["--init", str(init)]
    return c


def run_train(stage, init=None, nsteps=None):
    """Blocking; returns rc."""
    if (W / stage / "model.pt").exists():
        return 0
    say(f"{stage} start")
    with open(LOGS / f"{NAME}.{stage}.log", "a") as lf:
        rc = subprocess.call(train_cmd(stage, init, nsteps), stdout=lf, stderr=subprocess.STDOUT)
    say(f"{stage} exit rc={rc}")
    return rc


def ckpt_step(p):
    out = subprocess.run(
        [
            PY,
            "-c",
            'import sys,torch; s=torch.load(sys.argv[1],map_location="cpu",weights_only=False);print(s.get("step"))',
            str(p),
        ],
        capture_output=True,
        text=True,
    )
    return int(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip().isdigit() else -1


def log_step(stage):
    lg = W / stage / "log.jsonl"
    if not lg.exists():
        return 0
    lines = lg.read_text().strip().splitlines()
    return json.loads(lines[-1])["step"] if lines else 0


# ---------- measurements (one at a time, background) ----------
meas_proc = {}  # tag -> (Popen, tries)


def measured(tag):
    return "MEASURE_DONE" in ((MEAS / tag / "measure.log").read_text() if (MEAS / tag / "measure.log").exists() else "")


def elo(tag):
    p = MEAS / tag / "elo.json"
    if not measured(tag) or not p.exists():
        return None
    r = json.loads(p.read_text())
    return [r[b]["elo"] for b in B]


def queue_measure(tag, ckpt, q):
    if not measured(tag) and tag not in q:
        q.append((tag, str(ckpt)))


def pump_measures(q):
    """Start the next queued measurement when none runs; reap finished ones (retry twice)."""
    for tag, (p, tries) in list(meas_proc.items()):
        if p.poll() is None:
            return
        del meas_proc[tag]
        if p.returncode == 0:
            shutil.copy(MEAS / f"{tag}.measure.log", MEAS / tag / "measure.log")
            e = elo(tag)
            say(f"measure {tag} done: Elo " + " / ".join(f"{x:.0f}" for x in e) + f" (mean {sum(e) / 3:.0f})")
        else:
            say(f"measure {tag} failed rc={p.returncode} (try {tries}); see p2meas/{NAME}/{tag}.measure.log")
            if tries < 3:
                q.insert(0, (tag, state["meas_ckpt"][tag]))
                state.setdefault("meas_tries", {})[tag] = tries
    while q and not meas_proc:
        tag, ckpt = q.pop(0)
        if measured(tag):
            continue
        state.setdefault("meas_ckpt", {})[tag] = ckpt
        tries = state.setdefault("meas_tries", {}).get(tag, 0) + 1
        state["meas_tries"][tag] = tries
        save_state()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=MEAS_GPU)
        say(f"measure {tag} start (ckpt {Path(ckpt).name}, gpu {MEAS_GPU}, try {tries})")
        lf = open(MEAS / f"{tag}.measure.log", "w")
        meas_proc[tag] = (
            subprocess.Popen(
                [str(H / "measure.sh"), ckpt, str(CFG), str(MEAS / tag)],
                cwd=H,
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            ),
            tries,
        )


def wait_measures(q):
    while q or meas_proc:
        pump_measures(q)
        time.sleep(30)


def mean(e):
    return sum(e) / len(e)


# ---------- rd ----------
q = []
rd_model = H / "work" / base / "rd" / "model.pt"
if steps["rd"] > 200_000:
    if not (W / "rd").exists():
        (W / "rd").mkdir(parents=True)
        shutil.copy(H / "work" / base / "rd" / "last.pt", W / "rd" / "last.pt")  # continue the base from 200k
        say(f"rd continues {base} from 200k to {steps['rd']}")
    if run_train("rd", nsteps=steps["rd"]) != 0:
        sys.exit(f"rd stopped; rerun to resume (log p2logs/{NAME}.rd.log)")
    rd_model = W / "rd" / "model.pt"
    queue_measure(f"rd{lab(steps['rd'])}", W / "rd" / "last.pt", q)
if not rd_model.exists():
    sys.exit(f"{rd_model} missing: phase 1 base {base} not trained")

# ---------- gan with milestones ----------
dec = state["decisions"]
if steps["gan"] == 0:
    dec["gan_end"] = "none"
if "gan_end" not in dec:
    for m in MILESTONES:  # re-queue milestones snapped before a restart
        if str(m) in state["snap"] and m < steps["gan"]:
            queue_measure(f"gan{lab(m)}", state["snap"][str(m)]["path"], q)
    gan = None
    gan_rc = None
    while True:
        if gan is None and gan_rc is None:
            if dec.get("hold_200k") and not os.environ.get("P2_IGNORE_200K"):
                e = elo(f"gan{lab(M200)}")
                sys.exit(
                    f"HOLD: gan {lab(M200)} mean Elo {mean(e):.0f} < v1 final {mean(REF):.0f} + {GATE200:.0f}. "
                    "Find the cause before training on, or rerun with P2_IGNORE_200K=1 to continue."
                )
            init = None if (W / "gan" / "last.pt").exists() or (W / "gan" / "model.pt").exists() else rd_model
            if (W / "gan" / "model.pt").exists():
                gan_rc = 0
            else:
                say("gan start" + (f" from {init}" if init else " (resume)"))
                lf = open(LOGS / f"{NAME}.gan.log", "a")
                gan = subprocess.Popen(train_cmd("gan", init), stdout=lf, stderr=subprocess.STDOUT)
        # milestone snapshots: last.pt is written exactly at multiples of ckpt_every
        s = log_step("gan")
        for m in MILESTONES:
            if m >= steps["gan"] or str(m) in state["snap"] or s < m:
                continue
            last = W / "gan" / "last.pt"
            snap = W / "snap" / f"gan_{lab(m)}.pt"
            tmp = snap.with_suffix(".tmp")
            shutil.copy(last, tmp)
            st = ckpt_step(tmp)
            if st < m:
                tmp.unlink()
                continue  # not saved yet at m: try again next poll
            if st != m:
                say(f"note: milestone {m} snapped at step {st} (last.pt had moved on)")
            tmp.replace(snap)
            state["snap"][str(m)] = dict(path=str(snap), step=st)
            save_state()
            say(f"snapshot gan {m} (step {st})")
            queue_measure(f"gan{lab(m)}", snap, q)
        pump_measures(q)
        # stop rules
        e200, e500 = elo(f"gan{lab(M200)}"), elo(f"gan{lab(M500)}")
        stop = None
        if e200 and "gate200" not in dec:
            ok = mean(e200) >= mean(REF) + GATE200
            dec["gate200"] = dict(mean=mean(e200), ref=mean(REF), need=GATE200, passed=ok)
            save_state()
            say(
                f"gate {lab(M200)}: mean {mean(e200):.0f} vs v1 final {mean(REF):.0f} + {GATE200:.0f}: {'pass' if ok else 'FAIL'}"
            )
            if not ok and not os.environ.get("P2_IGNORE_200K"):
                dec["hold_200k"] = True
                save_state()
                stop = "hold"
        if e200 and e500 and "plateau500" not in dec:
            gain = mean(e500) - mean(e200)
            flat_ = gain < PLATEAU
            dec["plateau500"] = dict(gain=gain, need=PLATEAU, flat=flat_)
            gap = mean(e500) - mean(VCODER)
            if gap < -150:
                dec["warn_vcoder_500k"] = gap
                say(
                    f"WARNING: gan {lab(M500)} still {-gap:.0f} Elo behind Vcoder 2025: rethink the direction (plan section 6)"
                )
            save_state()
            say(
                f"{lab(M500)} vs {lab(M200)}: mean Elo {gain:+.0f} ({'flat: rate starts from the ' + lab(M500) + ' EMA' if flat_ else 'continue to ' + lab(steps['gan'])})"
            )
            if flat_:
                stop = "plateau"
        if stop and gan is not None and gan.poll() is None:
            gan.send_signal(signal.SIGTERM)
            gan.wait()
            gan_rc = gan.returncode
            gan = None
        if gan is not None and gan.poll() is not None:
            gan_rc = gan.returncode
            gan = None
            say(f"gan exit rc={gan_rc}")
        if stop == "hold":
            wait_measures(q)
            sys.exit(f"HOLD at gan {lab(M200)} (gate failed). Rerun with P2_IGNORE_200K=1 to continue anyway.")
        if stop == "plateau":
            dec["gan_end"] = f"snap{lab(M500)}"
            save_state()
            break
        if gan_rc is not None:
            if gan_rc == 0 and (W / "gan" / "model.pt").exists():
                dec["gan_end"] = "model"
                save_state()
                break
            wait_measures(q)
            sys.exit(f"gan stopped rc={gan_rc}; rerun to resume (log p2logs/{NAME}.gan.log)")
        time.sleep(POLL)

# ---------- rate ----------
if dec["gan_end"] == "model":
    queue_measure(f"gan{lab(steps['gan'])}", W / "gan" / "model.pt", q)
    rate_init = None
elif dec["gan_end"] == "none":
    rate_init = rd_model
else:
    rate_init = W / "snap" / f"gan_{lab(M500)}_ema.pt"
    if not rate_init.exists():
        subprocess.check_call(
            [
                PY,
                str(H / "repo/experiments/gc_v2/measure/export_ema.py"),
                "--ckpt",
                state["snap"][str(M500)]["path"],
                "--config",
                str(CFG),
                "--out",
                str(rate_init),
            ]
        )
pump_measures(q)
if not (W / "rate" / "model.pt").exists():
    say("rate start")
    lf = open(LOGS / f"{NAME}.rate.log", "a")
    rate = subprocess.Popen(
        train_cmd("rate", None if (W / "rate" / "last.pt").exists() else rate_init), stdout=lf, stderr=subprocess.STDOUT
    )
    while rate.poll() is None:
        pump_measures(q)
        time.sleep(POLL)
    if rate.returncode != 0:
        wait_measures(q)
        sys.exit(f"rate stopped rc={rate.returncode}; rerun to resume (log p2logs/{NAME}.rate.log)")
    say("rate done")
queue_measure("final", W / "rate" / "last.pt", q)
wait_measures(q)
ok = measured("final")
say("P2_DONE" if ok else "P2_INCOMPLETE: final measurement failed; rerun to retry")
sys.exit(0 if ok else 1)
