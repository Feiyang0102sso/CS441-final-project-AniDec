"""Keep-alive monitor for ICRN: print the server / training status every few minutes.

Run it inside a notebook cell (keepalive.ipynb). While the cell runs, the kernel stays busy,
which JupyterHub usually counts as activity, so the session is less likely to be ended as idle.
It does NOT help when the login expires: then sign in again.
Stop it with the notebook's stop (interrupt) button.
"""
import datetime
import subprocess
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from IPython.display import clear_output

# ================== Constants ==================
PROJECT_DIR = Path.home() / "Ani_detector"
CONSOLE_FILE = PROJECT_DIR / "train_console.out"
# "[s]" keeps pgrep from matching the shell that runs it (its command line holds the pattern)
TRAIN_PROCESS_PATTERN = "'[s]cript/train.py'"
INTERVAL_MINUTES = 10
HISTORY_SIZE = 12  # status reports kept on screen (older ones are dropped)
LOCAL_TIMEZONE = ZoneInfo("America/Chicago")
MAX_LINE_LENGTH = 170


def run(command):
    """Stdout of a shell command, or a short note if it fails."""
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0 and result.stdout.strip() == "":
        return "n/a"
    return result.stdout.strip()


def last_line_containing(lines, words):
    """Last line that contains every word, cut to MAX_LINE_LENGTH."""
    for line in reversed(lines):
        has_all = True
        for word in words:
            if word not in line:
                has_all = False
                break
        if has_all:
            return line.strip()[:MAX_LINE_LENGTH]
    return "(none yet)"


def training_status():
    """Running flag, latest progress line, latest epoch summary, finished flag."""
    if CONSOLE_FILE.exists():
        lines = CONSOLE_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = []
    process_count = run(f"pgrep -f {TRAIN_PROCESS_PATTERN} | wc -l")
    status = {
        "running": process_count not in ["0", "n/a"],
        "progress": last_line_containing(lines, ["Epoch: ["]),
        "epoch_summary": last_line_containing(lines, ["Epoch ", "VAL"]),
        "finished": last_line_containing(lines, ["Logs, metrics and plots in"]) != "(none yet)",
    }
    return status


def machine_status():
    """CPU load, memory and GPU memory (n/a if the MIG slice hides it)."""
    load = run("cut -d' ' -f1-3 /proc/loadavg")
    memory = run("free -g | awk '/Mem:/ {print $3\" / \"$2\" GB used\"}'")
    gpu_memory = run("nvidia-smi --query-compute-apps=used_memory --format=csv,noheader | head -1")
    return {"load": load, "memory": memory, "gpu_memory": gpu_memory}


def format_report():
    """One status block."""
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_local = now_utc.astimezone(LOCAL_TIMEZONE)
    training = training_status()
    machine = machine_status()

    if training["finished"]:
        state = "FINISHED"
    elif training["running"]:
        state = "running"
    else:
        state = "NOT RUNNING (check train_console.out, resume if needed)"

    lines = [
        f"[{now_local:%m-%d %H:%M} Chicago | {now_utc:%H:%M} UTC] training: {state}",
        f"  progress : {training['progress']}",
        f"  epoch    : {training['epoch_summary']}",
        f"  machine  : load {machine['load']} | RAM {machine['memory']} | GPU {machine['gpu_memory']}",
    ]
    return "\n".join(lines)


def main():
    """Print a status block every INTERVAL_MINUTES until interrupted."""
    history = []
    while True:
        history.append(format_report())
        if len(history) > HISTORY_SIZE:
            history.pop(0)
        clear_output(wait=True)
        print(f"Keep-alive monitor: every {INTERVAL_MINUTES} min, latest last. Stop with the stop button.\n")
        print("\n\n".join(history))
        time.sleep(INTERVAL_MINUTES * 60)


main()
