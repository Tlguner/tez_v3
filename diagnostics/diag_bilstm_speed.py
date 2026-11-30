# diag_bilstm_speed.py
# Standalone diagnostic (NOT part of the thesis pipeline, uses random data).
# Goal: find out why BiLSTM epochs run in two speed modes (~12 s vs ~30 s per epoch).
# It trains a BiLSTM of the same size (vocab 15000, embed 128, hidden 128, seq 400, batch 256)
# on random tokens for several fresh model instances and, after EVERY epoch, records the GPU
# SM clock, power draw, temperature and active clock-throttle reasons from nvidia-smi.
# Usage:  python diag_bilstm_speed.py             (default scheduling, as in the pipeline)
#         python diag_bilstm_speed.py --priority  (HIGH priority + EcoQoS power throttling off, Windows)
#         python diag_bilstm_speed.py --nocopy    (without the deepcopy per epoch)
# Do NOT change power mode / open other programs while it runs.
import argparse, collections, copy, csv, ctypes, os, subprocess, time
import psutil
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ap = argparse.ArgumentParser()
ap.add_argument("--instances", type=int, default=6)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--nocopy", action="store_true")
ap.add_argument("--rows", type=int, default=60000)
ap.add_argument("--priority", action="store_true",
                help="Windows: HIGH priority class + opt out of EcoQoS power throttling")
args = ap.parse_args()


def cur_cpu():
    try:
        return ctypes.windll.kernel32.GetCurrentProcessorNumber()
    except Exception:
        return -1


def set_high_perf():
    try:
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)

        class PTS(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
        st = PTS(1, 1, 0)   # version 1, control EXECUTION_SPEED, state 0 = throttling OFF
        k = ctypes.windll.kernel32
        ok = k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))
        print("[INFO] priority HIGH set; EcoQoS opt-out", "ok" if ok else "FAILED")
    except Exception as e:
        print("[WARN] could not set priority:", e)


if args.priority:
    set_high_perf()
print("[INFO] logical CPUs:", psutil.cpu_count(), "| physical:", psutil.cpu_count(logical=False),
      "| priority:", "HIGH" if args.priority else "default")

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
dev = torch.device("cuda")


class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(15000, 128)
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        o, _ = self.lstm(self.embedding(x))
        return self.sigmoid(self.fc(self.dropout(o[:, -1, :]))).squeeze(-1)


def gpu_state():
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu,pstate",
         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    perf = subprocess.run(["nvidia-smi", "-q", "-d", "PERFORMANCE"], capture_output=True, text=True).stdout
    active = [l.split(":")[0].strip() for l in perf.splitlines() if l.strip().endswith(": Active")]
    return q, ";".join(active) if active else "none"


g = torch.Generator().manual_seed(0)
X = torch.randint(1, 15000, (args.rows, 400), generator=g)
y = (torch.rand(args.rows, generator=g) > 0.5).float()
Xv = torch.randint(1, 15000, (8000, 400), generator=g)
yv = (torch.rand(8000, generator=g) > 0.5).float()
crit = nn.BCELoss()

rows = []
print("time instance epoch time_s | sm_clock,max_clock,power_w,temp_c,pstate | throttle reasons | main-thread logical CPU:samples")
for inst in range(1, args.instances + 1):
    torch.manual_seed(41 + inst)
    model = BiLSTM().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.00878)
    gen = torch.Generator().manual_seed(41 + inst)
    tl = DataLoader(TensorDataset(X, y), batch_size=256, shuffle=True, num_workers=0, generator=gen)
    vl = DataLoader(TensorDataset(Xv, yv), batch_size=512, shuffle=False, num_workers=0)
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        cpus = collections.Counter()
        for i, (bx, by) in enumerate(tl):
            if i % 10 == 0:
                cpus[cur_cpu()] += 1
            bx, by = bx.to(dev), by.to(dev)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss.item()
        model.eval()
        with torch.no_grad():
            for bx, by in vl:
                crit(model(bx.to(dev)), by.to(dev)).item()
        if not args.nocopy:
            _ = copy.deepcopy(model.state_dict())
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        st, why = gpu_state()   # sampled right after the epoch, GPU is still hot
        top = ",".join(f"{c}:{n}" for c, n in cpus.most_common(4))
        print(f"{time.strftime('%H:%M:%S')} {inst:>3} {ep:>3} {dt:6.1f} | {st} | {why} | cpu {top}", flush=True)
        rows.append([inst, ep, round(dt, 2), st, why, top])
    del model, opt
    torch.cuda.empty_cache()

out = "diag_bilstm_speed" + ("_prio" if args.priority else "") + ("_nocopy" if args.nocopy else "") + ".csv"
with open(out, "w", newline="") as f:
    csv.writer(f).writerows([["instance", "epoch", "time_s", "gpu_state", "throttle_reasons", "main_thread_cpus"]] + rows)
print("saved", out)
