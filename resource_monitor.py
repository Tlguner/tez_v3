# resource_monitor.py
# v3: measures the current process AND all of its child processes (joblib/loky workers, multiprocessing).
# The v2 version only looked at os.getpid(), so models that train in worker processes (VotingClassifier with n_jobs)
# showed ~2% CPU and an RSS that ignored the workers.
# v3.1: additionally records PRIVATE memory (Windows: committed private bytes; elsewhere: falls back to RSS).
# RSS on Windows is the working set, which the OS can trim under memory pressure (a sudden ~1 GB drop between
# models was observed in D2/DL). Private bytes are not trimmed, so they are comparable across models.
# avg_ram_mb / max_ram_mb keep their original RSS meaning (used by all ML runs and the ML-vs-DL comparison).
import psutil
import threading
import time
import os


class ResourceMonitor:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.root = psutil.Process(os.getpid())
        self.cpu_usages = []
        self.ram_usages_mb = []
        self.ram_private_usages_mb = []
        self.is_running = False
        self.thread = None
        self._procs = {}

    def _sample(self):
        """Sum CPU percent, RSS and private memory over the root process and every descendant."""
        try:
            alive = [self.root] + self.root.children(recursive=True)
        except Exception:
            alive = [self.root]
        cpu_total, ram_total, priv_total = 0.0, 0, 0
        seen = set()
        for p in alive:
            try:
                pid = p.pid
                seen.add(pid)
                if pid not in self._procs:          # keep the Process object: cpu_percent needs a previous call
                    self._procs[pid] = p
                    p.cpu_percent(interval=None)    # first call only primes the counter
                    cpu = 0.0
                else:
                    cpu = self._procs[pid].cpu_percent(interval=None)
                mi = self._procs[pid].memory_info()
                cpu_total += cpu
                ram_total += mi.rss
                priv_total += getattr(mi, "private", mi.rss)   # Windows: private bytes; else RSS
            except Exception:
                continue
        for pid in list(self._procs):
            if pid not in seen:
                del self._procs[pid]
        mb = 1024 * 1024
        return cpu_total, ram_total / mb, priv_total / mb

    def _monitor(self):
        self._sample()  # prime
        while self.is_running:
            time.sleep(self.interval)
            try:
                cpu, ram, priv = self._sample()
                self.cpu_usages.append(cpu)
                self.ram_usages_mb.append(ram)
                self.ram_private_usages_mb.append(priv)
            except Exception:
                pass

    def start(self):
        self.cpu_usages = []
        self.ram_usages_mb = []
        self.ram_private_usages_mb = []
        self._procs = {}
        self.is_running = True
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if not self.cpu_usages:
            self.cpu_usages = [0.0]
        if not self.ram_usages_mb:
            self.ram_usages_mb = [0.0]
        if not self.ram_private_usages_mb:
            self.ram_private_usages_mb = [0.0]
        return {
            "avg_cpu_percent": round(sum(self.cpu_usages) / len(self.cpu_usages), 2),
            "max_cpu_percent": round(max(self.cpu_usages), 2),
            "avg_ram_mb": round(sum(self.ram_usages_mb) / len(self.ram_usages_mb), 2),
            "max_ram_mb": round(max(self.ram_usages_mb), 2),
            "avg_ram_private_mb": round(sum(self.ram_private_usages_mb) / len(self.ram_private_usages_mb), 2),
            "max_ram_private_mb": round(max(self.ram_private_usages_mb), 2)
        }
