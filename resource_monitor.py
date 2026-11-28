# resource_monitor.py
# v3: measures the current process AND all of its child processes (joblib/loky workers, multiprocessing).
# The v2 version only looked at os.getpid(), so models that train in worker processes (VotingClassifier with n_jobs)
# showed ~2% CPU and an RSS that ignored the workers.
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
        self.is_running = False
        self.thread = None
        self._procs = {}

    def _sample(self):
        """Sum CPU percent and RSS over the root process and every descendant."""
        try:
            alive = [self.root] + self.root.children(recursive=True)
        except Exception:
            alive = [self.root]
        cpu_total, ram_total = 0.0, 0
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
                cpu_total += cpu
                ram_total += self._procs[pid].memory_info().rss
            except Exception:
                continue
        for pid in list(self._procs):
            if pid not in seen:
                del self._procs[pid]
        return cpu_total, ram_total / (1024 * 1024)

    def _monitor(self):
        self._sample()  # prime
        while self.is_running:
            time.sleep(self.interval)
            try:
                cpu, ram = self._sample()
                self.cpu_usages.append(cpu)
                self.ram_usages_mb.append(ram)
            except Exception:
                pass

    def start(self):
        self.cpu_usages = []
        self.ram_usages_mb = []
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
        return {
            "avg_cpu_percent": round(sum(self.cpu_usages) / len(self.cpu_usages), 2),
            "max_cpu_percent": round(max(self.cpu_usages), 2),
            "avg_ram_mb": round(sum(self.ram_usages_mb) / len(self.ram_usages_mb), 2),
            "max_ram_mb": round(max(self.ram_usages_mb), 2)
        }
