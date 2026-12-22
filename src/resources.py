"""Sample process RSS and total device memory during each experiment."""
import threading
import psutil

class MemoryMonitor:
    def __init__(self):
        self.stop = threading.Event(); self.rss = self.gpu = 0
    def sample(self):
        import torch
        process = psutil.Process()
        while not self.stop.is_set():
            self.rss = max(self.rss, process.memory_info().rss)
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                self.gpu = max(self.gpu, total - free)
            self.stop.wait(.2)
    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True); self.thread.start(); return self
    def __exit__(self, *args):
        self.stop.set(); self.thread.join(timeout=2)
