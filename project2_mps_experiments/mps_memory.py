"""Sample live MPS tensor allocations inside the process doing the work."""

import threading
import time

import torch


class MPSMemory:
    interval_seconds = 0.01

    def _sample(self):
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        self.samples += 1

    def _poll(self):
        try:
            while not self.stop.wait(self.interval_seconds):
                self._sample()
        except Exception as error:
            self.error = error

    def __enter__(self):
        self.peak = self.samples = 0
        self.error = None
        self.stop = threading.Event()
        # Finish previously queued GPU work before timing and sampling this workload.
        torch.mps.synchronize()
        self.start = time.monotonic()
        self._sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            torch.mps.synchronize()
        finally:
            self.stop.set()
            self.thread.join()

        if exc_type is None:
            if self.error is not None:
                raise RuntimeError("MPS memory sampling failed") from self.error
            self._sample()
            self.stats = {
                "seconds": time.monotonic() - self.start,
                "peak_allocated_gib": self.peak / 2**30,
                "memory_method": "sampled live MPS tensor allocations",
                "requested_sample_interval_ms": self.interval_seconds * 1000,
                "memory_samples": self.samples,
            }
            print(
                f"Sampled peak MPS tensor memory: {self.stats['peak_allocated_gib']:.3f} GiB"
                f" | elapsed: {self.stats['seconds']:.1f} s",
                flush=True,
            )
