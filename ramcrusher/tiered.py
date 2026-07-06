"""v3 — RAM Crusher for training: tiered offload with prefetch overlap.

The training memory wall (TRAINING.md) has the same shape as long-context
inference: a working set bigger than RAM, mostly cold at any instant. The fix is
the same — tier cold state to NVMe and OVERLAP the disk I/O with compute so the
cores never stall waiting for the disk (the legitimate role of async/virtual
threads: hide waiting, not create arithmetic).

Pure stdlib (no numpy/torch) so it stays a light core primitive usable for both
training-state offload and (later) KV-page offload.
"""
import os
import queue
import threading

_SENTINEL = object()


class ShardStore:
    """Byte-blob shards on disk (NVMe). The physical tier below RAM."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, key):
        return os.path.join(self.root, f"{key}.shard")

    def put(self, key, data: bytes):
        p = self._path(key)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def get(self, key) -> bytes:
        with open(self._path(key), "rb") as f:
            return f.read()

    def size(self, key):
        return os.path.getsize(self._path(key))


def prefetch_iter(keys, load_fn, max_ahead=2):
    """Yield (key, load_fn(key)) in order, with a background thread loading up to
    `max_ahead` items ahead of the consumer. The consumer's per-item work thus
    overlaps the NEXT item's load -> cores stay busy while NVMe reads proceed.

    Robust to early termination: closing the generator stops the worker without
    deadlocking on a full queue.
    """
    keys = list(keys)
    q = queue.Queue(maxsize=max_ahead)
    stop = threading.Event()
    err = [None]

    def worker():
        try:
            for k in keys:
                if stop.is_set():
                    break
                val = load_fn(k)
                while not stop.is_set():
                    try:
                        q.put((k, val), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:              # producer failure must not deadlock the consumer
            err[0] = e
        finally:
            # ALWAYS signal completion so the consumer's blocking get() can never hang
            while not stop.is_set():
                try:
                    q.put(_SENTINEL, timeout=0.1)
                    break
                except queue.Full:
                    continue

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is _SENTINEL:
                break
            yield item
        if err[0] is not None:                  # surface a load error instead of silently truncating
            raise err[0]
    finally:
        stop.set()
        # drain so a blocked worker can make progress and exit
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
        t.join(timeout=1.0)
