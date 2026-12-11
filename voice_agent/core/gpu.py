"""Make a worker thread's current CUDA device the one a model lives on.

ONNX Runtime's CUDA provider records events on the stream of the device it was created
for, but it does not switch the *calling thread's* current device. A fresh worker thread
(``asyncio.to_thread``) starts on device 0, so a session on device 5 fails there with
"invalid resource handle". It only worked by luck when the same thread had just run
CTranslate2, which leaves its device current. Call :func:`ensure_device` before each run.
"""

from __future__ import annotations

import threading

_local = threading.local()


def ensure_device(index: int) -> None:
    """Set this thread's current CUDA device (cheap after the first call per thread)."""
    if getattr(_local, "device", None) == index:
        return
    import torch  # already loaded by the pipeline; shares the CUDA primary context with ORT

    torch.cuda.set_device(index)
    _local.device = index
