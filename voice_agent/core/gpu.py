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


CU_CTX_SCHED_BLOCKING_SYNC = 0x04


def set_blocking_sync() -> list[int]:
    """Make CUDA waits *sleep* instead of spin (``run.cuda_blocking_sync``).

    By default a thread waiting for the GPU (stream/event synchronize, a device-to-host
    copy) busy-polls a whole CPU core. CTranslate2, ONNX Runtime and torch all use the
    device's *primary* context, so setting its scheduling flag once, before any library
    creates it, changes every wait in this process. Saves CPU (this node caps our whole
    account at 4 cores; spinning models push it into throttling) at the cost of a
    wake-up of tens of microseconds per wait. Returns the flags read back per device.
    """
    import ctypes

    cu = ctypes.CDLL("libcuda.so.1")

    def check(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{what} failed with CUDA driver error {rc}")

    check(cu.cuInit(0), "cuInit")
    count = ctypes.c_int()
    check(cu.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    flags = []
    for i in range(count.value):
        dev = ctypes.c_int()
        check(cu.cuDeviceGet(ctypes.byref(dev), i), "cuDeviceGet")
        check(cu.cuDevicePrimaryCtxSetFlags_v2(dev, CU_CTX_SCHED_BLOCKING_SYNC), "SetFlags")
        f, active = ctypes.c_uint(), ctypes.c_int()
        check(cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(f), ctypes.byref(active)), "GetState")
        flags.append(f.value)
    return flags
