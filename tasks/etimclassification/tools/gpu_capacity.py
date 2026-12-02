"""Wait a bounded time for capacity before loading an ETIM CUDA model."""

from time import monotonic, sleep

import torch


def wait_for_gpu(minimum_mib, seconds):
    deadline = monotonic() + seconds
    needed = minimum_mib * 1024 ** 2
    if torch.cuda.mem_get_info()[0] >= needed:
        return
    print(f"Waiting for {minimum_mib} MiB of shared GPU headroom", flush=True)
    while torch.cuda.mem_get_info()[0] < needed:
        if monotonic() >= deadline:
            raise RuntimeError(f"Shared GPU did not have {minimum_mib} MiB free within {seconds} seconds")
        sleep(4)
