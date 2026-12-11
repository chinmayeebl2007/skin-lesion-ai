import csv
import io
import platform
import subprocess
import sys

import psutil
import torch


def hardware_info():
    try:
        logical = len(psutil.Process().cpu_affinity())
    except (AttributeError, OSError, psutil.Error):
        logical = psutil.cpu_count() or 1
    threads = sorted({logical, *(2 ** i for i in range(logical.bit_length()) if 2 ** i <= logical)})
    memory = psutil.virtual_memory()
    try:
        frequency = psutil.cpu_freq()
    except (OSError, psutil.Error):
        frequency = None
    cuda = torch.cuda.is_available()
    gpu = None
    if cuda:
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "available_memory_bytes": None,
            "driver": None,
            "batch_sizes": [1, 2, 4, 8, 16, 32],
        }
        try:
            pci_bus = getattr(torch.cuda.get_device_properties(0), "pci_bus_id", None)
            arguments = ["nvidia-smi", "--query-gpu=name,driver_version,memory.free", "--format=csv,noheader,nounits"]
            if pci_bus:
                arguments.extend(["-i", str(pci_bus)])
            probe = subprocess.run(arguments, capture_output=True, text=True, timeout=2, check=True)
            matching = [row for row in csv.reader(io.StringIO(probe.stdout), skipinitialspace=True)
                        if len(row) == 3 and row[0] == gpu["name"]]
            if len(matching) == 1:
                _, gpu["driver"], free = matching[0]
                gpu["available_memory_bytes"] = int(free) * 1024 ** 2
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {
        "cpu": {"model": platform.processor() or None, "architecture": platform.machine(),
                "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
                "thread_options": threads, "frequency_mhz": frequency.current if frequency else None},
        "ram": {"total_bytes": memory.total, "available_bytes": memory.available},
        "gpu": gpu, "cuda_available": cuda, "cuda_version": torch.version.cuda,
        "os": platform.platform(), "python": sys.version.split()[0], "torch": str(torch.__version__),
        "cudnn": torch.backends.cudnn.version() if cuda else None,
    }

