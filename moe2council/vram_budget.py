"""Conservative decimal-GB budgeting and CUDA measurements for isolated benchmarks."""

from dataclasses import asdict, dataclass

import torch


VRAM_LIMIT_BYTES = 5_000_000_000


class VramBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class MemoryPlan:
    resident_weights: int
    expert_slabs: int
    kv_cache: int
    input_buffers: int
    workspace_reserve: int = 512_000_000

    @property
    def total(self):
        return sum(asdict(self).values())

    def validate(self, limit_bytes=VRAM_LIMIT_BYTES, external_bytes=0):
        if (type(limit_bytes) is not int or not 0 < limit_bytes <= VRAM_LIMIT_BYTES
                or type(external_bytes) is not int or external_bytes < 0):
            raise ValueError("Use nonnegative external bytes and a limit no higher than 5 GB")
        if any(type(value) is not int or value < 0 for value in asdict(self).values()):
            raise ValueError("Memory plan entries must be nonnegative integer byte counts")
        if self.total + external_bytes >= limit_bytes:
            raise VramBudgetExceeded(
                f"Planned {self.total:,} + external {external_bytes:,} bytes exceeds "
                f"the strict {limit_bytes:,}-byte VRAM budget"
            )


class CudaBudget:
    """Cap PyTorch's allocator and sample device-wide usage, including other processes.

    Activate before allocating model tensors, in a dedicated benchmark process.
    This cannot cap allocations by CUDA libraries or other processes. The reserve
    covers those costs conservatively; checks fail closed when observed over budget.
    """

    def __init__(self, device="cuda", *, limit_bytes=VRAM_LIMIT_BYTES, reserve_bytes=512_000_000):
        if type(limit_bytes) is not int or not 0 < limit_bytes <= VRAM_LIMIT_BYTES:
            raise ValueError("The budget may not exceed 5,000,000,000 bytes")
        if type(reserve_bytes) is not int or not 0 < reserve_bytes < limit_bytes:
            raise ValueError("Reserve must be positive and smaller than the budget")
        self.device = torch.device(device)
        self.limit_bytes, self.reserve_bytes = limit_bytes, reserve_bytes
        self.active = False
        self.observed_device_peak = 0

    def activate(self):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("A CUDA build and NVIDIA device are required for VRAM enforcement")
        if self.active:
            return self
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        free, total = torch.cuda.mem_get_info(self.device)
        external = max(0, total - free - torch.cuda.memory_reserved(self.device))
        available = self.limit_bytes - external - self.reserve_bytes
        if available <= 0:
            raise VramBudgetExceeded("Insufficient VRAM after device-wide use and workspace reserve")
        fraction = min(1.0, available / total)
        if hasattr(torch.cuda, "get_per_process_memory_fraction"):
            fraction = min(fraction, torch.cuda.get_per_process_memory_fraction(self.device))
        torch.cuda.set_per_process_memory_fraction(fraction, self.device)
        self.active = True
        self.check()
        return self

    def require_device(self, device):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if not self.active or device != self.device:
            raise ValueError("The active budget must target the model's CUDA device")

    def snapshot(self):
        if not self.active:
            raise RuntimeError("Activate the CUDA budget first")
        free, total = torch.cuda.mem_get_info(self.device)
        used = total - free
        self.observed_device_peak = max(self.observed_device_peak, used)
        return {
            "physical_total_bytes": total,
            "device_used_bytes": used,
            "allocated_bytes": torch.cuda.memory_allocated(self.device),
            "reserved_bytes": torch.cuda.memory_reserved(self.device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "observed_device_peak_bytes": self.observed_device_peak,
            "limit_bytes": self.limit_bytes,
        }

    def check(self):
        stats = self.snapshot()
        if max(stats["device_used_bytes"], stats["peak_reserved_bytes"]) >= self.limit_bytes:
            raise VramBudgetExceeded(f"VRAM budget exceeded: {stats}")
        return stats

    def validate_plan(self, plan: MemoryPlan):
        stats = self.check()
        external = max(0, stats["device_used_bytes"] - stats["reserved_bytes"])
        plan.validate(self.limit_bytes, external)
