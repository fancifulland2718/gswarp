"""Online selection for Warp's manual CUDA RGB pixel adjoint."""
from functools import lru_cache
from statistics import median

import torch
import warp as wp

from ...._stream import current_execution_context
from ...._tuning import raster_workload_class


# Both shapes have exercised the packed kernel on this hardware and Warp build.
# Admission only permits a trial. The measured winner belongs to this process.
_TRIAL_CLASSES = {(4096, 131072, 256), (4096, 262144, 256)}
_SAMPLE_ORDER = (32, 128, 128, 32) * 4
_trials = {}
_last_by_device = {}


@lru_cache(maxsize=16)
def _has_measured_profile(device):
    props = torch.cuda.get_device_properties(device)
    return (
        wp.__version__ == "1.20.0"
        and props.name == "NVIDIA GeForce RTX 5090"
        and (props.major, props.minor) == (12, 0)
    )


def _compare_samples(times):
    # Pair successive real submissions and alternate the leading candidate.
    ratios = []
    for i in range(0, len(times), 2):
        baseline, packed = times[i:i + 2]
        if _SAMPLE_ORDER[i] == 128:
            baseline, packed = packed, baseline
        if baseline <= 0 or packed <= 0:
            return 32, None, 0
        ratios.append(packed / baseline)
    ratio = median(ratios)
    faster = sum(r < 1 for r in ratios)
    return (128 if ratio < 0.97 and faster >= 6 else 32), ratio, faster


class _Trial:
    def __init__(self):
        self.warmed = 0
        self.events = []
        self.selected = None
        self.ratio = None
        self.faster = 0

    def next_launch(self, stream):
        if self.warmed < 2:
            block = (32, 128)[self.warmed]
            self.warmed += 1
            return block, None, "warmup"
        if len(self.events) == len(_SAMPLE_ORDER):
            # Samples may have been submitted on different caller streams.
            if all(end.query() for _, end in self.events):
                times = [start.elapsed_time(end) for start, end in self.events]
                self.selected, self.ratio, self.faster = _compare_samples(times)
                self.events.clear()
                return self.selected, None, "calibrated"
            return 32, None, "awaiting_events"
        return _SAMPLE_ORDER[len(self.events)], (self, stream), "sampling"

    def launch_sample(self, cmd, stream):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        cmd.launch()
        end.record(stream)
        self.events.append((start, end))


def _trial_launch(device, workload):
    trials = _trials.setdefault(str(device), {})
    trial = trials.get(workload)
    if trial is not None and trial.selected is not None:
        return trial.selected, None, "calibrated"
    context = current_execution_context()
    if context is None:
        return 32, None, "device_default"
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return 32, None, "capture_default"
    if trial is None:
        trial = trials[workload] = _Trial()
    return trial.next_launch(context.torch_stream)


def select_rgb_launch(device, tiles, points, pairs, *, enabled):
    """Called under the Warp submission guard. Only sample the existing launch."""
    workload = raster_workload_class((tiles, points, pairs))
    if not enabled:
        block, ticket, source = 32, None, "disabled"
    elif device.type == "cuda" and workload in _TRIAL_CLASSES and _has_measured_profile(device):
        block, ticket, source = _trial_launch(device, workload)
    else:
        block, ticket, source = 32, None, "device_default"
    _last_by_device[str(device)] = workload, block, source
    return block, ticket


def last_rgb_adjoint(device):
    record = _last_by_device.get(str(device))
    if record is None:
        return None
    workload, block_dim, source = record
    result = dict(workload_class=workload, block_dim=block_dim, source=source)
    if source == "calibrated":
        trial = _trials.get(str(device), {}).get(workload)
        if trial is not None:
            result.update(sample_pairs=len(_SAMPLE_ORDER) // 2, median_packed_over_32=trial.ratio,
                          packed_faster_pairs=trial.faster)
    return result


def rgb_selection_devices():
    return set(_last_by_device)


def clear_rgb_selection(device):
    _last_by_device.pop(str(device), None)
    _trials.pop(str(device), None)
