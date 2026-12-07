"""Capacity-backed SH leaves for eager, single-stream dynamic 3DGS training."""

from contextlib import ExitStack
import threading

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from .runtime import resolve_target, ti

_SH = ('f_dc', 'f_rest')
_MOMENTS = ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq')


class _Generation:
    def __init__(self, capacity, coefficients, device, stream):
        self.capacity = capacity
        self.stack = ExitStack()
        self.exports = []
        self.prepared = ()
        self.moments = {}
        self.event = None
        try:
            owners = [self.stack.enter_context(ti.interop.TorchVulkanBuffer(ti.math.vec3, shape, device=device))
                      for shape in ((capacity,), (capacity, coefficients))]
            self.session = self.stack.enter_context(ti.interop.torch_access_session(owners, stream))
            self.base = dict(zip(_SH, self.session.tensors))
        except BaseException:
            self.stack.close()
            raise

    def export(self, name, count, moment=None):
        base = self.base[name]
        if moment is not None:
            key = (name, moment)
            if key not in self.moments:
                self.moments[key] = torch.empty_like(base)
            base = self.moments[key]
        # Independent StorageImpl: owner/session aliases must not keep a lease
        # alive, but detached tensors, saved tensors and DLPack aliases must.
        value = torch.from_dlpack(base[:count])
        self.exports.append(StorageWeakRef(value.untyped_storage()))
        return value.unsqueeze(1) if name == 'f_dc' else value

    def prepare(self, count):
        self.prepared = self.session.prepare(*(t[:count] for t in self.base.values())) if count else ()

    def available(self):
        return all(w.expired() for w in self.exports) and not self.session.has_live_views

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.base.values()) + sum(t.nbytes for t in self.moments.values())

    def close(self):
        self.prepared = ()
        self.stack.close()
        self.base.clear()
        self.moments.clear()


class VulkanSHStorage:
    """Keep changing SH parameters shared with Vulkan without copying each step.

    The optimizer must be Adam/AdamW with named, single-parameter CUDA float32
    groups and SH groups ``f_dc: [N,1,3]`` / ``f_rest: [N,K,3]`` (K > 0).
    All groups share the same leading point count. Enrollment preserves grads;
    append/select create fresh leaves with no grad, matching Graphdeco topology
    updates *before* Adam. Non-SH groups retain ordinary Torch storage.

    Assign the returned parameters to the model after construction and every
    edit. ``replace`` can also return the unchanged SH sibling, whose data,
    moments and grad are preserved while moving to a new generation.

    Create, edit, collect and close on one host thread and one eager CUDA stream.
    Join side-stream users before these boundaries and rendering. Retained
    graphs/aliases/bindings pin old generations. ``idle_bytes`` bounds reusable
    storage, not storage pinned by the caller. Call collect at convenient
    training boundaries; it polls prior GPU work before evicting unused storage.
    Eviction/close still performs native ownership retirement and may wait there.
    Close invalidates native bindings, while
    escaped Torch aliases retain their data. Use this as a context manager.
    """

    def __init__(self, optimizer, *, idle_bytes=1024**3):
        if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            raise TypeError('VulkanSHStorage requires Torch Adam or AdamW')
        if not isinstance(idle_bytes, int) or idle_bytes < 0:
            raise ValueError('idle_bytes must be a nonnegative integer')
        self.optimizer = optimizer
        self._groups = list(optimizer.param_groups)
        self._expected = {}
        for group in self._groups:
            name = group.get('name')
            if not isinstance(name, str) or name in self._expected or len(group['params']) != 1:
                raise ValueError('Expected unique named single-parameter groups')
            self._expected[name] = group['params'][0]
        if not set(_SH) <= self._expected.keys():
            raise ValueError('Missing f_dc/f_rest groups')
        dc, rest = (self._expected[n] for n in _SH)
        self.device = dc.device
        self.count = len(dc)
        if dc.shape != (self.count, 1, 3) or rest.ndim != 3 or rest.shape[0] != self.count or rest.shape[2] != 3 or rest.shape[1] < 1:
            raise ValueError('Expected SH shapes [N,1,3] and [N,K,3], K > 0')
        self._coefficients = rest.shape[1]
        self._validate_parameters()
        target = resolve_target(self.device)
        if target.arch != 'vulkan' or target.device != self.device:
            raise RuntimeError('Torch and Forge Vulkan must use the same GPU')
        self._stream = torch.cuda.current_stream(self.device)
        self._thread = threading.get_ident()
        self._closed = False
        self._current = None
        self._retired = []
        self._idle_bytes = idle_bytes
        self._allocations = self._reuses = 0
        self._check_context()
        self._rebuild('enroll', None, self.count, _SH)

    @property
    def parameters(self):
        return dict(self._expected)

    def _validate_parameters(self):
        for name, p in self._expected.items():
            if (not isinstance(p, torch.nn.Parameter) or p.dtype != torch.float32
                    or not p.is_cuda or p.device != self.device or p.ndim < 1 or len(p) != self.count):
                raise ValueError('Expected CUDA float32 point parameters on one device')
            state = self.optimizer.state.get(p, {})
            if set(state) - {'step', *_MOMENTS}:
                raise ValueError('Unsupported optimizer state')
            if state and not {'step', 'exp_avg', 'exp_avg_sq'} <= state.keys():
                raise ValueError('Incomplete Adam state')
            for key in _MOMENTS:
                if key in state:
                    value = state[key]
                    if value.shape != p.shape or value.dtype != p.dtype or value.device != p.device:
                        raise ValueError('Adam moments must match their parameter')

    def _check_context(self):
        if self._closed:
            raise RuntimeError('SH storage is closed')
        if threading.get_ident() != self._thread or torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError('Use the creating host thread and CUDA stream')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Dynamic SH storage requires eager execution')

    def _check(self):
        self._check_context()
        if (len(self._groups) != len(self.optimizer.param_groups)
                or any(a is not b for a, b in zip(self._groups, self.optimizer.param_groups))
                or any(len(g['params']) != 1 or g['params'][0] is not self._expected.get(g.get('name')) for g in self._groups)):
            raise RuntimeError('Optimizer parameters changed outside VulkanSHStorage')
        self._validate_parameters()

    def _take(self, count):
        candidates = [g for g in self._retired if g.capacity >= count and g.available()]
        if candidates:
            result = min(candidates, key=lambda g: g.capacity)
            self._retired.remove(result)
            result.exports.clear()
            result.event = None
            self._reuses += 1
            return result
        # At most about 6.25% headroom; tiny models keep their exact size.
        quantum = 1 << max(0, count.bit_length() - 5) if count >= 65536 else 1
        capacity = max(1, ((count + quantum - 1) // quantum) * quantum)
        result = _Generation(capacity, self._coefficients, self.device, self._stream)
        if not hasattr(result.session, 'has_live_views'):
            result.close()
            raise RuntimeError('Forge needs shared-session has_live_views for safe storage reuse')
        self._allocations += 1
        return result

    @torch.no_grad()
    def _rebuild(self, operation, argument, count, names):
        shared = bool(set(names) & set(_SH))
        generation = self._take(count) if shared else None
        changes = {}
        try:
            for name in names:
                old = self._expected[name]
                previous = self.optimizer.state.get(old, {})
                state = {k: v for k, v in previous.items() if k not in _MOMENTS}
                changing = operation != 'replace' or name == argument[0]

                def transform(value, moment=None):
                    shape = (count, *value.shape[1:])
                    out = generation.export(name, count, moment) if name in _SH else torch.empty(shape, device=value.device, dtype=value.dtype)
                    if operation == 'append':
                        out[:self.count].copy_(value)
                        if moment is None:
                            out[self.count:].copy_(argument[name])
                        else:
                            out[self.count:].zero_()
                    elif operation == 'select':
                        torch.index_select(value, 0, argument, out=out)
                    elif operation == 'replace' and changing:
                        out.copy_(argument[1]) if moment is None else out.zero_()
                    else:
                        out.copy_(value)
                    return out

                parameter = torch.nn.Parameter(transform(old), requires_grad=old.requires_grad)
                if operation == 'enroll' or (operation == 'replace' and not changing):
                    parameter.grad = old.grad
                for key in _MOMENTS:
                    if key in previous:
                        state[key] = transform(previous[key], key)
                changes[name] = (parameter, state)
            if generation:
                generation.prepare(count)
        except BaseException:
            if generation:
                generation.close()
            raise
        # Publish only after every parameter, moment and native binding exists.
        for group in self._groups:
            name = group['name']
            if name in changes:
                parameter, state = changes[name]
                self.optimizer.state.pop(self._expected[name], None)
                group['params'][0] = self._expected[name] = parameter
                if state:
                    self.optimizer.state[parameter] = state
        if generation:
            if self._current:
                old_generation = self._current
                old_generation.prepared = ()
                old_generation.event = torch.cuda.Event()
                old_generation.event.record(self._stream)
                self._retired.append(old_generation)
            self._current = generation
        self.count = count
        self.collect()
        return {name: pair[0] for name, pair in changes.items()}

    def append(self, tensors):
        """Append matching rows to every group; appended Adam moments are zero."""
        self._check()
        if set(tensors) != set(self._expected):
            raise ValueError('Append requires every parameter group')
        added = None
        for name, value in tensors.items():
            p = self._expected[name]
            if (not isinstance(value, torch.Tensor) or value.ndim != p.ndim or value.shape[1:] != p.shape[1:]
                    or value.dtype != p.dtype or value.device != p.device or (added is not None and len(value) != added)):
                raise ValueError('Append rows must have matching shape, dtype and device')
            added = len(value)
        return self._rebuild('append', tensors, self.count + added, tuple(self._expected))

    def select(self, mask):
        """Keep true rows, in order, applying the same selection to Adam state."""
        self._check()
        if not isinstance(mask, torch.Tensor) or mask.shape != (self.count,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError('Select requires a CUDA bool mask for every point')
        indices = mask.nonzero().flatten()
        return self._rebuild('select', indices, len(indices), tuple(self._expected))

    def replace(self, tensor, name):
        """Replace one group/reset its moments; assign all returned model leaves."""
        self._check()
        if name not in self._expected:
            raise ValueError('Unknown parameter group')
        p = self._expected[name]
        if not isinstance(tensor, torch.Tensor) or tensor.shape != p.shape or tensor.dtype != p.dtype or tensor.device != p.device:
            raise ValueError('Replacement must preserve shape, dtype and device')
        return self._rebuild('replace', (name, tensor), self.count, _SH if name in _SH else (name,))

    def collect(self):
        """Poll completion, then trim eligible generations to the idle budget.

        There is no wait on unfinished work. Native close of an eligible
        allocation still retires its ownership protocol; it is not an async-free
        promise. Retention can temporarily exceed budget until work completes.
        """
        self._check_context()
        idle = [g for g in self._retired if g.available()]
        size = sum(g.nbytes for g in idle)
        for generation in idle:
            if size <= self._idle_bytes:
                break
            if generation.event.query():
                size -= generation.nbytes
                self._retired.remove(generation)
                generation.close()

    def statistics(self):
        self._check_context()
        return dict(points=self.count, capacity=self._current.capacity,
                    allocations=self._allocations, reuses=self._reuses,
                    current_bytes=self._current.nbytes,
                    retired_bytes=sum(g.nbytes for g in self._retired),
                    pinned_bytes=sum(g.nbytes for g in self._retired if not g.available()))

    def close(self):
        if not self._closed:
            self._check_context()
            for generation in [*self._retired, self._current]:
                generation.close()
            self._retired.clear()
            self._current = None
            self._closed = True

    def __enter__(self):
        self._check_context()
        return self

    def __exit__(self, *exc):
        self.close()
