"""Stream-ordered Torch CUDA access to Vulkan scratch shared across a launch batch."""

from collections import Counter, OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
from time import perf_counter
from weakref import WeakKeyDictionary, WeakSet, ref

import torch

from .runtime import _lock, ti


class _SHGradient:
    """Lend a single physical output only while previous Torch storage aliases have retired."""

    def __init__(self, session, index):
        self.session = session
        self.index = index
        self.previous = None

    def checkout(self, shape=None):
        from torch.multiprocessing.reductions import StorageWeakRef

        if self.previous is not None and not self.previous.expired():
            return None
        # Create a distinct StorageImpl for this export. detach(), grad accumulation and
        # views retain it; another DLPack export retains its source tensor as well.
        base = self.session.tensors[self.index]
        if shape is not None:
            if tuple(shape[1:]) != tuple(base.shape[1:]) or not 0 < shape[0] <= len(base):
                return None
            base = base[:shape[0]]
        view = torch.from_dlpack(base)
        self.previous = StorageWeakRef(view.untyped_storage())
        return view


@dataclass(frozen=True)
class _SHParameterBinding:
    session: object
    index: int
    shape: tuple
    generation: int
    gradient: object = None  # Fixed output or dynamic pool; both expose checkout(shape).
    point_domain: object = None


def shared_rest_gradient(rest):
    """Return an eligible output on the enrolled stream, or let Torch allocate one."""
    if _sh_parameters:
        from .runtime import _lock

        with _lock:
            binding = _sh_parameters.get(rest.data_ptr())
            if (binding is not None and binding.gradient is not None
                    and binding.generation == ti.lang.impl.runtime_generation()
                    and binding.session.stream == torch.cuda.current_stream(rest.device)
                    and tuple(rest.shape) == (*binding.shape, 3)):
                return binding.gradient.checkout(rest.shape)
    return None


# Entries exist only while the caller is training with exportable SH parameters.
_sh_parameters = {}
_sh_outputs = {}
_resident = ContextVar("forge_resident_frame", default=None)
_point_bindings = ContextVar("forge_point_bindings", default=None)


class _PointCacheDomain:
    """One parameter manager's point domain, independent of its changing leaves."""

    def __init__(self):
        self.count = None
        self.pools = WeakSet()
        self.retired_bytes = self.retired_owners = 0
        self.retirement_seconds = 0.0
        self.capacities = {}

    def resume(self):
        self.count = None
        self.capacities.clear()

    def capacity(self, pool, stride):
        key = pool.view is not None, stride
        if key not in self.capacities:
            self.capacities[key] = pool.allocation_shape((self.count,), self.count * stride)[0]
        return self.capacities[key]

    def retire(self, count):
        # This is a caller-declared phase boundary, never an inference from age.
        before = self.retired_bytes, self.retired_owners
        start = perf_counter()
        with _lock:
            self.count = count
            self.capacities.clear()
            pools = tuple(self.pools)
            idle_before = sum(pool.bytes for pool in pools)
            for pool in pools:
                pool.retire_points(self)
            idle_after = sum(pool.bytes for pool in pools)
        end = perf_counter()
        elapsed = end - start
        self.retirement_seconds += elapsed
        return dict(bytes=self.retired_bytes - before[0], owners=self.retired_owners - before[1], seconds=elapsed,
                    started_at_s=start, finished_at_s=end, points=count,
                    idle_bytes_before=idle_before, idle_bytes_after=idle_after)


class _PointBindings:
    """Explicit point declarations; storage leases recognize views without pinning tensors."""

    def __init__(self, domain, count):
        self.domain, self.count = domain, count
        self.values = {}

    def declare(self, values):
        from torch.multiprocessing.reductions import StorageWeakRef

        for value in values:
            if isinstance(value, (tuple, list)):
                self.declare(value)
            elif isinstance(value, torch.Tensor) and value.numel():
                if not value.ndim or len(value) != self.count:
                    raise ValueError("A declared point array must have the current point extent")
                storage = value.untyped_storage()
                if storage._cdata not in self.values:
                    self.values[storage._cdata] = StorageWeakRef(storage)

    def domain_for(self, tensor):
        if tensor.ndim and len(tensor) == self.count:
            storage = self.values.get(tensor.untyped_storage()._cdata)
            if storage is not None and not storage.expired():
                return self.domain
        return None


def declare_points(*values, bindings=None):
    bindings = _point_bindings.get() if bindings is None else bindings
    if bindings is not None:
        bindings.declare(values)


def point_domain_for(sh):
    binding = _sh_parameters.get(sh.data_ptr()) if isinstance(sh, torch.Tensor) and sh.numel() else None
    if (binding is not None and binding.point_domain is not None
            and binding.generation == ti.lang.impl.runtime_generation()
            and binding.session.stream == torch.cuda.current_stream(sh.device)
            and tuple(sh.shape[:2]) == binding.shape):
        return binding.point_domain
    return None


class ResidentFrame:
    """One autograd forward's native values, borrowed by its backward batches.

    Torch destinations remain ordinary tensors. Only observable outputs are
    copied back; saved private tensors are materialized before runtime reset.
    Detached references preserve storage/version counters without retaining a
    returned tensor's grad_fn. Resource leases do not enter kernel identity.
    """
    def __init__(self, device, parent=None, *, point_domain=None, point_count=None):
        self.device = device
        self.parent = parent
        self.point_bindings = (parent.point_bindings if parent is not None else
                               _PointBindings(point_domain, point_count) if point_domain is not None else None)
        self.pool = available_pool(ti.lang.impl.runtime_generation(), device)
        self.rows, self.leases = {}, {}
        self.counts = Counter()
        self.prepared_reads = []
        self.closed = False
        self.pool.frames.add(self)

    def prepare_reads(self, reads):
        """Join known later reads to this frame's next ordinary input upload."""
        if self.closed:
            raise RuntimeError("Cannot prepare reads on a closed resident frame")
        for tensor, dtype, shape in reads:
            if tensor.device != self.device:
                raise ValueError(f"Expected a tensor on {self.device}, received {tensor.device}")
            # Noncompact inputs keep the consumer's existing contiguous staging.
            if tensor.numel() and tensor.is_contiguous():
                self.prepared_reads.append((tensor, dtype, shape))

    @contextmanager
    def activate(self):
        token = _resident.set(None if self.closed else self)
        points = _point_bindings.set(None if self.closed else self.point_bindings)
        try:
            yield self
        finally:
            _point_bindings.reset(points)
            _resident.reset(token)

    def lookup(self, key):
        row = self.rows.get(key)
        if row is None and self.parent is not None and not self.parent.closed:
            row = self.parent.lookup(key)
        return row

    def lease(self, tensor, dtype, shape):
        key = tensor.data_ptr(), (str(dtype), shape)
        row = self.lookup(key)
        if row is None:
            row = self.pool.lease_tensor(tensor.detach(), dtype, shape, self.counts, self.leases)
            self.rows[key] = row
        # Nested producers (projection -> native binning) have independent
        # access sets, while sharing the physical value/version record.
        return replace(row, upload=False, written=False)

    def submitted(self, rows):
        for key, row in rows.items():
            saved = self.lookup(key)
            if row.written or row.upload:
                saved.native_version = row.tensor._version
                saved.torch_current = not row.written

    def materialize(self, tensors):
        wanted = {t.data_ptr() for t in tensors if t is not None and t.numel()}
        rows = dict(self.parent.all_rows() if self.parent is not None else {})
        rows.update(self.rows)
        pending = [r for (ptr, _), r in rows.items()
                   if ptr in wanted and r.native_version == r.tensor._version and not r.torch_current]
        # This publishes an already-computed value, not a user mutation. A
        # separate version counter keeps reset-time publication from invalidating
        # Torch saved tensors; real external mutations still fail the check above.
        _transfer([replace(r, tensor=r.tensor.data) for r in pending],
                  torch.cuda.current_stream(self.device), False)
        for row in pending:
            row.native_version = row.tensor._version
            row.torch_current = True

    def all_rows(self):
        return ({} if self.parent is None else self.parent.all_rows()) | self.rows

    @contextmanager
    def torch_fallback(self):
        """Make private values observable before a capacity-overflow fallback."""
        self.materialize([row.tensor for row in self.all_rows().values()])
        token = _resident.set(None)
        try:
            yield
        finally:
            _resident.reset(token)

    def finish(self, result):
        self.materialize((result.color, result.depth, result.alpha, result.radii,
                          result.proj_2d, result.conic_2d, result.conic_2d_inv, *result.aux))
        state = result.state
        self.raster_args = state.raster_regions, state.point_list, state.last, state.transmittance
        self.projection_args = state.cov, state.depth
        result.state = state._replace(device_checkpoint=self)
        return result

    def _invalidate_runtime(self):
        if not self.closed:
            self.materialize([r.tensor for r in self.all_rows().values()])
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.pool.release(self.leases)
            self.leases.clear()
            self.rows.clear()
            self.prepared_reads.clear()

    def __del__(self):
        self.close()


@contextmanager
def vulkan_sh_parameters(dc, rest, *, share_rest_gradient=False):
    """Create independent CUDA optimizer leaves backed by Vulkan storage.

    Supply the yielded (dc, rest) to GaussianRasterizer and the optimizer.
    The initial copy is performed once. Use one CUDA stream for these
    parameters, or join other streams before rendering or leaving the scope.
    New parameters created by densification use ordinary transport until
    enrolled in a new scope.

    Opt in to share_rest_gradient to allocate an additional FP32 [N, K, 3]
    buffer. Vulkan writes the high-order SH gradient there when all aliases of
    its previous export have retired. Retained gradients and repeated backward
    calls use independent storage. Join other CUDA streams that use the
    gradient before the next render/backward or scope exit.
    """
    from .runtime import _lock, resolve_target

    if (not isinstance(dc, torch.Tensor) or not isinstance(rest, torch.Tensor)
            or dc.ndim != 3 or rest.ndim != 3 or dc.shape != (rest.shape[0], 1, 3)
            or rest.shape[2] != 3 or not rest.numel()
            or dc.dtype != torch.float32 or rest.dtype != torch.float32
            or not dc.is_cuda or dc.device != rest.device):
        raise ValueError("Expected CUDA float32 SH tensors with shapes [N, 1, 3] and [N, K, 3]")
    target = resolve_target(dc.device)
    if target.arch != "vulkan" or target.device != dc.device:
        raise RuntimeError("Vulkan SH parameters require Torch and Vulkan on the same GPU")
    session_scope = getattr(ti.interop, "torch_access_session", None)
    if session_scope is None:
        raise RuntimeError("This Forge runtime lacks torch_access_session")
    with ExitStack() as stack:
        shapes = ((len(dc),), tuple(rest.shape[:2]))
        if share_rest_gradient and rest.requires_grad:
            shapes += (shapes[1],)
        owners = tuple(stack.enter_context(ti.interop.TorchVulkanBuffer(ti.math.vec3, shape, device=dc.device))
                       for shape in shapes)
        session = stack.enter_context(session_scope(owners))
        # Retain preparation for the parameter-storage lifetime, not one launch.
        prepared = session.prepare(*session.tensors) if hasattr(session, "prepare") else ()
        params = []
        for src, view in zip((dc, rest), session.tensors):
            view = view.reshape_as(src)
            with torch.no_grad():
                view.copy_(src)
            params.append(torch.nn.Parameter(view, requires_grad=src.requires_grad))
        generation = ti.lang.impl.runtime_generation()
        gradient = _SHGradient(session, 2) if len(owners) == 3 else None
        keys = tuple(t.data_ptr() for t in params)
        with _lock:
            if gradient is not None:
                _sh_outputs[session.tensors[gradient.index].data_ptr()] = gradient
            for i, (key, shape) in enumerate(zip(keys, shapes)):
                _sh_parameters[key] = _SHParameterBinding(session, i, shape, generation, gradient if i == 1 else None)
        try:
            yield tuple(params)
        finally:
            with _lock:
                if gradient is not None:
                    del _sh_outputs[session.tensors[gradient.index].data_ptr()]
                for key in keys:
                    del _sh_parameters[key]
            del prepared


class SavedRead:
    """Identify a read-only staging copy belonging to one autograd forward."""

    def __init__(self, tensor):
        self.source = ref(tensor)
        self.version = tensor._version

    @classmethod
    def for_tensor(cls, tensor):
        if not tensor.is_contiguous() or tensor.is_inference():
            return None
        hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
        if hooks is None:
            return None
        try:
            if hooks(True) is not None:
                return None
        except TypeError:
            return None
        return cls(tensor)

    def matches(self, tensor):
        return self.source() is tensor and self.version == tensor._version


class _Pool:
    """Only idle buffers are cached. Active work may exceed the retention budget."""

    def __init__(self, device, prefix_view):
        self.device = device
        self.idle = OrderedDict()
        self.free = {}
        self.bytes = 0
        self.views = WeakKeyDictionary()
        self.saved_reads = WeakKeyDictionary()
        self.view = prefix_view
        self.budget = 2 * 1024**3
        self.closed = False
        self.frames = WeakSet()
        self.point_uses = WeakKeyDictionary()
        self.failed_retirements = {}
        ti.lang.impl.get_runtime().register_runtime_object(self)

    def trim(self, limit):
        while self.idle and self.bytes > limit:
            owner = next(iter(self.idle))
            key, size = self.idle.pop(owner)
            self.free[key].pop(owner)
            if not self.free[key]:
                del self.free[key]
            self.bytes -= size
            self._close_owner(owner, size)

    def _claim_points(self, owner, domain, shape, size):
        previous = self.point_uses.get(owner, False)
        if domain is None:
            self.point_uses[owner] = None
        elif previous is False:
            self.point_uses[owner] = (ref(domain), shape[0], size // shape[0])
            domain.pools.add(self)
        elif previous is not None and previous[0]() is not domain:
            self.point_uses[owner] = None

    def _obsolete_point_owner(self, owner, domain=None):
        use = self.point_uses.get(owner)
        if use is None:
            return False
        registered = use[0]()
        if registered is None or registered.count is None or (domain is not None and registered is not domain):
            return False
        current = registered.capacity(self, use[2])
        return use[1] != current

    def _close_owner(self, owner, size, *, point_retirement=False):
        use = self.point_uses.get(owner)
        self.views.pop(owner, None)
        self.saved_reads.pop(owner, None)
        # A failed native close must not leave a reusable or unowned allocation.
        self.failed_retirements[owner] = size
        owner.close()
        self.failed_retirements.pop(owner)
        self.point_uses.pop(owner, None)
        domain = use[0]() if use is not None else None
        if point_retirement and domain is not None:
            domain.retired_bytes += size
            domain.retired_owners += 1

    def retire_points(self, domain):
        if self.closed:
            return
        for owner, (key, size) in tuple(self.idle.items()):
            if not self._obsolete_point_owner(owner, domain):
                continue
            self.idle.pop(owner)
            self.free[key].pop(owner)
            if not self.free[key]:
                del self.free[key]
            self.bytes -= size
            self._close_owner(owner, size, point_retirement=True)

    def take(self, key, dtype, shape, size):
        if key in self.free:
            owner, _ = self.free[key].popitem()
            if not self.free[key]:
                del self.free[key]
            _, size = self.idle.pop(owner)
            self.bytes -= size
            return owner
        self.trim(self.budget - size)
        return ti.interop.TorchVulkanBuffer(dtype, shape, device=self.device)

    def allocation_shape(self, shape, size):
        # Only round the leading (point / pair) extent. A compact prefix then
        # preserves every stride and the kernel still sees the exact dimensions.
        if self.view is None or not shape or shape[0] < 65536:
            return shape
        n = shape[0]
        quantum = 1 << (n.bit_length() - 5)
        capacity = (n + quantum - 1) // quantum * quantum
        if capacity * (size // n) > 0x7fffffff:
            return shape
        return (capacity, *shape[1:])

    def binding(self, owner, shape):
        if owner.ndarray.shape == shape:
            return owner.ndarray
        cached = self.views.get(owner)
        if cached is None or cached.shape != shape:
            slices = (slice(shape[0]),) + (slice(None),) * (len(shape) - 1)
            cached = self.view(owner.ndarray, slices=slices)
            self.views[owner] = cached
        return cached

    def lease_tensor(self, tensor, dtype, shape, counts, leases):
        size = tensor.nbytes
        physical = self.allocation_shape(shape, size)
        bucket = (str(dtype), physical)
        slot = bucket, counts[bucket]
        counts[bucket] += 1
        if physical != shape:
            size = size // shape[0] * physical[0]
        owner = self.take(slot, dtype, physical, size)
        points = _point_bindings.get()
        self._claim_points(owner, points.domain_for(tensor) if points is not None else None, physical, size)
        leases[slot] = owner, size
        # Every checkout invalidates the previous identity, including read_inputs
        # which overwrites the shared allocation before handing it to Vulkan.
        previous = self.saved_reads.pop(owner, None) if self.saved_reads else None
        return _Binding(tensor, owner, self.binding(owner, shape), previous)

    @contextmanager
    def read_inputs(self, inputs):
        leases, counts = {}, Counter()
        try:
            rows = [self.lease_tensor(t.contiguous(), dtype, (len(t),), counts, leases)
                    for t, dtype in inputs]
            _transfer(rows, torch.cuda.current_stream(self.device), True)
            yield [row.native for row in rows]
        finally:
            self.release(leases)

    def release(self, leases):
        for key, (owner, size) in leases.items():
            if self.closed:
                self._close_owner(owner, size)
                continue
            if self._obsolete_point_owner(owner):
                self._close_owner(owner, size, point_retirement=True)
                continue
            # Independent operations can return the same logical slot while
            # another autograd frame is alive. Cache all distinct allocations
            # within the byte budget instead of closing the duplicate slot.
            self.idle[owner] = key, size
            self.free.setdefault(key, OrderedDict())[owner] = None
            self.bytes += size
        self.trim(self.budget)

    @contextmanager
    def temporary_f32(self, shape):
        size = prod(shape) * 4
        key = ("temporary_f32", shape)
        owner = self.take(key, ti.f32, shape, size)
        self._claim_points(owner, None, shape, size)
        try:
            yield owner
        finally:
            self.release({key: (owner, size)})

    @contextmanager
    def temporary(self, dtype, shape, element_bytes, *, zero=False, slot=None, point_bindings=None):
        """Borrow a typed capacity for kernels bounded by their input extents.

        These arrays are private to a submission chain, with no Torch destination
        or saved-tensor identity. Their physical leading extent may exceed shape.
        Queue ordering permits reuse before the device completes the batch.
        A caller may select an ordinary slot when its live ranges permit reuse.
        """
        physical = self.allocation_shape(shape, prod(shape) * element_bytes)
        size = prod(physical) * element_bytes
        key = ("temporary", str(dtype), physical) if slot is None else ((str(dtype), physical), slot)
        with _lock:
            owner = self.take(key, dtype, physical, size)
            self._claim_points(owner, point_bindings.domain if point_bindings is not None else None, physical, size)
            self.saved_reads.pop(owner, None)
        try:
            if zero:
                with _lock:
                    ti.lang.impl.get_runtime().prog.fill_int(owner.ndarray.arr, 0)
            yield owner.ndarray
        finally:
            with _lock:
                self.release({key: (owner, size)})

    def _invalidate_runtime(self):
        # The pool precedes every owner it allocates in the runtime registry.
        # Materialize active frames before any reused owner is invalidated.
        for frame in list(self.frames):
            frame._invalidate_runtime()
        self.closed = True
        self.saved_reads.clear()
        self.views.clear()
        self.trim(0)
        for owner, size in tuple(self.failed_retirements.items()):
            self._close_owner(owner, size)
        self.point_uses.clear()


@lru_cache(maxsize=1)
def available_pool(generation, device):
    interop = getattr(ti, "interop", None)
    if interop is None or not hasattr(interop, "TorchVulkanBuffer"):
        return None
    provider = interop.capabilities().get("providers", {}).get("torch_vulkan", {})
    if provider.get("candidate") and provider.get("grouped_access"):
        # Opening checks the physical UUID, CUDA context and exportable handles.
        # Exercise the actual semaphore handoff before selecting this transport.
        prefix_view = getattr(getattr(ti, "experimental", None), "ndarray_view", None)
        try:
            with interop.TorchVulkanBuffer(ti.i32, (2,), device=device) as probe:
                if prefix_view is not None:
                    try:
                        prefix_view(probe.ndarray, slices=slice(1))
                    except (RuntimeError, ValueError):
                        prefix_view = None
                with interop.torch_access((probe,), torch.cuda.current_stream(device)):
                    pass
        except (RuntimeError, ValueError):
            return None
        return _Pool(device, prefix_view)
    return None


@dataclass
class _Binding:
    tensor: torch.Tensor
    owner: object
    native: object
    previous: SavedRead | None = None
    upload: bool = False
    written: bool = False
    native_version: int | None = None
    torch_current: bool = True


def _transfer(rows, stream, upload):
    if rows:
        with torch.no_grad(), ti.interop.torch_access([row.owner for row in rows], stream) as views:
            for row, view in zip(rows, views):
                if view.shape != row.tensor.shape:
                    view = view[:row.tensor.shape[0]]
                dst, src = (view, row.tensor) if upload else (row.tensor, view)
                dst.copy_(src, non_blocking=True)


def submit_batch(commands, device, submit, results, zeroed, saved_read=None, *, consume=None):
    """Keep intermediate writes in Vulkan until the last command has consumed them."""
    generation = ti.lang.impl.runtime_generation()
    pool = available_pool(generation, device)
    if pool is None:
        raise RuntimeError("Torch CUDA and the active Vulkan device cannot share storage")
    rows, leases, launches = {}, {}, []
    capture_names, after_launch = consume or ((), None)
    captured = {}
    if after_launch is not None and len(commands) != 1:
        raise ValueError("Named native captures require a single producer kernel")
    counts = Counter()
    saved_tensor, token = saved_read or (None, None)
    retained = None
    stream = torch.cuda.current_stream(device)
    resident = _resident.get()
    try:
        loans = {}
        direct = []
        shared_view = getattr(ti.interop, "torch_vulkan_view", None)
        zeros = {t.data_ptr() for t in zeroed}
        for kernel, args, outputs, preserve in commands:
            if outputs is None:
                raise ValueError(f"Declare the Torch outputs of {kernel.__name__} for Vulkan sharing")
            native, writes = {}, []
            managed = _sh_parameters and getattr(kernel, "_split_sh_inputs", False)
            for i, (arg, param) in enumerate(zip(args, kernel._primal.arguments)):
                if not isinstance(arg, torch.Tensor) or not arg.numel():
                    continue
                if arg.device != device:
                    raise ValueError(f"Expected a tensor on {device}, received {arg.device}")
                annotation = param.annotation
                dtype = annotation.dtype
                if dtype is None:
                    dtype = {torch.int32: ti.i32, torch.uint32: ti.u32, torch.int64: ti.i64}[arg.dtype]
                shape = tuple(arg.shape[:annotation.ndim])
                layout = (str(dtype), shape)
                ptr = arg.data_ptr()
                if shared_view is not None:
                    view = shared_view(arg, element_shape=tuple(arg.shape[annotation.ndim:]))
                    if view is not None:
                        native[i] = view
                        direct.append(view)
                        if capture_names and param.name in capture_names:
                            captured[param.name] = view
                        if ptr in zeros:
                            # A shared output already belongs to the caller's CUDA
                            # stream. Initialize there before the group is borrowed.
                            with torch.no_grad():
                                arg.zero_()
                            zeros.remove(ptr)
                        continue
                if managed and param.name == "g_sh" and param.name in outputs:
                    # The output can be shared even when position gradients are disabled
                    # and the kernel reads a dummy SH input instead of the enrolled leaf.
                    gradient = _sh_outputs.get(ptr)
                    if gradient is not None and gradient.session.stream == stream:
                        loans.setdefault(gradient.session, []).append((native, i, gradient.index, ptr in zeros))
                        continue
                if managed and param.name in ("dc", "sh"):
                    binding = _sh_parameters.get(ptr)
                    if (binding is not None and binding.shape == shape and binding.generation == generation
                            and binding.session.stream == stream):
                        loans.setdefault(binding.session, []).append((native, i, binding.index, False))
                        continue
                alias = (ptr, layout)
                if alias not in rows:
                    rows[alias] = (resident.lease(arg, dtype, shape) if resident is not None else
                                   pool.lease_tensor(arg, dtype, shape, counts, leases))
                row = rows[alias]
                if capture_names and param.name in capture_names:
                    captured[param.name] = row.native
                if arg is saved_tensor:
                    retained = row
                writing = param.name in outputs
                if not row.written and (not writing or param.name in preserve):
                    row.upload = resident is None or row.native_version != row.tensor._version
                if writing:
                    writes.append(row)
                native[i] = row.native
            for row in writes:
                row.written = True
            launches.append((kernel, args, native))
        if resident is not None:
            for tensor, dtype, shape in resident.prepared_reads:
                alias = tensor.data_ptr(), (str(dtype), shape)
                if alias in rows:
                    continue  # The actual kernel already declares its read/write policy.
                if shared_view is not None and shared_view(
                        tensor, element_shape=tuple(tensor.shape[len(shape):])) is not None:
                    continue  # A later zero-copy consumer owns its session borrow.
                row = resident.lease(tensor, dtype, shape)
                row.upload = row.native_version != row.tensor._version
                rows[alias] = row
        # A fresh zero accumulator can be initialized on the Vulkan queue.
        # Keep ordinary read/modify/write arguments on the upload path.
        inputs = []
        for (ptr, _), row in rows.items():
            if row.upload:
                if row is retained and not row.written and row.previous is token:
                    continue
                if ptr in zeros:
                    ti.lang.impl.get_runtime().prog.fill_int(row.owner.ndarray.arr, 0)
                else:
                    inputs.append(row)
        _transfer(inputs, stream, True)
        for row in inputs:
            row.native_version = row.tensor._version
            row.torch_current = True
        if resident is not None:
            resident.prepared_reads.clear()
        def perform():
            from .stage_graph import submit_group

            if not submit_group(launches):
                for kernel, args, native in launches:
                    submit(kernel, args, device, native)

        if loans or direct:
            # Other tensor inputs are already enqueued on the CUDA stream.
            # Restore CUDA ownership before exporting the normal gradient tensors.
            with ExitStack() as borrowed:
                if direct:
                    borrowed.enter_context(ti.interop.vulkan_access(direct))
                for session, slots in loans.items():
                    arrays = borrowed.enter_context(session.vulkan_access())
                    for bindings, slot, index, clear in slots:
                        bindings[slot] = arrays[index]
                        if clear:
                            ti.lang.impl.get_runtime().prog.fill_int(arrays[index].arr, 0)
                perform()
                if resident is not None:
                    resident.submitted(rows)
                if after_launch is not None:
                    # Direct captures must be consumed before their session
                    # returns ownership to the CUDA stream.
                    after_launch(tuple(captured[name] for name in capture_names))
        else:
            perform()
            if resident is not None:
                resident.submitted(rows)
            if after_launch is not None:
                after_launch(tuple(captured[name] for name in capture_names))
        if resident is not None:
            if results is not None:
                resident.materialize(results)
        else:
            wanted = None if results is None else {t.data_ptr() for t in results}
            _transfer([row for (ptr, _), row in rows.items() if row.written and (wanted is None or ptr in wanted)],
                      stream, False)
        if retained is not None and not retained.written:
            pool.saved_reads[retained.owner] = token
    finally:
        pool.release(leases)
