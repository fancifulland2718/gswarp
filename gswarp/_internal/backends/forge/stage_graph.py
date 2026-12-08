"""Replay a native launch batch on its existing Program queue.

The caller owns storage and access sessions. This cache retains Graph executors,
not Python bindings or views; native command replay retains its own resource
leases. Each mapping runs in the same access scope as the eager submissions.
"""
from collections import OrderedDict
import os
from time import perf_counter

import torch

from .runtime import ti

_cache = None
_metrics = dict(builds=0, runs=0, rebinds=0, unsupported_batches=0, evictions=0,
                build_seconds=0.0, bind_seconds=0.0, enqueue_seconds=0.0)


def statistics():
    return dict(_metrics, cache_entries=0 if _cache is None else len(_cache.entries))


class _GraphCache:
    def __init__(self, program):
        self.program = program
        self.entries = OrderedDict()

    def _invalidate_runtime(self):
        for graph in self.entries.values():
            graph.close()
        self.entries.clear()


def _description(launches):
    """Separate the code/alias signature from live arrays and scalar values."""
    values, specs, calls, aliases = {}, {}, [], {}
    for ci, (kernel, args, native) in enumerate(launches):
        names, templates = [], {}
        for ai, (arg, parameter) in enumerate(zip(args, kernel._primal.arguments, strict=True)):
            annotation = parameter.annotation
            if isinstance(annotation, ti.template):
                templates[parameter.name] = arg
                continue
            if isinstance(annotation, ti.types.ndarray):
                value = native.get(ai, arg)
                if isinstance(value, torch.Tensor) or not hasattr(value, "shape"):
                    return None
                dtype = annotation.dtype
                if dtype is None:
                    dtype = value.dtype
                # Preserve aliases across dependent commands without putting an
                # allocation address or changing logical extent into code identity.
                alias = id(value), str(dtype), annotation.ndim
                name = aliases.get(alias)
                if name is None:
                    name = f"a{len(aliases)}"
                    aliases[alias] = name
                    values[name] = value
                    specs[name] = (ti.graph.ArgKind.NDARRAY, dtype, annotation.ndim)
            else:
                name = f"c{ci}s{ai}"
                values[name] = arg
                specs[name] = (ti.graph.ArgKind.SCALAR, annotation, None)
            names.append(name)
        calls.append((kernel, tuple(names), templates))
    key = tuple((k, names, tuple(templates.items())) for k, names, templates in calls)
    key += (tuple((name, str(dtype), rank) for name, (_, dtype, rank) in specs.items()),)
    return key, values, specs, calls


def submit_group(launches):
    """Return False when this batch cannot use a native same-queue Graph."""
    global _cache
    if len(launches) < 2 or os.getenv("GSWARP_FORGE_STAGE_GRAPH", "0") != "1":
        return False
    description = _description(launches)
    if description is None:
        _metrics["unsupported_batches"] += 1
        return False
    program = ti.lang.impl.get_runtime().prog
    if _cache is None or _cache.program is not program:
        _cache = _GraphCache(program)
        ti.lang.impl.get_runtime().register_runtime_object(_cache)
    key, values, specs, calls = description
    graph = _cache.entries.get(key)
    timed = os.getenv("GSWARP_FORGE_STAGE_GRAPH_DIAGNOSTICS", "0") == "1"
    if graph is None:
        start = perf_counter() if timed else 0.0
        builder = ti.graph.GraphBuilder()
        symbols = {name: ti.graph.Arg(kind, name, dtype, **({} if rank is None else {"ndim": rank}))
                   for name, (kind, dtype, rank) in specs.items()}
        for kernel, names, templates in calls:
            builder.dispatch(kernel, *(symbols[name] for name in names), template_args=templates)
        graph = builder.compile()
        if len(_cache.entries) == 8:
            _cache.entries.popitem(last=False)[1].close()
            _metrics["evictions"] += 1
        _cache.entries[key] = graph
        _metrics["builds"] += 1
        if timed:
            _metrics["build_seconds"] += perf_counter() - start
    else:
        _cache.entries.move_to_end(key)
    start = perf_counter() if timed else 0.0
    # Every invocation borrows fresh gradient views. A versioned binding only
    # amortizes its preparation when reused; retaining it here would pin those
    # views. The public mapping route validates the ephemeral frame directly.
    graph.run(values)
    if timed:
        _metrics["enqueue_seconds"] += perf_counter() - start
    _metrics["runs"] += 1
    return True
