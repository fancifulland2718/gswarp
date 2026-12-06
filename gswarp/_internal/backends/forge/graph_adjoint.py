"""Bind the batched RGB adjoint and its Vulkan buffer clears for Graph replay."""

from inspect import signature
from math import prod

from .runtime import ti


class _AdjointBindings:
    """Use the eager adjoint's existing dispatch order, aliases and scalar types."""

    def __init__(self, builder):
        self.builder = builder
        self.values = {}
        self.arrays = {}
        self.symbols = {}

    def array(self, array):
        ident = id(array)
        if ident not in self.arrays:
            name = f"buffer_{len(self.values)}"
            self.arrays[ident] = name
            self.values[name] = array
            if self.builder is not None:
                dtype = array.dtype
                if array.element_shape:
                    dtype = ti.types.vector(array.element_shape[0], dtype)
                self.symbols[name] = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=len(array.shape))
        return self.arrays[ident]

    def clear(self, *arrays):
        command = ti.graph.VulkanBufferCommand
        names = [self.array(array) for array in arrays]
        if self.builder is not None:
            # All model and intermediate adjoints are compact FP32 arrays.
            fills = [command.fill_u32(name, 4 * prod(a.shape) * prod(a.element_shape), 0)
                     for name, a in zip(names, arrays, strict=True)]
            self.builder.append_native(ti.graph.VulkanBufferCommandRecording((*fills, command.memory_barrier())),
                                       admission="auto")

    def dispatch(self, kernel, *args):
        names = []
        for parameter, value in zip(signature(kernel).parameters.values(), args, strict=True):
            if hasattr(value, "element_shape"):
                name = self.array(value)
            else:
                name = f"{parameter.name}_{len(self.values)}"
                self.values[name] = value
                if self.builder is not None:
                    self.symbols[name] = ti.graph.Arg(ti.graph.ArgKind.SCALAR, name, parameter.annotation)
            names.append(name)
        if self.builder is not None:
            self.builder.dispatch(kernel, *(self.symbols[name] for name in names))


class RGBAdjointGraph:
    def __init__(self):
        self.graphs = {}

    def run(self, batch, gradients):
        kernels = tuple(view.adjoint for view in batch.views)
        # Camera buffers are stable. Intrinsics and the post-growth ID buffers
        # can change independently on any view of a fixed-size batch.
        key = tuple((v.ids, v.settings.tanfovx, v.settings.tanfovy, v.settings.scale_modifier)
                    for v in batch.views)
        entry = self.graphs.get(kernels)
        if entry is None or entry[1] != key:
            builder = ti.graph.GraphBuilder() if entry is None else None
            args = _AdjointBindings(builder)
            batch.dispatch_backward(gradients, True, args.dispatch, args.clear)
            graph = entry[0] if entry is not None else builder.compile()
            try:
                binding = graph.bind(args.values)
            except BaseException:
                if entry is None:
                    graph.close()
                raise
            if entry is None and len(self.graphs) == 2:
                # Bound retention when views independently change raster kernels.
                self.graphs.pop(next(iter(self.graphs)))[0].close()
            entry = self.graphs[kernels] = graph, key, binding
        entry[0].run(entry[2])

    def close(self):
        for graph, _, _ in self.graphs.values():
            graph.close()
        self.graphs.clear()
