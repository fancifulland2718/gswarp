"""Bind the single-view RGB adjoint and its Vulkan buffer clears for Graph replay."""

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
        self.bindings = {}

    def run(self, batch, gradients):
        view = batch.views[0]
        kernel = view.adjoint
        camera = view.settings
        # All other inputs have the lifetime of this fixed-size batch.
        key = (view.ids, camera.tanfovx, camera.tanfovy, camera.scale_modifier)
        entry = self.bindings.get(kernel)
        if entry is None or entry[0] != key:
            graph = self.graphs.get(kernel)
            builder = ti.graph.GraphBuilder() if graph is None else None
            args = _AdjointBindings(builder)
            batch.dispatch_backward(gradients, True, args.dispatch, args.clear)
            if builder is not None:
                graph = builder.compile()
                self.graphs[kernel] = graph
            entry = self.bindings[kernel] = (key, graph.bind(args.values))
        self.graphs[kernel].run(entry[1])

    def close(self):
        self.bindings.clear()
        for graph in self.graphs.values():
            graph.close()
        self.graphs.clear()
