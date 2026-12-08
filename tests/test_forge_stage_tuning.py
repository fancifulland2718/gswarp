"""CPU contract for public Forge recipe search, evidence restore and drift."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from forge_stage_tuning import prepare_stage, search_stage


@unittest.skipUnless(importlib.util.find_spec("taichi_forge") and
                     importlib.util.find_spec("compileiq"), "requires Forge and matching CompileIQ")
class StageTuningTests(unittest.TestCase):
    def test_cpu_search_restore_and_scope_drift(self):
        import numpy as np
        import taichi_forge as ti

        ti.init(arch=ti.cpu, enable_fallback=False, cpu_max_num_threads=2, offline_cache=False)

        @ti.kernel
        def affine(source: ti.types.ndarray(ti.i32, ndim=1), output: ti.types.ndarray(ti.i32, ndim=1)):
            for i in range(source.shape[0]):
                output[i] = 2 * source[i] + 1

        source, output = ti.ndarray(ti.i32, 33), ti.ndarray(ti.i32, 33)
        values = np.arange(33, dtype=np.int32)
        builder = ti.graph.GraphBuilder()
        builder.dispatch(affine, ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "source", ti.i32, ndim=1),
                         ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "output", ti.i32, ndim=1))
        definition = builder.freeze()
        target = ti.graph.GraphOptimizationTarget(objectives=(("wall_ns", "min"),))
        contexts = dict(
            workload_context=ti.graph.GraphWorkloadContext({"operation": "affine", "size": 33}),
            evaluation_contract=ti.graph.GraphEvaluationContract({
                "correctness": "exact i32", "warmup": 1, "replays": 2,
                "wall_ns": "CPU host bind, submit and completion per replay"}),
            backend_environment=ti.graph.GraphBackendEnvironment({"arch": "cpu", "threads": 2}),
        )
        observations = []

        def evaluator(graph, recipe):
            source.from_numpy(values)
            output.fill(0)
            graph.run(graph.bind({"source": source, "output": output}))
            ti.sync()
            start = perf_counter_ns()
            for _ in range(2):
                graph.run(graph.bind({"source": source, "output": output}))
            ti.sync()
            elapsed = (perf_counter_ns() - start) / 2
            np.testing.assert_array_equal(output.to_numpy(), values * 2 + 1)
            observations.append(recipe.recipe_id)
            return {"wall_ns": elapsed}

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "search"
            decision = search_stage(
                definition, evaluator, target=target,
                budget=ti.graph.GraphSearchBudget(evaluation_limit=16, repeat_count=2,
                                                  terminal_repeat_count=2),
                report_directory=directory, **contexts,
            )
            self.assertEqual(decision.status, "selected")
            self.assertGreaterEqual(len(observations), 2)
            measured_count = len(observations)
            self.assertEqual({p.name for p in directory.iterdir()},
                             {"decision.json", "report.json", "report.md", "checkpoint.json", "selection.json"})
            self.assertEqual(json.loads((directory / "decision.json").read_text())["status"], "selected")
            materialized, report = prepare_stage(definition, directory / "selection.json",
                                                target=target, **contexts)
            self.assertTrue(report.evidence_applicable)
            with materialized:
                source.from_numpy(values + 7)
                materialized.executor.run(materialized.executor.bind({"source": source, "output": output}))
                np.testing.assert_array_equal(output.to_numpy(), (values + 7) * 2 + 1)
            drifted = dict(contexts, workload_context=ti.graph.GraphWorkloadContext({"operation": "affine", "size": 34}))
            missing, report = prepare_stage(definition, directory / "selection.json",
                                           target=target, **drifted)
            self.assertIsNone(missing)
            self.assertFalse(report.evidence_applicable)
            self.assertIn("workload_context_id", report.drift_fields)
            self.assertEqual(len(observations), measured_count)  # Preparation never invokes the evaluator.
        ti.reset()


if __name__ == "__main__":
    unittest.main()
