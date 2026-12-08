"""Cold-stage recipe search and preparation through Forge's public Graph API.

The caller supplies the complete phase evaluator, resource ownership and reuse
scope. This module neither schedules trials nor selects compiler configurations.
It is benchmark tooling; importing gswarp does not import CompileIQ or search.
"""

import json
from collections.abc import Mapping
from pathlib import Path


def _contracts(workload_context, evaluation_contract, backend_environment):
    values = dict(workload_context=workload_context,
                  evaluation_contract=evaluation_contract,
                  backend_environment=backend_environment)
    if any(value is None for value in values.values()):
        raise ValueError("stage tuning requires all three Forge reuse contexts")
    return values


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8")


def search_stage(definition, evaluator, *, target, budget, workload_context,
                 evaluation_contract, backend_environment, report_directory,
                 providers=None, available_capabilities=(), strategy=None,
                 checkpoint=None):
    """Search once at a frozen stage and retain Forge's complete evidence.

    ``evaluator(graph, recipe)`` must reset mutable state, warm up, measure the
    production phase and verify its outputs. For backward phases, restore/zero
    every accumulating gradient on every replay, using the production sequence.
    Include binding and producer/consumer work in ``wall_ns`` when those costs
    belong to the claimed phase. Wait at measurement-window boundaries, not at
    each kernel. The evaluator owns synchronization; this helper submits none.

    Metrics and their exact scope belong in GraphEvaluationContract. A process
    peak-memory constraint needs a separately measured metric: Forge's automatic
    materialized_memory_bytes covers only known Graph allocations. Torch-only
    allocator metrics do not cover Forge/Vulkan memory or deduplicate shared
    CUDA/Vulkan storage. Preserve these boundaries when naming memory metrics.

    Pass Forge GraphOptimizationTarget/GraphSearchBudget and its three public
    context objects. Built-in providers remain the default. Use a new directory
    for each search so a partial result cannot leave an older selection behind.
    """
    if target is None:
        raise ValueError("stage tuning requires an explicit optimization target")
    contracts = _contracts(workload_context, evaluation_contract, backend_environment)
    directory = Path(report_directory)
    directory.mkdir(parents=True, exist_ok=False)
    if providers is not None:
        providers = tuple(providers)
    if isinstance(checkpoint, (str, Path)):
        checkpoint = json.loads(Path(checkpoint).read_text(encoding="utf8"))
    decision = definition.search_recipes(
        engine="compileiq", target=target, budget=budget, providers=providers,
        available_capabilities=available_capabilities, strategy=strategy,
        checkpoint=checkpoint, **contracts,
    ).run(evaluator)
    _write_json(directory / "decision.json", decision.to_dict())
    (directory / "report.json").write_text(decision.report.to_json(), encoding="utf8")
    (directory / "report.md").write_text(decision.report.to_markdown(), encoding="utf8")
    _write_json(directory / "checkpoint.json", decision.checkpoint.to_dict())
    if decision.selection_artifact is not None:
        _write_json(directory / "selection.json", decision.selection_artifact.to_dict())
    return decision


def prepare_stage(definition, artifact, *, target, workload_context,
                  evaluation_contract, backend_environment, providers=None,
                  available_capabilities=(), materialization_options=None):
    """Check historical evidence and materialize once for a stable phase.

    Returns ``(materialized, applicability)``. If structure or measurement scope
    drifted, materialized is None: retain the ordinary baseline and schedule any
    new search outside perform. No private qualification rules are duplicated.

    Keep the returned owner alive for all replays and pending work; close it at
    the same safe lifecycle boundary as the ordinary graph. Its executor may
    bind current resources each replay inside the caller's access scope. This
    helper never caches tensors, bindings, addresses or autograd checkpoints.
    """
    if target is None:
        raise ValueError("stage preparation requires the measured target")
    contracts = _contracts(workload_context, evaluation_contract, backend_environment)
    if not isinstance(artifact, Mapping):
        artifact = json.loads(Path(artifact).read_text(encoding="utf8"))
    if providers is not None:
        providers = tuple(providers)
    options = dict(providers=providers, available_capabilities=available_capabilities)
    applicability = definition.check_recipe_applicability(
        artifact, target=target, **options, **contracts,
    )
    if not applicability.structurally_resolvable or not applicability.evidence_applicable:
        return None, applicability
    selection = definition.resolve_recipe(artifact, **options)
    materialized = definition.materialize(selection, **options,
                                         **(materialization_options or {}))
    return materialized, applicability
