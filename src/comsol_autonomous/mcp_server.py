"""MCP 2.4 server exposing the COMSOL Multiphysics Agent Simulation Protocol v2.0."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.types import ToolAnnotations

from .batch_runner import BatchJobManager, check_csv_gate
from .blueprints import build_blueprint, list_blueprints
from .discovery import discover_environment, find_comsol_bin, lookup_reference
from .engine import LiveComsolBackend, MockComsolBackend, SimulationBackend
from .manuals import ManualSearchEngine
from .materials import list_material_presets
from .protocol import (
    ComsolMCPError,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    SERVER_VERSION,
    err_result,
    ok_result,
    resolve_safe_path,
    summarize_protocol_spec,
)
from .verification import diff_models_java, run_mesh_convergence_study, run_parametric_sweep_batch

# Strictly route all logs to stderr so Stdio JSON-RPC frames on stdout are never corrupted.
logging.basicConfig(
    level=os.environ.get("COMSOL_MCP_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("comsol_autonomous.mcp")


@dataclass
class ServerConfig:
    backend: Literal["live", "mock"] = "live"
    cores: int | None = None
    multi: bool = True
    jobs_dir: Path | None = None
    manuals_db: Path | None = None


@dataclass
class AppContext:
    backend: SimulationBackend
    jobs: BatchJobManager
    manuals: ManualSearchEngine
    config: ServerConfig


_CONFIG = ServerConfig(
    backend="mock" if os.environ.get("COMSOL_MCP_BACKEND", "live").lower() == "mock" else "live",
    cores=int(os.environ["COMSOL_MCP_CORES"]) if os.environ.get("COMSOL_MCP_CORES") else None,
    multi=os.environ.get("COMSOL_MCP_MULTI", "1").lower() not in ("0", "false", "no", "off"),
    jobs_dir=Path(os.environ["COMSOL_MCP_JOBS_DIR"]) if os.environ.get("COMSOL_MCP_JOBS_DIR") else None,
    manuals_db=Path(os.environ["COMSOL_MCP_MANUALS_DB"]) if os.environ.get("COMSOL_MCP_MANUALS_DB") else None,
)

_APP: AppContext | None = None


def _require_app() -> AppContext:
    if _APP is None:
        raise ComsolMCPError("E_SESSION_NOT_STARTED", "COMSOL MCP lifespan context is not initialized.")
    return _APP


def _create_backend(cfg: ServerConfig) -> SimulationBackend:
    if cfg.backend == "mock":
        logger.info("Initializing MockComsolBackend (zero-license mode).")
        return MockComsolBackend(default_cores=cfg.cores or 2, default_multi=cfg.multi)
    logger.info("Initializing LiveComsolBackend (lazy COMSOL session, cores=%s, multi=%s).", cfg.cores, cfg.multi)
    return LiveComsolBackend(default_cores=cfg.cores, default_multi=cfg.multi)


@asynccontextmanager
async def _lifespan(server: MCPServer) -> AsyncIterator[AppContext]:
    global _APP
    backend = _create_backend(_CONFIG)
    jobs = BatchJobManager(comsol_bin=find_comsol_bin(), jobs_dir=_CONFIG.jobs_dir)
    manuals = ManualSearchEngine(db_path=_CONFIG.manuals_db)
    ctx_obj = AppContext(backend=backend, jobs=jobs, manuals=manuals, config=_CONFIG)
    _APP = ctx_obj
    try:
        yield ctx_obj
    finally:
        logger.info("Shutting down COMSOL MCP server resources...")
        _APP = None
        try:
            await backend.session_stop()
        except Exception as exc:
            logger.warning("Error stopping COMSOL session: %s", exc)
        if isinstance(backend, LiveComsolBackend):
            backend._worker.shutdown(wait=True)
        jobs.close_all_handles()


mcp = MCPServer(
    name=PROTOCOL_NAME,
    title="COMSOL Multiphysics Agent Simulation MCP v2.0",
    description=(
        "Standards-based MCP 2.4 server wrapping COMSOL Multiphysics 6.x with live node schema introspection, "
        "SQLite FTS5 search over installed official PDF manuals, spatial/logical selectors, nonlocal couplings, "
        "multiphysics & boundary-layer meshing, solver tuning, derived-value integrals, multi-view visual QA, "
        "automated Richardson/GCI mesh convergence, bounded batch sweeps, and Model-as-Code Java diffing."
    ),
    version=SERVER_VERSION,
    instructions=(
        "Prefer introspect-before-write: call comsol_node_schema and comsol_manual_search instead of guessing "
        "COMSOL property names. Use spatial selectors (box_selection or comsol_selection_create) instead of "
        "fragile entity indices. Validate with comsol_study_diagnose before solving, verify mesh independence "
        "via comsol_mesh_convergence_study, check conservation laws with comsol_results_derived_value and "
        "comsol_check_csv_gate, and inspect geometry/mesh/fields with comsol_visual_inspect."
    ),
    lifespan=_lifespan,
)


def _ctx(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context  # type: ignore[return-value]


async def _run_tool(coro: Any) -> dict[str, Any]:
    try:
        return ok_result(await coro)
    except ComsolMCPError as exc:
        logger.warning("Tool error: %s", exc)
        return exc.to_envelope()
    except Exception as exc:
        logger.exception("Unexpected tool failure")
        return err_result(
            code="E_INTERNAL",
            message=str(exc),
            hint="Check server stderr logs and session status via comsol_session_status.",
        )


def _run_sync_tool(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        return ok_result(fn(*args, **kwargs))
    except ComsolMCPError as exc:
        logger.warning("Tool error: %s", exc)
        return exc.to_envelope()
    except Exception as exc:
        logger.exception("Unexpected sync tool failure")
        return err_result(code="E_INTERNAL", message=str(exc))


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
_MUTATE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


# ---------------------------------------------------------------------------
# 1. Session & Discovery Tools (5)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
async def comsol_discover() -> dict[str, Any]:
    """Discover local COMSOL installations, CLI path, Python packages, hardware, and PDF manuals."""
    return _run_sync_tool(discover_environment)


@mcp.tool(annotations=_MUTATE)
async def comsol_session_start(
    ctx: Context, cores: int | None = None, port: int = 0, multi: bool = True, renderer: str = "sw", version: str | None = None
) -> dict[str, Any]:
    """Start a local COMSOL client-server session (multi=True enables parallel GUI attach)."""
    return await _run_tool(_ctx(ctx).backend.session_start(cores=cores, port=port, multi=multi, renderer=renderer, version=version))


@mcp.tool(annotations=_MUTATE)
async def comsol_session_attach(ctx: Context, host: str = "localhost", port: int = 2036, cores: int | None = None) -> dict[str, Any]:
    """Attach to an already running COMSOL Multiphysics Server (comsol mphserver)."""
    return await _run_tool(_ctx(ctx).backend.session_attach(host=host, port=port, cores=cores))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_session_status(ctx: Context) -> dict[str, Any]:
    """Return active session state, port, GUI attach command, loaded models, and backend mode."""
    return await _run_tool(_ctx(ctx).backend.session_status())


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_session_stop(ctx: Context) -> dict[str, Any]:
    """Disconnect client and shut down the owned COMSOL server cleanly."""
    return await _run_tool(_ctx(ctx).backend.session_stop())


# ---------------------------------------------------------------------------
# 2. Model Lifecycle & Inspection Tools (7)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_model_create(ctx: Context, name: str, label: str | None = None) -> dict[str, Any]:
    """Create a new empty COMSOL model in the active session (auto-starts session lazily)."""
    return await _run_tool(_ctx(ctx).backend.model_create(name=name, label=label))


@mcp.tool(annotations=_MUTATE)
async def comsol_model_load(ctx: Context, path: str, name: str | None = None) -> dict[str, Any]:
    """Load an existing .mph model file into the active session."""
    return await _run_tool(_ctx(ctx).backend.model_load(path=path, name=name))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_list(ctx: Context) -> dict[str, Any]:
    """List all models currently loaded in the session."""
    return await _run_tool(_ctx(ctx).backend.model_list())


@mcp.tool(annotations=_MUTATE)
async def comsol_model_save(ctx: Context, name: str, path: str | None = None, format: str | None = None) -> dict[str, Any]:
    """Save a model as .mph, .java, or .m (format auto-detected from file extension when omitted)."""
    return await _run_tool(_ctx(ctx).backend.model_save(name=name, path=path, format=format))


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_model_remove(ctx: Context, name: str) -> dict[str, Any]:
    """Remove a loaded model from the active session memory."""
    return await _run_tool(_ctx(ctx).backend.model_remove(name=name))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_tree(ctx: Context, name: str, max_depth: int = 4) -> dict[str, Any]:
    """Return structured overview of parameters, definitions, components, physics, meshes, studies, and results."""
    return await _run_tool(_ctx(ctx).backend.model_tree(name=name, max_depth=max_depth))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_inspect(ctx: Context, name: str, node_path: str = "") -> dict[str, Any]:
    """Inspect properties, children, and problem messages of a specific model tree node."""
    return await _run_tool(_ctx(ctx).backend.model_inspect(name=name, node_path=node_path))


# ---------------------------------------------------------------------------
# 3. Runtime Introspection & Official PDF Manual Search (5)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
async def comsol_node_schema(
    ctx: Context, name: str, node_path: str = "", include_methods: bool = True
) -> dict[str, Any]:
    """Introspect live node schema (properties, value_type, allowed_values, entry_keys, methods) by tag or label path."""
    return await _run_tool(_ctx(ctx).backend.node_schema(name=name, node_path=node_path, include_methods=include_methods))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_reference_lookup(query: str = "", category: str = "") -> dict[str, Any]:
    """Search curated COMSOL 6.x tags (geometry, physics, BCs, study steps, mesh levels) and core PDF manuals."""
    return _run_sync_tool(lookup_reference, query=query, category=category)


@mcp.tool(annotations=_READ_ONLY)
async def comsol_manual_list(ctx: Context, module: str = "") -> dict[str, Any]:
    """List all installed official COMSOL PDF manuals across modules and show FTS5 index coverage."""
    return _run_sync_tool(_ctx(ctx).manuals.list_manuals, module=module)


@mcp.tool(annotations=_MUTATE)
async def comsol_manual_index(
    ctx: Context, module: str = "", manual: str = "", force: bool = False, max_files: int = 20
) -> dict[str, Any]:
    """Extract and index installed official COMSOL PDF manuals into a persistent SQLite FTS5 database."""
    return _run_sync_tool(_ctx(ctx).manuals.index_manuals, module=module, manual=manual, force=force, max_files=max_files)


@mcp.tool(annotations=_READ_ONLY)
async def comsol_manual_search(
    ctx: Context, query: str, module: str = "", manual: str = "", max_hits: int = 8, auto_index_core: bool = True
) -> dict[str, Any]:
    """BM25 full-text search across indexed official COMSOL PDF manuals (auto-indexes ProgrammingReferenceManual on first use)."""
    return _run_sync_tool(
        _ctx(ctx).manuals.search, query=query, module=module, manual=manual, max_hits=max_hits, auto_index_core=auto_index_core
    )


# ---------------------------------------------------------------------------
# 4. Parameters, Selections & Definitions Tools (6)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_param_set(
    ctx: Context, name: str, params: dict[str, str], descriptions: dict[str, str] | None = None
) -> dict[str, Any]:
    """Set global model parameters (e.g. {'L': '0.1[m]', 'T_hot': '400[K]'}) and optional descriptions."""
    return await _run_tool(_ctx(ctx).backend.param_set(name=name, params=params, descriptions=descriptions))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_param_list(ctx: Context, name: str, evaluate: bool = True) -> dict[str, Any]:
    """List global parameters with raw expressions, evaluated SI values, and descriptions."""
    return await _run_tool(_ctx(ctx).backend.param_list(name=name, evaluate=evaluate))


@mcp.tool(annotations=_MUTATE)
async def comsol_selection_create(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    sel_tag: str = "sel1",
    sel_type: str = "Box",
    dim: int = 2,
    properties: dict[str, Any] | None = None,
    entities: list[int] | None = None,
) -> dict[str, Any]:
    """Create a named component selection (Box, Ball, Cylinder, Disk, Adjacent, Union, Intersection, Difference, Complement, Explicit)."""
    return await _run_tool(
        _ctx(ctx).backend.selection_create(
            name=name, comp_tag=comp_tag, sel_tag=sel_tag, sel_type=sel_type, dim=dim, properties=properties, entities=entities
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_variable_set(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    var_tag: str = "var1",
    variables: dict[str, str] | None = None,
    descriptions: dict[str, str] | None = None,
    dim: int | None = None,
    selection: list[int] | str | None = None,
    global_scope: bool = False,
) -> dict[str, Any]:
    """Define global or component-scoped symbolic variables (expressions with optional domain/boundary selection)."""
    return await _run_tool(
        _ctx(ctx).backend.variable_set(
            name=name,
            comp_tag=comp_tag,
            var_tag=var_tag,
            variables=variables,
            descriptions=descriptions,
            dim=dim,
            selection=selection,
            global_scope=global_scope,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_function_create(
    ctx: Context,
    name: str,
    func_tag: str = "an1",
    func_type: str = "Analytic",
    properties: dict[str, Any] | None = None,
    comp_tag: str | None = None,
) -> dict[str, Any]:
    """Create a global or component function (Analytic, Interpolation, Piecewise, Step, Ramp, Rectangle, Waveform)."""
    return await _run_tool(
        _ctx(ctx).backend.function_create(
            name=name, func_tag=func_tag, func_type=func_type, properties=properties, comp_tag=comp_tag
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_coupling_create(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    op_tag: str = "intop1",
    op_type: str = "Integration",
    op_name: str | None = None,
    dim: int = 3,
    selection: list[int] | str | None = None,
    box_selection: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a nonlocal component coupling operator (Integration, Average, Maximum, Minimum, GeneralProjection, LinearExtrusion)."""
    return await _run_tool(
        _ctx(ctx).backend.coupling_create(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            op_tag=op_tag,
            op_type=op_type,
            op_name=op_name,
            dim=dim,
            selection=selection,
            box_selection=box_selection,
            properties=properties,
        )
    )


# ---------------------------------------------------------------------------
# 5. Geometry, Materials, Physics & Multiphysics Tools (9)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_component_create(
    ctx: Context, name: str, comp_tag: str = "comp1", sdim: int = 3, geom_tag: str = "geom1", mesh_tag: str = "mesh1"
) -> dict[str, Any]:
    """Create a model component with spatial dimension sdim (1, 2, or 3), geometry, and mesh container."""
    return await _run_tool(
        _ctx(ctx).backend.component_create(name=name, comp_tag=comp_tag, sdim=sdim, geom_tag=geom_tag, mesh_tag=mesh_tag)
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    feature_tag: str = "blk1",
    feature_type: str = "Block",
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add a geometry primitive or CAD/mesh import feature (Block, Cylinder, Sphere, Rectangle, Import, etc.)."""
    return await _run_tool(
        _ctx(ctx).backend.geometry_add(
            name=name, comp_tag=comp_tag, geom_tag=geom_tag, feature_tag=feature_tag, feature_type=feature_type, properties=properties
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_boolean(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    feature_tag: str = "dif1",
    op: str = "Difference",
    input_tags: list[str] | None = None,
    input2_tags: list[str] | None = None,
    keep: bool = False,
    keep_interior_boundaries: bool = False,
) -> dict[str, Any]:
    """Add a boolean geometry operation (Union, Difference, Intersection, Compose)."""
    return await _run_tool(
        _ctx(ctx).backend.geometry_boolean(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            feature_tag=feature_tag,
            op=op,
            input_tags=input_tags,
            input2_tags=input2_tags,
            keep=keep,
            keep_interior_boundaries=keep_interior_boundaries,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_geometry_build(ctx: Context, name: str, comp_tag: str = "comp1", geom_tag: str = "geom1") -> dict[str, Any]:
    """Build the geometry sequence and return domain/boundary/edge/vertex counts."""
    return await _run_tool(_ctx(ctx).backend.geometry_build(name=name, comp_tag=comp_tag, geom_tag=geom_tag))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_material_library(query: str = "", category: str = "") -> dict[str, Any]:
    """Search the built-in curated SI engineering material preset library (15 metals, dielectrics, polymers, fluids, gases)."""
    return _run_sync_tool(list_material_presets, query=query, category=category)


@mcp.tool(annotations=_MUTATE)
async def comsol_material_create(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    mat_tag: str = "mat1",
    label: str | None = None,
    properties: dict[str, Any] | None = None,
    domains: list[int] | None = None,
    preset: str | None = None,
) -> dict[str, Any]:
    """Create a material from a built-in preset (e.g. 'copper', 'water_20c') and/or explicit propertyGroup('def') properties."""
    return await _run_tool(
        _ctx(ctx).backend.material_create(
            name=name, comp_tag=comp_tag, mat_tag=mat_tag, label=label, properties=properties, domains=domains, preset=preset
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_physics_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    phys_tag: str = "ht",
    interface: str = "HeatTransfer",
    domains: list[int] | None = None,
) -> dict[str, Any]:
    """Add a physics interface (e.g. HeatTransfer, SolidMechanics, LaminarFlow, Electrostatics, PressureAcoustics)."""
    return await _run_tool(
        _ctx(ctx).backend.physics_add(
            name=name, comp_tag=comp_tag, geom_tag=geom_tag, phys_tag=phys_tag, interface=interface, domains=domains
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_physics_feature_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    phys_tag: str = "ht",
    feature_tag: str = "temp1",
    feature_type: str = "TemperatureBoundary",
    dim: int = 2,
    selection: list[int] | str | None = None,
    box_selection: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add a physics boundary/domain feature using explicit IDs, 'all', named selection, or box_selection."""
    return await _run_tool(
        _ctx(ctx).backend.physics_feature_add(
            name=name,
            comp_tag=comp_tag,
            phys_tag=phys_tag,
            feature_tag=feature_tag,
            feature_type=feature_type,
            dim=dim,
            selection=selection,
            box_selection=box_selection,
            properties=properties,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_multiphysics_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    geom_tag: str = "geom1",
    mp_tag: str = "te1",
    coupling_type: str = "ThermalExpansion",
    sdim: int = 3,
    properties: dict[str, Any] | None = None,
    selection: list[int] | str | None = None,
) -> dict[str, Any]:
    """Add a multiphysics coupling node (e.g. ThermalExpansion, ElectromagneticHeating, FluidStructureInteraction; sdim=-1 for global)."""
    return await _run_tool(
        _ctx(ctx).backend.multiphysics_add(
            name=name,
            comp_tag=comp_tag,
            geom_tag=geom_tag,
            mp_tag=mp_tag,
            coupling_type=coupling_type,
            sdim=sdim,
            properties=properties,
            selection=selection,
        )
    )


# ---------------------------------------------------------------------------
# 6. Mesh Architecture Tools (2)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_mesh_build(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    hauto: int = 5,
    hmax: str | float | None = None,
    hmin: str | float | None = None,
    hgrad: float | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    """Configure mesh size (hauto 1..9 or custom bounds), build, and return element/quality/volume statistics."""
    return await _run_tool(
        _ctx(ctx).backend.mesh_build(
            name=name, comp_tag=comp_tag, mesh_tag=mesh_tag, hauto=hauto, hmax=hmax, hmin=hmin, hgrad=hgrad, method=method
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_mesh_feature_add(
    ctx: Context,
    name: str,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    feature_tag: str = "bl1",
    feature_type: str = "BndLayer",
    parent_tag: str | None = None,
    dim: int | None = None,
    selection: list[int] | str | None = None,
    box_selection: dict[str, Any] | None = None,
    properties: dict[str, Any] | None = None,
    bndlayer_props: dict[str, Any] | None = None,
    build: bool = False,
) -> dict[str, Any]:
    """Add advanced mesh feature (BndLayer + BndLayerProp, local Size, Distribution, Swept, Mapped, FreeTet, FreeTri, Refine)."""
    return await _run_tool(
        _ctx(ctx).backend.mesh_feature_add(
            name=name,
            comp_tag=comp_tag,
            mesh_tag=mesh_tag,
            feature_tag=feature_tag,
            feature_type=feature_type,
            parent_tag=parent_tag,
            dim=dim,
            selection=selection,
            box_selection=box_selection,
            properties=properties,
            bndlayer_props=bndlayer_props,
            build=build,
        )
    )


# ---------------------------------------------------------------------------
# 7. Study, Solver Tuning & Diagnostics Tools (6)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_study_create(
    ctx: Context,
    name: str,
    study_tag: str = "std1",
    study_type: str = "Stationary",
    step_tag: str | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a study and solver step (Stationary, Transient, Eigenfrequency, Frequency, Parametric)."""
    return await _run_tool(
        _ctx(ctx).backend.study_create(
            name=name, study_tag=study_tag, study_type=study_type, step_tag=step_tag, properties=properties
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_solver_configure(
    ctx: Context,
    name: str,
    study_tag: str = "std1",
    linear_solver: str | None = None,
    coupling_mode: str | None = None,
    dtech: str | None = None,
    maxiter: int | None = None,
    ntolfact: float | None = None,
    rtol: str | float | None = None,
    atolglobal: str | float | None = None,
    tstepsbdf: str | None = None,
    maxorder: int | None = None,
    initial_step: str | float | None = None,
    max_step: str | float | None = None,
    extra_properties: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tune direct/nonlinear/time-dependent solver settings (with macOS ARM64 PARDISO->MUMPS safeguard)."""
    return await _run_tool(
        _ctx(ctx).backend.solver_configure(
            name=name,
            study_tag=study_tag,
            linear_solver=linear_solver,
            coupling_mode=coupling_mode,
            dtech=dtech,
            maxiter=maxiter,
            ntolfact=ntolfact,
            rtol=rtol,
            atolglobal=atolglobal,
            tstepsbdf=tstepsbdf,
            maxorder=maxorder,
            initial_step=initial_step,
            max_step=max_step,
            extra_properties=extra_properties,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_study_solve(ctx: Context, name: str, study_tag: str | None = None) -> dict[str, Any]:
    """Run the specified study (or default study) with ARM64 MUMPS auto-switch and report wall time/problems."""
    return await _run_tool(_ctx(ctx).backend.study_solve(name=name, study_tag=study_tag))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_validate(
    ctx: Context, name: str, min_mesh_quality: float = 0.05, require_mesh: bool = True, require_study: bool = True
) -> dict[str, Any]:
    """Run pre-solve sanity checks (problems, parameters, physics, mesh quality, study presence)."""
    return await _run_tool(
        _ctx(ctx).backend.model_validate(
            name=name, min_mesh_quality=min_mesh_quality, require_mesh=require_mesh, require_study=require_study
        )
    )


@mcp.tool(annotations=_READ_ONLY)
async def comsol_study_diagnose(ctx: Context, name: str, study_tag: str | None = None) -> dict[str, Any]:
    """Produce ranked diagnostic issues and concrete recommended MCP tool actions for self-healing."""
    return await _run_tool(_ctx(ctx).backend.study_diagnose(name=name, study_tag=study_tag))


@mcp.tool(annotations=_MUTATE)
async def comsol_model_submit_batch(
    ctx: Context,
    name: str,
    save_path: str,
    output_path: str | None = None,
    cores: int = 4,
    renderer: str = "sw",
    study: str | None = None,
    nosave: bool = False,
) -> dict[str, Any]:
    """Hand off an interactively built live model to a non-blocking headless 'comsol batch' job."""
    async def _submit() -> dict[str, Any]:
        saved = await _ctx(ctx).backend.model_save(name=name, path=save_path, format="mph")
        job = await _ctx(ctx).jobs.start_batch(
            input_file=saved["path"],
            output_file=output_path,
            cores=cores,
            renderer=renderer,
            nosave=nosave,
            study=study,
            job_name=name,
        )
        return {"saved_model": saved, "batch_job": job}

    return await _run_tool(_submit())


# ---------------------------------------------------------------------------
# 8. Postprocessing, Derived Values & Visual QA Tools (6)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_dataset_create(
    ctx: Context,
    name: str,
    dataset_tag: str = "cpl1",
    dataset_type: str = "CutPlane",
    source_dataset: str | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a postprocessing dataset (CutPlane, CutLine3D, CutLine2D, CutPoint3D, CutPoint2D, Surface, Edge)."""
    return await _run_tool(
        _ctx(ctx).backend.dataset_create(
            name=name, dataset_tag=dataset_tag, dataset_type=dataset_type, source_dataset=source_dataset, properties=properties
        )
    )


@mcp.tool(annotations=_READ_ONLY)
async def comsol_results_evaluate(
    ctx: Context,
    name: str,
    expression: str | list[str],
    unit: str | list[str] | None = None,
    dataset: str | None = None,
    inner: str | list[int] | None = None,
    outer: int | None = None,
    save_csv: str | None = None,
) -> dict[str, Any]:
    """Evaluate a field or global expression; returns summary statistics + bounded preview (optional full CSV)."""
    return await _run_tool(
        _ctx(ctx).backend.results_evaluate(
            name=name, expression=expression, unit=unit, dataset=dataset, inner=inner, outer=outer, save_csv=save_csv
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_results_derived_value(
    ctx: Context,
    name: str,
    num_type: str = "IntSurface",
    expression: str = "1",
    unit: str | None = None,
    dataset: str | None = None,
    dim: int = 2,
    selection: list[int] | str | None = None,
    box_selection: dict[str, Any] | None = None,
    comp_tag: str = "comp1",
    num_tag: str | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute derived numerical values (IntVolume, IntSurface, IntLine, AvSurface, AvVolume, MaxVolume, MinVolume, EvalGlobal)."""
    return await _run_tool(
        _ctx(ctx).backend.results_derived_value(
            name=name,
            num_type=num_type,
            expression=expression,
            unit=unit,
            dataset=dataset,
            dim=dim,
            selection=selection,
            box_selection=box_selection,
            comp_tag=comp_tag,
            num_tag=num_tag,
            properties=properties,
        )
    )


@mcp.tool(annotations=_MUTATE, structured_output=False)
async def comsol_results_plot_export(
    ctx: Context,
    name: str,
    output_path: str,
    expr: str | None = None,
    plot_group: str | None = None,
    dim: int = 3,
    dataset: str | None = None,
    width: int = 1024,
    height: int = 768,
    return_image: bool = False,
) -> Any:
    """Export a COMSOL plot group to PNG (optionally returning an inline MCP Image)."""
    try:
        data = await _ctx(ctx).backend.results_plot_export(
            name=name, output_path=output_path, expr=expr, plot_group=plot_group, dim=dim, dataset=dataset, width=width, height=height, return_image=return_image
        )
        img_bytes = data.pop("_image_bytes", None)
        env = ok_result(data)
        if return_image and img_bytes:
            return [json.dumps(env, ensure_ascii=False), Image(data=img_bytes, format="png")]
        return json.dumps(env, ensure_ascii=False)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False)
    except Exception as exc:
        logger.exception("Plot export failed")
        return json.dumps(err_result("E_EXPORT_FAILED", str(exc)), ensure_ascii=False)


@mcp.tool(annotations=_MUTATE)
async def comsol_results_export(
    ctx: Context,
    name: str,
    export_tag: str | None = None,
    output_path: str | None = None,
    expr: str | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Run an existing COMSOL export node or export numerical expression data to CSV/TXT."""
    return await _run_tool(
        _ctx(ctx).backend.results_export(name=name, export_tag=export_tag, output_path=output_path, expr=expr, dataset=dataset)
    )


@mcp.tool(annotations=_MUTATE, structured_output=False)
async def comsol_visual_inspect(
    ctx: Context,
    name: str,
    output_dir: str,
    targets: list[str] | None = None,
    expr: str | None = None,
    views: list[str] | None = None,
    dim: int = 3,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    dataset: str | None = None,
    width: int = 800,
    height: int = 600,
    return_images: bool = False,
) -> Any:
    """Export multi-view mesh-quality and field PNG screenshots for visual QA (optionally returning inline MCP Images)."""
    try:
        data = await _ctx(ctx).backend.visual_inspect(
            name=name,
            output_dir=output_dir,
            targets=targets,
            expr=expr,
            views=views,
            dim=dim,
            comp_tag=comp_tag,
            mesh_tag=mesh_tag,
            dataset=dataset,
            width=width,
            height=height,
            return_images=return_images,
        )
        raw_images = data.pop("_raw_images", None)
        env = ok_result(data)
        if return_images and raw_images:
            blocks: list[Any] = [json.dumps(env, ensure_ascii=False)]
            for _, png_bytes in raw_images:
                blocks.append(Image(data=png_bytes, format="png"))
            return blocks
        return json.dumps(env, ensure_ascii=False)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False)
    except Exception as exc:
        logger.exception("visual_inspect failed")
        return json.dumps(err_result("E_EXPORT_FAILED", str(exc)), ensure_ascii=False)


# ---------------------------------------------------------------------------
# 9. Automated Scientific Verification Tools (3)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_mesh_convergence_study(
    ctx: Context,
    name: str,
    expression: str | None = None,
    unit: str | None = None,
    derived_value_spec: dict[str, Any] | None = None,
    hauto_levels: list[int] | None = None,
    hmax_values: list[str | float] | None = None,
    study_tag: str | None = None,
    comp_tag: str = "comp1",
    mesh_tag: str = "mesh1",
    dataset: str | None = None,
    stat: str = "mean",
    save_csv: str | None = None,
) -> dict[str, Any]:
    """Run coarse-to-fine mesh independence study with Richardson extrapolation and Roache GCI (Fs=1.25)."""
    return await _run_tool(
        run_mesh_convergence_study(
            backend=_ctx(ctx).backend,
            name=name,
            expression=expression,
            unit=unit,
            derived_value_spec=derived_value_spec,
            hauto_levels=hauto_levels,
            hmax_values=hmax_values,
            study_tag=study_tag,
            comp_tag=comp_tag,
            mesh_tag=mesh_tag,
            dataset=dataset,
            stat=stat,
            save_csv=save_csv,
        )
    )


@mcp.tool(annotations=_MUTATE)
async def comsol_parametric_sweep_batch(
    ctx: Context,
    input_file: str,
    param_grid: dict[str, list[Any]],
    output_dir: str,
    cores_per_job: int = 2,
    max_parallel: int = 2,
    renderer: str = "sw",
    study: str | None = None,
    nosave: bool = False,
    csv_gate_rules: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
    max_cases: int = 64,
    poll_interval: float = 1.0,
    timeout_per_job: int = 1800,
) -> dict[str, Any]:
    """Expand a Cartesian parameter grid and run bounded-concurrency 'comsol batch' jobs with optional CSV gates."""
    return await _run_tool(
        run_parametric_sweep_batch(
            batch_manager=_ctx(ctx).jobs,
            input_file=input_file,
            param_grid=param_grid,
            output_dir=output_dir,
            cores_per_job=cores_per_job,
            max_parallel=max_parallel,
            renderer=renderer,
            study=study,
            nosave=nosave,
            csv_gate_rules=csv_gate_rules,
            extra_args=extra_args,
            max_cases=max_cases,
            poll_interval=poll_interval,
            timeout_per_job=timeout_per_job,
        )
    )


@mcp.tool(annotations=_READ_ONLY)
async def comsol_model_diff(
    ctx: Context,
    name: str,
    baseline_java_path: str | None = None,
    other_model_name: str | None = None,
    context_lines: int = 3,
) -> dict[str, Any]:
    """Compute a unified Model-as-Code Java diff against a baseline .java file or another loaded model."""
    return await _run_tool(
        diff_models_java(
            backend=_ctx(ctx).backend,
            name=name,
            baseline_java_path=baseline_java_path,
            other_model_name=other_model_name,
            context_lines=context_lines,
        )
    )


# ---------------------------------------------------------------------------
# 10. Multi-Domain Physics Blueprints (2)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_READ_ONLY)
async def comsol_blueprint_list() -> dict[str, Any]:
    """List curated multi-domain starter simulation blueprints with analytical validation formulas."""
    return _run_sync_tool(list_blueprints)


@mcp.tool(annotations=_MUTATE)
async def comsol_blueprint_build(
    ctx: Context,
    blueprint_id: str,
    model_name: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Instantiate a validated research-ready physics blueprint (e.g. heat_conduction_3d, thermo_mechanical_3d, laminar_channel_2d)."""
    return await _run_tool(build_blueprint(_ctx(ctx).backend, blueprint_id=blueprint_id, model_name=model_name, overrides=overrides))


# ---------------------------------------------------------------------------
# 11. Universal Safe Java API Bridge (1)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_api_invoke(ctx: Context, name: str, steps: list[dict[str, Any]], return_result: bool = True) -> dict[str, Any]:
    """Safely invoke a chained call starting strictly from model.java on com.comsol.* objects."""
    return await _run_tool(_ctx(ctx).backend.api_invoke(name=name, steps=steps, return_result=return_result))


# ---------------------------------------------------------------------------
# 12. Async Batch Solver, Java Compiler & Validity Gates (7)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=_MUTATE)
async def comsol_batch_compile(
    ctx: Context, java_file: str, classpath_add: str | None = None, cwd: str | None = None, timeout: int = 180
) -> dict[str, Any]:
    """Compile a COMSOL Model Java file into a .class file via 'comsol compile'."""
    return await _run_tool(_ctx(ctx).jobs.compile_java(java_file=java_file, classpath_add=classpath_add, cwd=cwd, timeout=timeout))


@mcp.tool(annotations=_MUTATE)
async def comsol_batch_start(
    ctx: Context,
    input_file: str,
    output_file: str | None = None,
    cores: int = 4,
    renderer: str = "sw",
    nosave: bool = False,
    study: str | None = None,
    pname: str | None = None,
    plist: str | None = None,
    extra_args: list[str] | None = None,
    cwd: str | None = None,
    job_name: str | None = None,
) -> dict[str, Any]:
    """Launch a non-blocking 'comsol batch' subprocess job and return its tracked job_id."""
    return await _run_tool(
        _ctx(ctx).jobs.start_batch(
            input_file=input_file,
            output_file=output_file,
            cores=cores,
            renderer=renderer,
            nosave=nosave,
            study=study,
            pname=pname,
            plist=plist,
            extra_args=extra_args,
            cwd=cwd,
            job_name=job_name,
        )
    )


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_status(ctx: Context, job_id: str, tail_lines: int = 30) -> dict[str, Any]:
    """Check status, return code, wall time, and recent log tail for an async batch job."""
    return await _run_tool(_ctx(ctx).jobs.get_status(job_id=job_id, tail_lines=tail_lines))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_log(ctx: Context, job_id: str, tail_lines: int = 100) -> dict[str, Any]:
    """Read tail lines of batch.log, stdout.log, and stderr.log for a tracked job."""
    return await _run_tool(_ctx(ctx).jobs.read_log(job_id=job_id, tail_lines=tail_lines))


@mcp.tool(annotations=_DESTRUCTIVE)
async def comsol_batch_cancel(ctx: Context, job_id: str) -> dict[str, Any]:
    """Terminate a running batch job (SIGTERM, then SIGKILL after 5s if still alive)."""
    return await _run_tool(_ctx(ctx).jobs.cancel_job(job_id=job_id))


@mcp.tool(annotations=_READ_ONLY)
async def comsol_batch_list(ctx: Context) -> dict[str, Any]:
    """List all batch jobs tracked in the jobs directory, including jobs recovered from earlier server runs."""
    return await _run_tool(_ctx(ctx).jobs.list_jobs())


@mcp.tool(annotations=_READ_ONLY)
async def comsol_check_csv_gate(csv_path: str, rules: dict[str, Any]) -> dict[str, Any]:
    """Evaluate physical and numerical validity gates (min_rows, no_nan, min_ge, max_le, abs_max_le) on a CSV."""
    return _run_sync_tool(check_csv_gate, csv_path=csv_path, rules=rules)


# ---------------------------------------------------------------------------
# MCP Resources (9: 6 static + 3 templates)
# ---------------------------------------------------------------------------


@mcp.resource("comsol://status", mime_type="application/json")
async def res_status() -> str:
    """Live session status JSON."""
    return json.dumps(ok_result(await _require_app().backend.session_status()), ensure_ascii=False, indent=2)


@mcp.resource("comsol://models", mime_type="application/json")
async def res_models() -> str:
    """Currently loaded models list JSON."""
    return json.dumps(ok_result(await _require_app().backend.model_list()), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/tree", mime_type="application/json")
async def res_model_tree(name: str) -> str:
    """Model tree JSON for the given loaded model name."""
    try:
        return json.dumps(ok_result(await _require_app().backend.model_tree(name=name)), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/parameters", mime_type="application/json")
async def res_model_parameters(name: str) -> str:
    """Global parameters JSON for the given loaded model name."""
    try:
        return json.dumps(ok_result(await _require_app().backend.param_list(name=name, evaluate=True)), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://model/{name}/problems", mime_type="application/json")
async def res_model_problems(name: str) -> str:
    """Validation and model problems JSON for the given loaded model name."""
    try:
        return json.dumps(ok_result(await _require_app().backend.model_validate(name=name)), ensure_ascii=False, indent=2)
    except ComsolMCPError as exc:
        return json.dumps(exc.to_envelope(), ensure_ascii=False, indent=2)


@mcp.resource("comsol://jobs", mime_type="application/json")
async def res_jobs() -> str:
    """Tracked async batch jobs JSON."""
    return json.dumps(ok_result(await _require_app().jobs.list_jobs()), ensure_ascii=False, indent=2)


@mcp.resource("comsol://materials", mime_type="application/json")
async def res_materials() -> str:
    """Curated engineering material preset catalog JSON."""
    return json.dumps(ok_result(list_material_presets()), ensure_ascii=False, indent=2)


@mcp.resource("comsol://blueprints", mime_type="application/json")
async def res_blueprints() -> str:
    """Multi-domain starter physics blueprint catalog JSON."""
    return json.dumps(ok_result(list_blueprints()), ensure_ascii=False, indent=2)


@mcp.resource("comsol://protocol/spec", mime_type="application/json")
async def res_protocol_spec() -> str:
    """Formal machine-readable COMSOL Agent MCP v2.0 protocol specification."""
    return json.dumps(ok_result(summarize_protocol_spec()), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# MCP Prompts (5)
# ---------------------------------------------------------------------------


@mcp.prompt()
def comsol_simulate_workflow(goal: str, physics_domain: str = "general") -> str:
    """Standard end-to-end agentic COMSOL simulation workflow prompt."""
    return (
        f"You are driving COMSOL Multiphysics via {PROTOCOL_NAME} v{PROTOCOL_VERSION}.\n"
        f"Goal: {goal}\n"
        f"Physics domain: {physics_domain}\n\n"
        "Follow this introspect-first workflow:\n"
        "1. Call comsol_discover, comsol_blueprint_list, and comsol_manual_search to confirm API tags and licensed modules.\n"
        "2. Create from a blueprint (comsol_blueprint_build) or build manually with comsol_model_create, comsol_param_set, comsol_component_create, and comsol_geometry_*.\n"
        "3. Use comsol_material_library / preset and spatial selectors (box_selection or comsol_selection_create) instead of entity IDs.\n"
        "4. Add definitions (comsol_variable_set, comsol_function_create, comsol_coupling_create) and multiphysics (comsol_multiphysics_add) as needed.\n"
        "5. Before mutating unfamiliar node properties, inspect exact allowed_values via comsol_node_schema.\n"
        "6. Build mesh (comsol_mesh_build + comsol_mesh_feature_add for BndLayer/Swept/Distribution) and tune solver via comsol_solver_configure.\n"
        "7. Run comsol_study_diagnose, solve via comsol_study_solve, verify conservation via comsol_results_derived_value, visually inspect via comsol_visual_inspect, and save .mph/.java.\n"
        "8. Call comsol_session_stop when finished."
    )


@mcp.prompt()
def comsol_diagnose_convergence(model_name: str, error_summary: str = "") -> str:
    """Prompt guiding systematic convergence and mesh failure diagnosis."""
    return (
        f"Diagnose convergence or solver failure for COMSOL model '{model_name}'.\n"
        f"Reported error: {error_summary or '(none provided)'}\n\n"
        "Diagnostic checklist:\n"
        f"1. Call comsol_study_diagnose(name='{model_name}') and execute recommended_actions.\n"
        "2. Inspect solver/feature schemas via comsol_node_schema and check official guidance via comsol_manual_search.\n"
        "3. Verify mesh quality visually via comsol_visual_inspect(targets=['mesh'], views=['iso','xy']).\n"
        "4. Adjust damping/tolerances/direct solver via comsol_solver_configure (e.g. linear_solver='mumps', dtech='auto').\n"
        "5. Verify outputs and conservation using comsol_results_derived_value and comsol_check_csv_gate."
    )


@mcp.prompt()
def comsol_batch_java_workflow(java_path: str, cores: int = 4) -> str:
    """Prompt guiding compile + non-blocking batch run + CSV physical gate validation."""
    return (
        f"Execute a headless COMSOL Java batch run for '{java_path}' using {cores} cores:\n"
        f"1. Call comsol_batch_compile(java_file='{java_path}') and confirm compiled=True.\n"
        f"2. Launch comsol_batch_start(input_file='<compiled.class>', cores={cores}, renderer='sw', nosave=True).\n"
        "3. Poll comsol_batch_status and inspect comsol_batch_log until finished.\n"
        "4. Run comsol_check_csv_gate on generated CSV outputs before accepting results."
    )


@mcp.prompt()
def comsol_autonomous_research_loop(research_question: str, model_name: str = "study_model") -> str:
    """Superhuman autonomous research loop: blueprint -> schema -> solve -> GCI -> conservation -> visual QA -> diff."""
    return (
        f"Execute a rigorous autonomous COMSOL study for: {research_question} (model='{model_name}').\n"
        "1. Search local official PDF manuals (comsol_manual_search) for physics/API best practices.\n"
        "2. Build baseline model and export baseline.java for Model-as-Code tracking.\n"
        "3. Run comsol_study_diagnose -> fix all issues -> comsol_study_solve.\n"
        "4. Run comsol_mesh_convergence_study across >= 3 grid levels and report Richardson extrapolation + Roache GCI.\n"
        "5. Verify global conservation laws using comsol_results_derived_value (e.g., inlet/outlet flux or heat balance).\n"
        "6. Capture mesh and field PNGs with comsol_visual_inspect(return_images=True) and inspect for anomalies.\n"
        "7. For parameter exploration, hand off via comsol_model_submit_batch or comsol_parametric_sweep_batch with csv_gate_rules.\n"
        "8. Report final Model-as-Code diff via comsol_model_diff."
    )


@mcp.prompt()
def comsol_mesh_independence_workflow(model_name: str, observable_expr: str) -> str:
    """Prompt for automated Richardson extrapolation and Roache GCI mesh independence check."""
    return (
        f"Perform a formal mesh independence study on model '{model_name}' for observable '{observable_expr}':\n"
        f"1. Call comsol_mesh_convergence_study(name='{model_name}', expression='{observable_expr}', hauto_levels=[8, 7, 6]).\n"
        "2. Inspect gci.gci_fine_pct, gci.observed_order_p, and gci.richardson_estimate.\n"
        "3. If gci_fine_pct > 1.0%, add a finer level (e.g. hauto=5 or explicit hmax_values) or local refinement via comsol_mesh_feature_add.\n"
        f"4. Export mesh quality screenshot via comsol_visual_inspect(name='{model_name}', targets=['mesh'])."
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="comsol-mcp",
        description=f"{PROTOCOL_NAME} v{PROTOCOL_VERSION} MCP 2.4 server",
    )
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http transport")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for streamable-http transport")
    parser.add_argument(
        "--backend",
        choices=["live", "mock"],
        default=os.environ.get("COMSOL_MCP_BACKEND", "live"),
        help="Simulation backend (live COMSOL 6.x or deterministic mock)",
    )
    parser.add_argument("--cores", type=int, default=None, help="Default CPU cores for COMSOL sessions")
    parser.add_argument(
        "--multi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start COMSOL Server with multi='on' so COMSOL Desktop can attach concurrently",
    )
    parser.add_argument("--jobs-dir", type=Path, default=None, help="Directory for tracked batch job metadata/logs")
    parser.add_argument("--manuals-db", type=Path, default=None, help="SQLite FTS5 path for indexed COMSOL PDF manuals")
    return parser


def run_server(args: argparse.Namespace) -> None:
    global _CONFIG
    _CONFIG = ServerConfig(
        backend=args.backend,
        cores=args.cores,
        multi=bool(args.multi),
        jobs_dir=args.jobs_dir,
        manuals_db=args.manuals_db,
    )
    logger.info(
        "Starting %s v%s (server %s) transport=%s backend=%s cores=%s multi=%s",
        PROTOCOL_NAME,
        PROTOCOL_VERSION,
        SERVER_VERSION,
        args.transport,
        args.backend,
        args.cores,
        args.multi,
    )
    if args.transport == "streamable-http":
        asyncio.run(mcp.run_streamable_http_async(host=args.host, port=args.port))
    else:
        mcp.run(transport="stdio")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_server(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
