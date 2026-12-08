"""One profiled run of the scaling study: 3d flow, ten fractures, one time step.

Run with ``mpiexec -n N python run_case.py --cell-size H --out result.json``.
``--check`` additionally compares the solution with a serial direct solve (small
meshes only).

Timing: every phase is entered and left through an MPI barrier, so its time is that of
the slowest rank. The time each rank needs *before* waiting at the closing barrier is
recorded too, which shows the load imbalance. Phases may be nested; ``self`` time
excludes the nested phases.

The one exception is the work that rank 0 does alone (global meshing, partitioning),
which cannot contain barriers: it is timed on rank 0, while the others wait.

"""

from __future__ import annotations

import argparse
import functools
import json
import resource
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import porepy as pp
from mpi4py import MPI
from petsc4py import PETSc
from porepy.applications.md_grids.model_geometries import (
    CubeDomainOrthogonalFractures,
)

import pp_solvers.parallel.linear_solver as linear_solver_module
import pp_solvers.parallel.model as model_module
import pp_solvers.porepy_integration as integration_module
from pp_solvers.parallel import DistributedModel, MPIIterativeLinearSolver
from pp_solvers.petsc_solvers import PetscKrylovSolver

comm = MPI.COMM_WORLD

# The fixed network: ten axis-aligned rectangles in the unit cube, given as
# (normal direction, position, (min, max) in the two other directions).
FRACTURES = [
    (0, 0.25, (0.10, 0.70), (0.10, 0.80)),
    (0, 0.45, (0.60, 0.95), (0.05, 0.50)),
    (0, 0.60, (0.30, 0.90), (0.20, 0.90)),
    (0, 0.80, (0.10, 0.60), (0.10, 0.60)),
    (1, 0.20, (0.50, 0.95), (0.20, 0.80)),
    (1, 0.40, (0.10, 0.70), (0.30, 0.90)),
    (1, 0.75, (0.35, 0.90), (0.10, 0.70)),
    (2, 0.35, (0.15, 0.85), (0.15, 0.85)),
    (2, 0.65, (0.10, 0.70), (0.12, 0.80)),
    (2, 0.85, (0.40, 0.90), (0.35, 0.90)),
]


def lattice_fractures(k: int) -> list:
    """``k**3`` small disjoint squares, one in each cell of a lattice, with the normal
    direction cycling. Used to study the cost of many (mostly empty) local grids."""
    h = 1.0 / k
    fractures = []
    for index in np.ndindex(k, k, k):
        normal = sum(index) % 3
        a, b = [i for i in range(3) if i != normal]
        first = ((index[a] + 0.2) * h, (index[a] + 0.8) * h)
        second = ((index[b] + 0.2) * h, (index[b] + 0.8) * h)
        fractures.append((normal, (index[normal] + 0.5) * h, first, second))
    return fractures


# --------------------------------------------------------------------- timing
total: dict[str, float] = defaultdict(float)
nested: dict[str, float] = defaultdict(float)
local: dict[str, float] = defaultdict(float)
calls: dict[str, int] = defaultdict(int)
stack: list[str] = []


@contextmanager
def phase(name: str):
    """Time a collective phase between two barriers."""
    comm.Barrier()
    start = time.perf_counter()
    stack.append(name)
    try:
        yield
    finally:
        stack.pop()
        local[name] += time.perf_counter() - start
        comm.Barrier()
        elapsed = time.perf_counter() - start
        total[name] += elapsed
        calls[name] += 1
        if stack:
            nested[stack[-1]] += elapsed


def timed(name: str, function):
    """Wrap a collective function in :func:`phase`."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with phase(name):
            return function(*args, **kwargs)

    return wrapper


def timed_alone(name: str, function):
    """Time a function without barriers, for work of a single rank."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            local[name] += time.perf_counter() - start

    return wrapper


# --------------------------------------------------------------------- model
class Flow(CubeDomainOrthogonalFractures, pp.SinglePhaseFlow):
    """Compressible single-phase flow with the fixed fracture network."""

    def set_fractures(self) -> None:
        k = self.params.get("lattice")
        fractures = []
        for normal, position, first, second in (
            lattice_fractures(k) if k else FRACTURES
        ):
            points = np.zeros((3, 4))
            a, b = [i for i in range(3) if i != normal]
            points[normal] = position
            points[a] = [first[0], first[1], first[1], first[0]]
            points[b] = [second[0], second[0], second[1], second[1]]
            fractures.append(pp.PlaneFracture(points * self.units.m**-1))
        self._fractures = fractures

    def set_wells(self) -> None:
        self._wells = []

    def ic_values_pressure(self, sd: pp.Grid) -> np.ndarray:
        x = sd.cell_centers
        return 1.0 + x[0] + 2.0 * x[1] ** 2

    def bc_values_pressure(self, bg: pp.BoundaryGrid) -> np.ndarray:
        x = bg.cell_centers
        return 3.0 + np.sin(4.0 * x[0]) + x[1]

    # No output in the benchmark (also on one rank, where it would be switched on).
    def initialize_data_saving(self) -> None:
        pass

    def save_data_time_step(self) -> None:
        pass


class GlobalMeshTimer:
    """Sits below DistributedModel in the MRO: times the meshing done by rank 0."""

    def set_geometry(self) -> None:
        timed_alone("global_mdg", super().set_geometry)()  # type: ignore[misc]


class ParallelFlow(DistributedModel, GlobalMeshTimer, Flow):
    pass


# ------------------------------------------------------------ instrumentation
def instrument() -> None:
    """Wrap the library functions that make up the phases."""
    model_module.partition_mdg = timed_alone("partition", model_module.partition_mdg)
    model_module.slice_mdg = timed_alone("slice", model_module.slice_mdg)
    DistributedModel.set_geometry = timed("geometry", DistributedModel.set_geometry)
    for name, method in [
        ("prepare", "prepare_simulation"),
        ("discretization", "discretize"),
        ("discretization", "set_nonlinear_discretizations"),
        ("update_fluxes", "update_derived_quantities"),
    ]:
        setattr(ParallelFlow, method, timed(name, getattr(ParallelFlow, method)))

    layout = linear_solver_module.DistributedLayout
    layout.build = timed("layout", layout.build)
    layout.matrix = timed("petsc_matrix", layout.matrix)
    layout.to_local = timed("ghost_update", layout.to_local)

    build_ksp = integration_module.initialize_petsc_ksp

    def build_and_set_up(*args, **kwargs):
        solver = build_ksp(*args, **kwargs)
        # PETSc would otherwise set up the preconditioner inside the first solve.
        solver.ksp.setUp()
        solver.ksp.setUpOnBlocks()
        return solver

    integration_module.initialize_petsc_ksp = timed("preconditioner", build_and_set_up)


    solve = PetscKrylovSolver.solve
    setup_event = PETSc.Log.Event("PCSetUp")

    def solve_and_watch_setup(self, b):
        before = setup_event.getPerfInfo()["time"]
        x = solve(self, b)
        # Setup work that PETSc still did lazily inside the solve (diagnostic).
        local["setup_inside_solve"] += setup_event.getPerfInfo()["time"] - before
        return x

    PetscKrylovSolver.solve = timed("ksp_solve", solve_and_watch_setup)


class CountingSolver(MPIIterativeLinearSolver):
    """Records the number of Krylov iterations."""

    iterations: list[int] = []

    def solve_linear_system(self, linear_system):
        x, status = super().solve_linear_system(linear_system)
        self.iterations.append(int(status.num_krylov_iters))
        return x, status


# ----------------------------------------------------------------------- main
def model_params(cell_size: float, dt: float, lattice: int | None = None) -> dict:
    return {
        "lattice": lattice,
        "grid_type": "simplex",
        "meshing_arguments": {"cell_size": cell_size},
        "material_constants": {"fluid": pp.FluidComponent(compressibility=0.2)},
        # constant_dt: a failed time step ends the run instead of being retried.
        "time_manager": pp.TimeManager([0, dt], dt_init=dt, constant_dt=True),
        "folder_name": "scaling_output",
    }


def run(model: pp.PorePyModel, solver) -> None:
    pp.ModelRunner(model, {"prepare_simulation": False}, nonlinear_solver=solver).run()


def warm_up() -> None:
    """Compile the numba kernels of MPFA, which would be timed as discretization."""
    sd = pp.CartGrid([3, 3, 3])
    sd.compute_geometry()
    data = pp.initialize_data(
        {},
        "flow",
        {
            "second_order_tensor": pp.SecondOrderTensor(np.ones(sd.num_cells)),
            "bc": pp.BoundaryCondition(sd),
        },
    )
    pp.Mpfa("flow").discretize(sd, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-size", type=float, required=True)
    parser.add_argument("--dt", type=float, default=0.01)
    # Replace the ten fractures by lattice**3 small ones.
    parser.add_argument("--lattice", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--check", action="store_true")
    # Write the global solution to an npz file, to compare runs (see compare.py).
    parser.add_argument("--save-state", default=None)
    args, _ = parser.parse_known_args()

    warm_up()
    PETSc.Log.begin()
    instrument()
    model = ParallelFlow(model_params(args.cell_size, args.dt, args.lattice))
    model.prepare_simulation()

    es = model.equation_system
    assemble = es.assemble

    def timed_assemble(*a, **kw):
        jacobian = kw.get("evaluate_jacobian", True)
        with phase("assembly_jacobian" if jacobian else "assembly_residual"):
            return assemble(*a, **kw)

    es.assemble = timed_assemble

    linear_solver = CountingSolver()
    solver = pp.solvers.NewtonSolver(
        {
            "nl_convergence_inc_atol": 1e-8,
            "nl_convergence_res_atol": 1e-8,
            "nl_max_iterations": 15,
        },
        linear_solver=linear_solver,
    )
    with phase("newton"):
        run(model, solver)

    # ------------------------------------------------------------- collect
    mdg = model.mdg
    grids = mdg.subdomains() + mdg.interfaces()
    owned = sum(int(mdg.comm.owned_cells(g).sum()) for g in grids)
    ghost = sum(g.num_cells for g in grids) - owned
    per_rank = comm.gather(
        {
            "local": dict(local),
            "owned": owned,
            "ghost": ghost,
            "empty": sum(g.num_cells == 0 for g in grids),
            # ru_maxrss is in kilobytes on Linux.
            "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        },
        root=0,
    )
    state = None
    if args.check or args.save_state:
        values = {}
        for var in es.variables:
            g = var.domain
            mine = mdg.comm.owned_cells(g)
            values[(var.name, grids.index(g))] = (
                g.cell_l2g[mine],
                es.get_variable_values([var], iterate_index=0)[mine],
                g.cell_centers[:, mine],
            )
        state = comm.gather(values, root=0)

    if comm.rank != 0:
        return
    names = sorted({k for r in per_rank for k in r["local"]})
    result = {
        "ranks": comm.size,
        "cell_size": args.cell_size,
        "num_grids": len(grids),
        "num_empty_grids": [r["empty"] for r in per_rank],
        "global_cells": int(sum(mdg.global_num_cells)),
        "cells_3d": int(mdg.global_num_cells[0]),
        "unknowns": int(linear_solver.layout.num_global),
        "newton_iterations": int(model.nonlinear_solver_statistics.num_iterations),
        "krylov_iterations": linear_solver.iterations,
        "total": dict(total),
        "self": {k: total[k] - nested[k] for k in total},
        "calls": dict(calls),
        "rank_max": {k: max(r["local"].get(k, 0) for r in per_rank) for k in names},
        "rank_min": {k: min(r["local"].get(k, 0) for r in per_rank) for k in names},
        "owned_cells": [r["owned"] for r in per_rank],
        "ghost_cells": [r["ghost"] for r in per_rank],
        "peak_gb": [r["peak_gb"] for r in per_rank],
    }
    print(json.dumps(result, indent=1, default=lambda o: o.item()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1, default=lambda o: o.item())

    if args.save_state:
        arrays = {}
        for name, grid in state[0]:
            size = mdg.global_num_cells[grid]
            solution = np.full(size, np.nan)
            centers = np.full((3, size), np.nan)
            for part in state:
                cells, data, cell_centers = part[(name, grid)]
                solution[cells] = data
                centers[:, cells] = cell_centers
            arrays[f"x:{name}:{grid}"] = solution
            arrays[f"c:{name}:{grid}"] = centers
        np.savez(args.save_state, **arrays)

    if args.check:
        serial = Flow(model_params(args.cell_size, args.dt, args.lattice))
        serial.prepare_simulation()
        run(
            serial,
            pp.solvers.NewtonSolver(
                {
                    "nl_convergence_inc_atol": 1e-8,
                    "nl_convergence_res_atol": 1e-8,
                    "nl_max_iterations": 15,
                },
                linear_solver=pp.solvers.LinearSolverDirect(),
            ),
        )
        grids = serial.mdg.subdomains() + serial.mdg.interfaces()
        worst = 0.0
        for var in serial.equation_system.variables:
            key = (var.name, grids.index(var.domain))
            reference = serial.equation_system.get_variable_values(
                [var], iterate_index=0
            )
            parallel = np.full(reference.size, np.nan)
            for part in state:
                cells, data, _ = part[key]
                parallel[cells] = data
            if reference.size:
                worst = max(worst, float(np.abs(parallel - reference).max()))
        print(f"max difference between parallel and serial: {worst:.2e}", flush=True)


if __name__ == "__main__":
    main()
