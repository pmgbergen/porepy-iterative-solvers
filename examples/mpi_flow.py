"""Compressible single-phase flow in a fractured square, in parallel.

Needs PorePy and ``pp_solvers`` (both branch ``mpi-flow``), ``mpi4py``,
``petsc4py`` and ``pymetis``. The ``mpiexec`` must belong to the MPI library
``mpi4py`` was built with. Run with e.g.::

    OMP_NUM_THREADS=1 mpiexec -n 4 python mpi_flow.py --cell-size 0.02 --check --plot

``--check`` also runs the problem serially on rank 0 and compares the final state.
``--plot`` saves a figure of the pressure and of the partition.

The things to play with are the class :class:`Flow` (geometry, initial and boundary
values, material data go there, as in any PorePy model) and :func:`model_params`.

"""

from __future__ import annotations

import argparse
import time

import numpy as np
from mpi4py import MPI

import porepy as pp
from porepy.applications.md_grids import fracture_sets
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)

from pp_solvers.parallel import (
    DistributedModel,
    MPIIterativeLinearSolver,
    global_grid_index,
)


class Flow(SquareDomainOrthogonalFractures, pp.SinglePhaseFlow):
    """Unit square with two crossing fractures; the model without anything parallel."""

    history: list[tuple[float, float, int]]
    """(time, time step, Newton iterations) of every converged time step."""

    def set_fractures(self) -> None:
        """Two orthogonal fractures with the extent given in the parameters."""
        extent = np.array(self.params["fracture_extent"])
        self._fractures = fracture_sets.orthogonal_fractures_2d(
            self.domain_size, [extent, extent]
        )

    def set_wells(self) -> None:
        """No wells (they are not supported in parallel)."""
        self._wells = []

    def ic_values_pressure(self, sd: pp.Grid) -> np.ndarray:
        """Initial pressure."""
        x = sd.cell_centers
        return 1.0 + x[0] + 2.0 * x[1] ** 2

    def bc_values_pressure(self, bg: pp.BoundaryGrid) -> np.ndarray:
        """Dirichlet pressure on the domain boundary."""
        x = bg.cell_centers
        return 3.0 + np.sin(4.0 * x[0]) + x[1]

    def after_time_step_convergence(self) -> None:
        """Record the time step, and print it on rank 0."""
        super().after_time_step_convergence()
        step = (
            float(self.time_manager.time),
            float(self.time_manager.dt),
            self.nonlinear_solver_statistics.num_iterations,
        )
        self.history.append(step)
        if MPI.COMM_WORLD.rank == 0:
            print(f"  t = {step[0]:.4f}  Newton iterations: {step[2]}", flush=True)


class ParallelFlow(DistributedModel, Flow):
    """The parallel model: the only change is the mixin."""


def model_params(args: argparse.Namespace) -> dict:
    """Model parameters. A new time manager is created on every call.

    Parameters:
        args: Command line arguments.

    Returns:
        The parameter dictionary.

    """
    return {
        "grid_type": "simplex",
        "meshing_arguments": {"cell_size": args.cell_size},
        "fracture_extent": (0.0, 1.0) if args.fractures == "full" else (0.2, 0.8),
        "material_constants": {
            "fluid": pp.FluidComponent(compressibility=args.compressibility)
        },
        "time_manager": pp.TimeManager(schedule=[0, args.end_time], dt_init=args.dt),
        "times_to_export": [],
        "folder_name": "mpi_flow_output",
    }


def solver_params(args: argparse.Namespace) -> dict:
    """Parameters of the nonlinear solver, parallel and serial.

    Parameters:
        args: Command line arguments.

    Returns:
        The parameter dictionary.

    """
    return {
        "nl_convergence_inc_atol": 1e-10,
        "nl_convergence_res_atol": 1e-10,
        "nl_max_iterations": args.max_iterations,
    }


def run(model: Flow, solver: pp.solvers.NewtonSolver) -> float:
    """Run a prepared model through all time steps.

    Parameters:
        model: A model on which ``prepare_simulation()`` has been called.
        solver: The nonlinear solver.

    Returns:
        Wall-clock time of the time loop in seconds.

    """
    model.history = []
    start = time.time()
    pp.ModelRunner(model, {"prepare_simulation": False}, nonlinear_solver=solver).run()
    return time.time() - start


def gather_state(model: Flow) -> dict | None:
    """Collect the owned values of all variables on rank 0.

    This is also how to get at a global quantity from a distributed model: take the
    owned cells of each rank, then reduce or gather.

    Parameters:
        model: The distributed model.

    Returns:
        On rank 0, ``{(variable name, grid index): global values}``. Else None.

    """
    comm, mdg = MPI.COMM_WORLD, model.mdg
    local = {}
    for var in model.equation_system.variables:
        g = var.domain
        owned = g.cell_owner == comm.rank
        values = model.equation_system.get_variable_values([var], iterate_index=0)
        local[(var.name, global_grid_index(mdg, g))] = (
            g.cell_l2g[owned],
            values[owned],
        )
    gathered = comm.gather(local, root=0)
    if gathered is None:
        return None
    state = {}
    for key in set().union(*gathered):
        values = np.full(mdg.global_num_cells[key[1]], np.nan)
        for part in gathered:
            if key in part:
                cells, part_values = part[key]
                values[cells] = part_values
        state[key] = values
    return state


def compare_with_serial(args: argparse.Namespace, state: dict) -> None:
    """Run the serial model with a direct solver and compare the final states.

    Parameters:
        args: Command line arguments.
        state: Output of :func:`gather_state`.

    """
    print("serial reference:", flush=True)
    model = Flow(model_params(args))
    model.prepare_simulation()
    solver = pp.solvers.NewtonSolver(
        solver_params(args),
        linear_solver=pp.solvers.LinearSolverDirect(backend="scipy_sparse"),
    )
    # The recording method prints on rank 0, which is where we are.
    elapsed = run(model, solver)
    grids = model.mdg.subdomains() + model.mdg.interfaces()
    difference = max(
        np.abs(
            model.equation_system.get_variable_values([var], iterate_index=0)
            - state[(var.name, grids.index(var.domain))]
        ).max()
        for var in model.equation_system.variables
    )
    print(f"serial time loop: {elapsed:.2f} s")
    print(f"max difference between parallel and serial: {difference:.2e}")


def plot(model: Flow, filename: str) -> None:
    """Save a figure of the matrix pressure and partition (collective).

    Parameters:
        model: The distributed model.
        filename: Name of the png file, written by rank 0.

    """
    comm = MPI.COMM_WORLD
    sd = model.mdg.subdomains(dim=2)[0]
    pressure = model.equation_system.evaluate(model.pressure([sd]))
    owned = sd.cell_owner == comm.rank
    corners = sd.cell_nodes().tocsc().indices.reshape(-1, 3)
    triangles = sd.nodes[:2, corners[owned]].transpose(1, 2, 0)
    gathered = comm.gather((triangles, pressure[owned]), root=0)
    if gathered is None:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    all_triangles = np.concatenate([t for t, _ in gathered])
    values = np.concatenate([p for _, p in gathered])
    ranks = np.concatenate([np.full(p.size, r) for r, (_, p) in enumerate(gathered)])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, title, cmap in (
        (axes[0], values, "pressure", "viridis"),
        (axes[1], ranks, "owner rank", plt.get_cmap("tab20", len(gathered))),
    ):
        collection = PolyCollection(all_triangles, array=data, cmap=cmap)
        if title == "owner rank":
            collection.set_clim(-0.5, len(gathered) - 0.5)
        ax.add_collection(collection)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=title)
        fig.colorbar(collection, ax=ax, shrink=0.8)
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"saved {filename}")


def main() -> None:
    """Parse the command line and run."""
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cell-size", type=float, default=0.05)
    parser.add_argument("--fractures", choices=["interior", "full"], default="full")
    parser.add_argument("--compressibility", type=float, default=0.2)
    parser.add_argument("--end-time", type=float, default=0.05)
    parser.add_argument("--dt", type=float, default=0.01, help="initial time step")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--check", action="store_true", help="compare with serial")
    parser.add_argument("--plot", action="store_true")
    # Unknown arguments are left to PETSc, which reads the command line itself.
    args, _ = parser.parse_known_args()

    model = ParallelFlow(model_params(args))
    model.prepare_simulation()
    # Linear solver options can be passed as a dictionary, for example
    # MPIIterativeLinearSolver({"gmres": {"ksp_monitor": None}}).
    linear_solver = MPIIterativeLinearSolver()
    # PorePy's own Newton solver, with the same settings as the serial reference.
    solver = pp.solvers.NewtonSolver(solver_params(args), linear_solver=linear_solver)

    sd_cells = [
        (int(np.sum(g.cell_owner == comm.rank)), g.num_cells)
        for g in model.mdg.subdomains() + model.mdg.interfaces()
    ]
    counts = comm.gather(tuple(np.sum(sd_cells, axis=0).tolist()), root=0)
    if comm.rank == 0:
        for rank, (owned, total) in enumerate(counts):
            print(f"rank {rank}: {owned} owned cells, {total - owned} ghost cells")
        print(f"parallel run on {comm.size} ranks:", flush=True)

    elapsed = run(model, solver)
    if comm.rank == 0:
        print(
            f"parallel time loop: {elapsed:.2f} s, "
            f"{linear_solver.layout.num_global} unknowns",
            flush=True,
        )

    if args.plot:
        plot(model, "mpi_flow.png")
    if args.check:
        state = gather_state(model)
        if comm.rank == 0:
            compare_with_serial(args, state)


if __name__ == "__main__":
    main()
