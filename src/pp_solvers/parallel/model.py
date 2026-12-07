"""The model mixin that turns a PorePy model into a distributed one."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import porepy as pp
from mpi4py import MPI

from pp_solvers.parallel.local_mdg import build_local_mdg, slice_mdg
from pp_solvers.parallel.partition import partition_mdg

__all__ = ["DistributedModel"]


def _install_abort_on_error() -> None:
    """Make an uncaught exception on one rank end the whole run.

    Otherwise that rank exits alone, and the others wait for it forever in their next
    collective call. The usual traceback is printed first. Installed once.

    """
    previous = sys.excepthook
    if getattr(previous, "_aborts_mpi", False):
        return

    def hook(exception_type, exception, traceback) -> None:
        try:
            previous(exception_type, exception, traceback)
            sys.stderr.write(f"Uncaught exception on rank {MPI.COMM_WORLD.rank}.\n")
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            MPI.COMM_WORLD.Abort(1)

    hook._aborts_mpi = True  # type: ignore[attr-defined]
    sys.excepthook = hook


class DistributedModel:
    """Run a model on a partitioned grid, on all ranks of ``MPI.COMM_WORLD``.

    This class must come first among the bases of the model::

        class Model(DistributedModel, MyGeometry, pp.SinglePhaseFlow): ...

    On more than one rank, creating the model also makes uncaught exceptions abort the
    whole MPI run (through ``sys.excepthook``).

    Note:
        The geometry methods of the model run on rank 0 only, except ``set_domain``,
        ``set_fractures``, ``set_wells`` and ``set_well_network``, which run on all
        ranks. Attributes set elsewhere during ``set_geometry()`` are therefore missing
        on the other ranks.

        Everything that evaluates cell values (initial and boundary conditions,
        material laws) runs on the local grid and needs no change. Quantities that
        combine many cells (integrals, maxima) are obtained from ``self.mdg.comm``.

    """

    mdg: pp.MixedDimensionalGrid
    """The local mixed-dimensional grid, after :meth:`set_geometry`."""
    nd: int
    """Ambient dimension."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if MPI.COMM_WORLD.size > 1:
            _install_abort_on_error()
        super().__init__(*args, **kwargs)

    def set_geometry(self) -> None:
        """Mesh and partition on rank 0, then give every rank its local mdg."""
        comm = MPI.COMM_WORLD
        parts, error = None, None
        if comm.rank == 0:
            try:
                super().set_geometry()  # type: ignore[misc]
                partition = partition_mdg(self.mdg, comm.size)
                parts = [slice_mdg(self.mdg, partition, r) for r in range(comm.size)]
            except Exception as e:
                error = e
        # Without this, the other ranks would wait forever if rank 0 failed.
        if comm.bcast(error is not None, root=0):
            raise error or RuntimeError("Building the grid failed on rank 0.")
        if comm.rank != 0:
            # Cheap and mesh-free; needed e.g. to locate the domain boundary sides.
            self.set_domain()  # type: ignore[attr-defined]
            self.set_fractures()  # type: ignore[attr-defined]
            self.create_fracture_network()  # type: ignore[attr-defined]
            self.set_wells()  # type: ignore[attr-defined]
            self.set_well_network()  # type: ignore[attr-defined]

        # This replaces the global mdg on rank 0.
        self.mdg = build_local_mdg(comm.scatter(parts, root=0))
        self.nd = self.mdg.dim_max()

    def after_nonlinear_iteration(self, *args: Any, **kwargs: Any) -> None:
        """Update the state; if this fails on one rank, fail on all ranks.

        NewtonSolver catches these errors and retries with a smaller time step. A rank
        that does not see the error would carry on alone and the run would hang.

        Parameters:
            *args: Passed to the model's ``after_nonlinear_iteration``.
            **kwargs: Passed to the model's ``after_nonlinear_iteration``.

        Raises:
            ValueError: If the update failed on another rank.

        """
        error = None
        try:
            super().after_nonlinear_iteration(*args, **kwargs)  # type: ignore[misc]
        except (ValueError, np.linalg.LinAlgError, SystemError) as e:
            error = e
        if self.mdg.comm.any(error is not None):
            raise error or ValueError("The state update failed on another rank.")
