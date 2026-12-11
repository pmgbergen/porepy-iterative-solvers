"""MPI-parallel simulations with PorePy.

The design is overlapping domain decomposition:

1. Rank 0 builds the global mixed-dimensional grid, partitions its cells, and sends
   each rank its part. The global grid is then discarded.
2. Each rank holds a *local* mdg with the cells it owns and one layer of ghost cells
   (cells sharing a grid node with an owned cell, as needed by MPFA/MPSA). Grids
   without a local cell are not part of the local mdg. All preparation,
   discretization and assembly run on the local mdg without communication.
3. In the assembled local system, only the rows of owned cells are correct. The
   parallel linear solver takes those rows to form the global matrix, and returns
   increments with the ghost values taken from their owners.
4. Everything else that concerns the whole domain goes through ``mdg.comm``
   (``porepy.Communicator``), here :class:`MPICommunicator`. PorePy's NewtonSolver,
   metrics and criteria use it, so they are used unchanged.

Usage: put :class:`DistributedModel` first among the bases of a model, and give
PorePy's NewtonSolver an :class:`MPIIterativeLinearSolver`. See
``examples/mpi_flow.py``.

User code that reduces over cells (a maximum, an integral, a decision taken from the
solution) must use ``model.mdg.comm``, or the ranks disagree and the run may hang.

Supported: single-phase flow with non-differentiable MPFA in domains with fractures.
Not supported: wells, differentiable flux discretizations, output and restart, line
search, Anderson acceleration and the sequential solver.

This subpackage requires ``mpi4py`` and ``pymetis``.

"""

from pp_solvers.parallel.communicator import MPICommunicator
from pp_solvers.parallel.linear_solver import MPIIterativeLinearSolver
from pp_solvers.parallel.local_mdg import (
    build_local_mdg,
    global_grid_index,
    slice_mdg,
)
from pp_solvers.parallel.model import DistributedModel
from pp_solvers.parallel.partition import partition_mdg

__all__ = [
    "DistributedModel",
    "MPICommunicator",
    "MPIIterativeLinearSolver",
    "partition_mdg",
    "slice_mdg",
    "build_local_mdg",
    "global_grid_index",
]
