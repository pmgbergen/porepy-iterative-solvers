"""The MPI version of ``mdg.comm``, set on every local mdg."""

from __future__ import annotations

from typing import Literal

import numpy as np
import porepy as pp
from mpi4py import MPI

__all__ = ["MPICommunicator"]


class MPICommunicator(pp.Communicator):
    """Reductions over the ranks of ``MPI.COMM_WORLD``.

    It holds no MPI objects, so an mdg carrying it can still be copied and pickled.
    On a single rank it behaves as the serial base class.

    """

    @property
    def size(self) -> int:
        """Number of ranks."""
        return MPI.COMM_WORLD.size

    @property
    def rank(self) -> int:
        """This rank."""
        return MPI.COMM_WORLD.rank

    def owned_cells(self, grid: pp.Grid | pp.MortarGrid) -> np.ndarray:
        """Which cells of a local grid this rank owns.

        Parameters:
            grid: A subdomain or interface grid of the local mdg.

        Returns:
            Boolean array of ``shape=(num_cells,)``.

        """
        if self.size == 1:
            return super().owned_cells(grid)
        assert grid.cell_owner is not None, "The grid is not part of a local mdg."
        return grid.cell_owner == self.rank

    def _allreduce(self, value: float, op: Literal["sum", "max", "min"]) -> float:
        """Combine one number from every rank.

        Parameters:
            value: The number of this rank.
            op: How to combine.

        Returns:
            The same result on all ranks.

        """
        operations = {"sum": MPI.SUM, "max": MPI.MAX, "min": MPI.MIN}
        return MPI.COMM_WORLD.allreduce(value, op=operations[op])
