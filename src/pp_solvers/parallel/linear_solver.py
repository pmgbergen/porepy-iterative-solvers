"""MPI-parallel solution of PorePy linear systems assembled on local mdgs.

Each rank holds a local mixed-dimensional grid with owned and ghost cells and assembles
a square local system over all of them. Only the rows of owned cells are correct; they
form this rank's rows of the distributed PETSc matrix. The columns of ghost cells refer
to unknowns owned by other ranks.

Requirements on every subdomain and interface grid ``g`` of the local mdg (a rank holds
only the grids with cells on it):

- ``g.cell_l2g``: global index of each local cell within the global grid,
- ``g.cell_owner``: owning rank of each local cell,

and on the mdg ``mdg.global_num_cells``: the number of cells of each global grid, in
the order ``mdg.subdomains() + mdg.interfaces()``. The id of a grid is its position
among the global subdomains or among the global interfaces.

The solution returned to PorePy is the local one, ghost entries included, taken from
their owners. PorePy therefore keeps ghost unknowns up to date without further changes.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import porepy as pp
import scipy.sparse
from mpi4py import MPI
from petsc4py import PETSc

from pp_solvers.parallel.local_mdg import global_grid_index
from pp_solvers.block_linear_system import (
    LinearSystemIndexer,
    concatenate_dof_indices,
)
from pp_solvers.porepy_integration import (
    IterativeLinearSolver,
    IterativeLinearSolverFailure,
)
from pp_solvers.transformations import (
    LinearSystemTransformation,
    PorePyArrangementTransformation,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MPIIterativeLinearSolver",
    "DistributedLayout",
    "dof_keys",
]


def dof_keys(
    indexer, mdg: pp.MixedDimensionalGrid
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Describe every local degree of freedom of an equation or variable indexer.

    The PorePy indexers are local: they number the DoFs of the local grids and know
    nothing about ghosts. Global identity and ownership come from the grids.

    Parameters:
        indexer: Equation or variable indexer of the local linear system.
        mdg: The local mixed-dimensional grid.

    Returns:
        Names of the equations/variables (same order on all ranks), and per DoF: name
        index, grid index, global cell index, component and owning rank.

    """
    local_names = {item.name for item in indexer.indices}
    # Sorted union over the ranks, so that name indices mean the same everywhere.
    names = sorted(set().union(*MPI.COMM_WORLD.allgather(local_names)))

    size = indexer.size
    name, grid, cell, comp, owner = (np.zeros(size, dtype=np.int64) for _ in range(5))
    for item, dofs in indexer.indices.items():
        g = item.domain
        if g.num_cells == 0:
            continue
        assert g.cell_l2g is not None and g.cell_owner is not None
        k = dofs.size // g.num_cells  # Values per cell, stored cell by cell.
        local_cell = np.repeat(np.arange(g.num_cells), k)
        name[dofs] = names.index(item.name)
        grid[dofs] = global_grid_index(mdg, g)
        cell[dofs] = g.cell_l2g[local_cell]
        owner[dofs] = g.cell_owner[local_cell]
        comp[dofs] = np.tile(np.arange(k), g.num_cells)
    return names, name, grid, cell, comp, owner


class _DistributedIndexer(LinearSystemIndexer):
    """A LinearSystemIndexer whose indices are global indices of this rank's rows.

    Slicing out a submatrix (fieldsplit) numbers the submatrix rows consecutively over
    the ranks, as PETSc does: by rank, then by the order of the groups.

    """

    def __getitem__(self, key) -> "_DistributedIndexer":
        """Slice as the parent class does, but keep the distributed class."""
        sliced = super().__getitem__(key)
        sliced.__class__ = _DistributedIndexer
        return sliced

    def _make_permutation_after_slicing(self, key):
        """Indices of the submatrix, offset by what lower ranks hold (collective)."""
        dofs_row, dofs_col = super()._make_permutation_after_slicing(key)
        for dofs, groups in ((dofs_row, key[0]), (dofs_col, key[1])):
            n_local = sum(dofs[g].size for g in groups)
            start = MPI.COMM_WORLD.exscan(n_local) or 0
            for g in groups:
                dofs[g] = dofs[g] + start
        return dofs_row, dofs_col

    def _make_permutation_local(self, key):
        """Indices of the submatrix numbered from zero on every rank."""
        return super()._make_permutation_after_slicing(key)


@dataclass
class DistributedLayout:
    """Distribution of the (group-arranged) local system over the ranks.

    Position ``k`` of the arranged local system is row ``perm_rows[k]`` and column
    ``perm_cols[k]`` of the PorePy system: an equation and a variable of the same cell.

    """

    perm_rows: np.ndarray
    """Per position: row of the local PorePy system (equation ordering)."""
    perm_cols: np.ndarray
    """Per position: column of the local PorePy system (variable ordering)."""
    owned: np.ndarray
    """Per position: whether this rank owns it."""
    global_ids: np.ndarray
    """Per position (owned and ghost): row/column index in the global PETSc matrix."""
    num_owned: int
    """Number of unknowns owned by this rank."""
    num_global: int
    """Number of unknowns over all ranks."""
    indexer: _DistributedIndexer
    """Where the equation and variable groups are in this rank's rows (fieldsplit)."""

    @classmethod
    def build(
        cls,
        linear_system: pp.solvers.LinearSystem,
        mdg: pp.MixedDimensionalGrid,
        dof_manager,
    ) -> "DistributedLayout":
        """Number the unknowns globally (collective).

        Each rank owns a contiguous range of global indices, given to its owned
        unknowns in the order of the arranged local system. It is computed once: the
        set of unknowns must not change afterwards.

        Parameters:
            linear_system: An assembled local linear system.
            mdg: The local mixed-dimensional grid.
            dof_manager: Grouping of the equations and variables.

        Raises:
            ValueError: If equations and variables do not match cell by cell, or if
                the cell ownership is inconsistent.

        Returns:
            The layout.

        """
        comm = MPI.COMM_WORLD
        eq_dofs, var_dofs = dof_manager.eq_dofs(), dof_manager.var_dofs()
        perm_rows = concatenate_dof_indices(eq_dofs)
        perm_cols = concatenate_dof_indices(var_dofs)

        names, name, grid, cell, comp, owner = dof_keys(
            linear_system.variable_indexer, mdg
        )
        _, _, e_grid, e_cell, e_comp, _ = dof_keys(linear_system.equation_indexer, mdg)
        for rows, cols in ((e_grid, grid), (e_cell, cell), (e_comp, comp)):
            if not np.array_equal(rows[perm_rows], cols[perm_cols]):
                raise ValueError("Equations and variables are not paired cell by cell.")
        name, grid, cell, comp, owner = (
            a[perm_cols] for a in (name, grid, cell, comp, owner)
        )
        owned = owner == comm.rank
        num_owned = int(owned.sum())
        start = comm.exscan(num_owned) or 0
        num_global = comm.allreduce(num_owned)

        # A "natural" number of every unknown, known to every rank holding the cell:
        # blocks (variable, grid) one after another, cells in global grid order.
        shape = (len(names), len(mdg.global_num_cells))
        per_cell = np.zeros(shape, dtype=np.int64)
        np.maximum.at(per_cell, (name, grid), comp + 1)
        comm.Allreduce(MPI.IN_PLACE, per_cell, op=MPI.MAX)
        block_size = per_cell * np.asarray(mdg.global_num_cells)[None, :]
        block_start = np.cumsum(block_size.ravel()) - block_size.ravel()
        natural = (
            block_start.reshape(shape)[name, grid] + cell * per_cell[name, grid] + comp
        )
        if block_size.sum() != num_global:
            raise ValueError("Owned unknowns do not add up to the global system.")

        # Owners define the global ids; the others look them up (collective).
        global_ids = np.zeros(owned.size, dtype=PETSc.IntType)
        global_ids[owned] = start + np.arange(num_owned)
        ao = PETSc.AO().createMapping(
            natural[owned].astype(PETSc.IntType), global_ids[owned].copy(), comm=comm
        )
        global_ids = ao.app2petsc(natural.astype(PETSc.IntType).copy())
        ao.destroy()

        # Global ids of the owned rows of each group.
        offsets = np.cumsum([0] + [d.size for d in eq_dofs])
        group_ids = [
            global_ids[a:b][owned[a:b]].astype(np.int64)
            for a, b in zip(offsets[:-1], offsets[1:])
        ]
        indexer = _DistributedIndexer(
            dofs_row=group_ids,
            dofs_col=[d.copy() for d in group_ids],
            group_names_row=dof_manager.equation_names(),
            group_names_col=dof_manager.variable_names(),
        )
        return cls(
            perm_rows, perm_cols, owned, global_ids, num_owned, num_global, indexer
        )

    def matrix(self, local: scipy.sparse.csr_matrix) -> PETSc.Mat:
        """The distributed matrix, from the owned rows of every rank's local matrix.

        Ghost rows are dropped: their discretization stencils are cut off, and their
        owners have the complete ones. No values are communicated.

        Parameters:
            local: The local matrix in PorePy ordering.

        Returns:
            The MPIAIJ matrix.

        """
        rows = local[self.perm_rows[self.owned]][:, self.perm_cols].tocsr()
        mat = scipy.sparse.csr_matrix(
            (rows.data, self.global_ids[rows.indices], rows.indptr),
            shape=(self.num_owned, self.num_global),
        )
        mat.sort_indices()
        size = (self.num_owned, self.num_global)
        return PETSc.Mat().createAIJ(
            size=(size, size),
            csr=(
                mat.indptr.astype(PETSc.IntType),
                mat.indices.astype(PETSc.IntType),
                mat.data,
            ),
            comm=MPI.COMM_WORLD,
        )

    def to_local(self, owned_values: np.ndarray) -> np.ndarray:
        """Fill in the ghost values from their owners (collective).

        Parameters:
            owned_values: The part of a global vector owned by this rank.

        Returns:
            The local vector, ghosts included, in PorePy variable ordering.

        """
        x = PETSc.Vec().createWithArray(
            owned_values.copy(),
            size=(self.num_owned, self.num_global),
            comm=MPI.COMM_WORLD,
        )
        local = PETSc.Vec().createSeq(self.owned.size, comm=PETSc.COMM_SELF)
        wanted = PETSc.IS().createGeneral(self.global_ids, comm=PETSc.COMM_SELF)
        scatter = PETSc.Scatter().create(x, wanted, local, None)
        scatter.scatter(x, local)
        result = np.zeros(self.owned.size)
        result[self.perm_cols] = local.getArray()
        for obj in (scatter, wanted, local, x):
            obj.destroy()
        return result


@dataclass
class _DistributedSystem:
    """What initialize_petsc_ksp needs of a BlockLinearSystem."""

    petsc_mat: PETSc.Mat
    """The distributed matrix."""
    indexer: _DistributedIndexer
    """Location of the groups, for fieldsplit."""
    rhs: np.ndarray
    """Owned part of the right-hand side."""


class _Copy(LinearSystemTransformation):
    """The KSP solution is a view into a PETSc vector that is destroyed: copy it."""

    def transform_matrix_rhs(self, block_linear_system, dof_manager):
        """Nothing to do."""
        return block_linear_system

    def transform_solution(self, sol: np.ndarray) -> np.ndarray:
        """Return a copy of the solution."""
        return sol.copy()


class MPIIterativeLinearSolver(IterativeLinearSolver):
    """IterativeLinearSolver for a model living on a local (MPI) mdg.

    Linear system transformations (e.g. Schur complement reduction) are not supported.

    """

    supports_distributed: bool = True
    """Tells PorePy's NewtonSolver that this solver works on a partitioned grid."""

    def initialize_with_model(self, model: pp.PorePyModel) -> None:
        """Set up as the serial solver, without its permutation of the whole system.

        Parameters:
            model: A model on a local mdg.

        Raises:
            NotImplementedError: If the configuration has other transformations.

        """
        super().initialize_with_model(model)
        if any(
            not isinstance(t, PorePyArrangementTransformation)
            for t in self.transformations
        ):
            raise NotImplementedError("Transformations are not supported with MPI.")
        # The arrangement into groups is done by the layout instead.
        self.transformations = [_Copy()]
        self.layout: DistributedLayout | None = None

    def solve_linear_system(self, linear_system: pp.solvers.LinearSystem):
        """Solve the global system formed by all ranks' local systems (collective).

        Parameters:
            linear_system: The local linear system.

        Returns:
            The local solution, ghost entries included, and the solver status. The
            solution is NaN if the solver could not be applied.

        """
        assert linear_system.matrix is not None
        if self.dof_manager is None:
            self.dof_manager = self.construct_dof_manager(
                equation_indexer=linear_system.equation_indexer,
                variable_indexer=linear_system.variable_indexer,
            )
        if self.layout is None:
            self.layout = DistributedLayout.build(
                linear_system, self._model.mdg, self.dof_manager
            )
        layout = self.layout
        # Only owned rows are used.
        rhs = linear_system.rhs[layout.perm_rows[layout.owned]]
        nans = np.full(linear_system.rhs.size, np.nan)
        # All ranks must take the same branch.
        if MPI.COMM_WORLD.allreduce(not np.all(np.isfinite(rhs)), op=MPI.LOR):
            error_msg = "RHS contains NaN or Inf values"
            logger.warning(error_msg)
            return nans, IterativeLinearSolverFailure(
                reason=error_msg, solve_time=0.0, construct_time=0.0
            )

        system = _DistributedSystem(
            layout.matrix(linear_system.matrix), layout.indexer, rhs
        )
        if self.delete_matrices:
            linear_system.release_matrix_reference()
        x, status = self._solve_linear_system(system, self.solver_options)
        system.petsc_mat.destroy()
        if x.size != layout.num_owned:  # The solver could not be constructed.
            return nans, status
        return layout.to_local(x), status
