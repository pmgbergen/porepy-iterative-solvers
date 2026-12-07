"""Partitioning of the cells of a mixed-dimensional grid with METIS.

The cells of all subdomains and mortar grids ("md cells") are numbered consecutively,
subdomains first, and form the vertices of a graph. A partition may cut *across* a
fracture, but never *along* it: a mortar cell, its primary-side cell and its secondary
cell must be on the same rank. These coupled cells are therefore merged into one graph
vertex before METIS is called. Through 0d intersections the merging is transitive.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymetis
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

import porepy as pp

logger = logging.getLogger(__name__)

__all__ = ["MdPartition", "partition_mdg", "local_md_cells"]


@dataclass
class MdPartition:
    """Partition of the md cells of a mixed-dimensional grid."""

    grids: list
    """Subdomains, then interfaces, in the order of the mdg."""
    offsets: np.ndarray
    """``shape=(len(grids) + 1,)``

    Start of the cells of each grid in the md cell numbering.

    """
    owner: np.ndarray
    """Owning rank of each md cell."""
    group: np.ndarray
    """Coupling group of each md cell. Cells of a group have the same owner, and a
    group is either entirely present on a rank or not at all."""
    node_adjacency: sps.csr_matrix
    """Which md cells share a grid node (within one subdomain). Defines the ghosts."""


def _symmetric(rows: list, cols: list, n: int) -> sps.csr_matrix:
    """Symmetric adjacency matrix of size ``n`` from lists of index arrays.

    Parameters:
        rows: Arrays of first vertices of the edges.
        cols: Arrays of second vertices of the edges.
        n: Number of vertices.

    Returns:
        A matrix with ones at ``(rows, cols)`` and ``(cols, rows)``.

    """
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=int)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=int)
    a = sps.csr_matrix((np.ones(2 * r.size), (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    a.data[:] = 1  # Duplicates were summed; this is an adjacency, not a count.
    return a


def _subdomain_adjacency(
    grids: list, offsets: np.ndarray, via_nodes: bool
) -> sps.csr_matrix:
    """Adjacency of md cells of the same subdomain.

    Parameters:
        grids: Subdomains and interfaces in md cell order.
        offsets: Start of the cells of each grid.
        via_nodes: Connect cells sharing a node if True, sharing a face otherwise.

    Returns:
        The adjacency matrix over all md cells.

    """
    rows, cols = [], []
    for i, sd in enumerate(grids):
        if not isinstance(sd, pp.Grid) or sd.dim == 0:
            continue  # Mortar grids and 0d grids have no internal connections.
        incidence = sd.cell_nodes() if via_nodes else abs(sd.cell_faces)
        a = (incidence.T @ incidence).tocoo()
        upper = a.row < a.col
        rows.append(a.row[upper] + offsets[i])
        cols.append(a.col[upper] + offsets[i])
    return _symmetric(rows, cols, offsets[-1])


def _coupling_adjacency(
    mdg: pp.MixedDimensionalGrid, grids: list, offsets: np.ndarray
) -> sps.csr_matrix:
    """Edges primary cell - mortar cell - secondary cell, for all interfaces.

    Parameters:
        mdg: The mixed-dimensional grid.
        grids: Subdomains and interfaces in md cell order.
        offsets: Start of the cells of each grid.

    Returns:
        The adjacency matrix over all md cells.

    """
    index = {g: i for i, g in enumerate(grids)}
    rows, cols = [], []
    for intf in mdg.interfaces():
        sd_primary, sd_secondary = mdg.interface_to_subdomain_pair(intf)
        to_primary = intf.primary_to_mortar_int() @ abs(sd_primary.cell_faces)
        to_primary = to_primary.tocsr()
        to_secondary = intf.secondary_to_mortar_int().tocsr()
        # Assumes matching mortar grids: one neighbor cell on each side.
        for mortar_to_cell in (to_primary, to_secondary):
            if not np.all(np.diff(mortar_to_cell.indptr) == 1):
                raise NotImplementedError("Only matching mortar grids are supported.")
        mortar = np.arange(intf.num_cells) + offsets[index[intf]]
        rows += [mortar, mortar]
        cols += [
            to_primary.indices + offsets[index[sd_primary]],
            to_secondary.indices + offsets[index[sd_secondary]],
        ]
    return _symmetric(rows, cols, offsets[-1])


def partition_mdg(mdg: pp.MixedDimensionalGrid, num_parts: int) -> MdPartition:
    """Partition the md cells of ``mdg`` into ``num_parts`` parts.

    METIS balances the number of md cells per part and minimizes the number of cut
    faces. Imbalance appears if a merged group of coupled cells is large compared to a
    part.

    Parameters:
        mdg: The global mixed-dimensional grid.
        num_parts: Number of parts, normally the number of MPI ranks.

    Raises:
        NotImplementedError: If the mdg has wells (interfaces of codimension 2).
        ValueError: If METIS leaves a part empty.

    Returns:
        The partition.

    """
    if any(intf.codim != 1 for intf in mdg.interfaces()):
        raise NotImplementedError("Wells are not supported in parallel.")
    grids = list(mdg.subdomains()) + list(mdg.interfaces())
    offsets = np.r_[0, np.cumsum([g.num_cells for g in grids])].astype(int)
    n = offsets[-1]

    face_adjacency = _subdomain_adjacency(grids, offsets, via_nodes=False)
    coupling = _coupling_adjacency(mdg, grids, offsets)
    num_groups, group = connected_components(coupling, directed=False)

    # The graph given to METIS: one vertex per group, weighted by its number of cells;
    # edge weights count the faces between two groups.
    to_group = sps.csr_matrix(
        (np.ones(n), (np.arange(n), group)), shape=(n, num_groups)
    )
    graph = (to_group.T @ face_adjacency @ to_group).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.sort_indices()
    weights = np.bincount(group, minlength=num_groups)
    if weights.max() > n / num_parts:
        logger.warning(
            f"A group of coupled cells has {weights.max()} cells, more than an ideal "
            f"part of {n / num_parts:.0f}. The partition will be unbalanced."
        )

    membership: Any
    if num_parts == 1:
        membership = [0] * num_groups
    else:
        _, membership = pymetis.part_graph(
            num_parts,
            adjacency=pymetis.CSRAdjacency(
                adj_starts=graph.indptr, adjacent=graph.indices
            ),
            vweights=weights.tolist(),
            eweights=graph.data.astype(int).tolist(),
        )
    owner = np.asarray(membership)[group]
    empty = sorted(set(range(num_parts)) - set(owner.tolist()))
    if empty:
        raise ValueError(f"METIS left parts {empty} empty. Use fewer ranks.")

    return MdPartition(
        grids,
        offsets,
        owner,
        group,
        _subdomain_adjacency(grids, offsets, via_nodes=True),
    )


def local_md_cells(part: MdPartition, rank: int) -> np.ndarray:
    """The md cells present on a rank: its own cells and one layer of ghost cells.

    A ghost cell shares a grid node with an owned cell. This completes the MPFA
    interaction regions of all faces of owned cells. The layer is extended to whole
    coupling groups, so that every local mortar cell has both of its neighbors.

    Parameters:
        part: Partition of the global mdg.
        rank: The rank.

    Returns:
        Boolean mask over the md cells.

    """
    local = part.owner == rank
    local = local | (part.node_adjacency @ local.astype(int) > 0)
    return np.isin(part.group, np.unique(part.group[local]))
