"""Cutting the global mdg into per-rank data, and building the local mdg from it.

Rank 0 calls :func:`slice_mdg` for every rank; the result contains only numpy and scipy
objects and is sent with MPI. The receiving rank calls :func:`build_local_mdg`.

Nothing is recomputed on the local grids. Geometry, face and node tags and fracture
normals are copied from the global grids, because recomputing them from the local
topology would give different results: a face at the edge of the local grid has one
cell, like a domain boundary face.

The grids of a local mdg carry the following additional attributes:

- ``cell_l2g``: index of each cell in the global grid (subdomains and interfaces),
- ``cell_owner``: owning rank of each cell (subdomains and interfaces),
- ``face_l2g``, ``node_l2g``: the same maps for faces and nodes (subdomains),
- face tag ``partition_faces``: faces whose other neighbor is not on this rank.

The mdg carries ``comm``, an MPI communicator, ``global_num_cells``, the number of
cells of every global grid, in the order ``mdg.subdomains() + mdg.interfaces()``, and
``global_num_subdomains``.

A rank holds only the grids that have cells on it, owned or ghost. The id of a local
grid is its position among the global subdomains or among the global interfaces, so
:func:`global_grid_index` gives its position in ``global_num_cells`` on all ranks. A
local interface has both of its neighbors, because :func:`local_md_cells` takes whole
coupling groups.

Local cells, faces and nodes keep their global relative order. Mortar grids rely on
this to tell the two sides of a fracture apart.

"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

import porepy as pp
from porepy.grids.mortar_grid import MortarSides

from pp_solvers.parallel.communicator import MPICommunicator
from pp_solvers.parallel.partition import MdPartition, local_md_cells

__all__ = ["slice_mdg", "build_local_mdg", "global_grid_index"]

_GEOMETRY = [
    "cell_centers",
    "cell_volumes",
    "face_centers",
    "face_normals",
    "face_areas",
]
"""Geometric fields of a grid that are copied to the local grid."""


def _renumber_rows(mat: sps.csc_matrix, rows: np.ndarray) -> sps.csc_matrix:
    """Remove the empty rows of a matrix.

    Parameters:
        mat: A csc matrix whose nonzeros are all in ``rows``.
        rows: Sorted indices of the rows to keep.

    Returns:
        The matrix with ``rows.size`` rows.

    """
    return sps.csc_matrix(
        (mat.data, np.searchsorted(rows, mat.indices), mat.indptr),
        shape=(rows.size, mat.shape[1]),
    )


def _slice_subdomain(
    sd: pp.Grid, index: int, cells: np.ndarray, owner: np.ndarray
) -> dict:
    """Data of a subdomain restricted to some cells.

    Parameters:
        sd: Global subdomain grid.
        index: Position of the subdomain among the global subdomains. It becomes the
            id of the local grid.
        cells: Sorted global indices of the local cells.
        owner: Owning rank of each of these cells.

    Returns:
        The data needed to build the local grid.

    """
    cell_faces = sd.cell_faces.tocsc()[:, cells]
    faces = np.unique(cell_faces.indices)
    face_nodes = sd.face_nodes.tocsc()[:, faces]
    nodes = np.unique(face_nodes.indices)
    cell_faces = _renumber_rows(cell_faces, faces)
    face_nodes = _renumber_rows(face_nodes, nodes)

    tags = {}
    for key, value in sd.tags.items():
        # Face tags and node tags are recognized by their names.
        if key.endswith("_faces") or key.startswith("face_"):
            tags[key] = np.asarray(value)[faces]
        elif key.endswith("_nodes") or key.startswith("node_"):
            tags[key] = np.asarray(value)[nodes]
        else:
            raise NotImplementedError(f"Cannot tell what the tag {key} refers to.")
    # A partition face has fewer neighbor cells here than in the global grid.
    num_global_neighbors = np.diff(abs(sd.cell_faces).tocsr().indptr)[faces]
    num_local_neighbors = np.diff(abs(cell_faces).tocsr().indptr)
    tags["partition_faces"] = num_local_neighbors < num_global_neighbors

    return {
        "id": index,
        "dim": sd.dim,
        "name": sd.name,
        "history": list(sd.history),
        "frac_num": sd.frac_num,
        "well_num": sd.well_num,
        "nodes": sd.nodes[:, nodes],
        "face_nodes": face_nodes,
        "cell_faces": cell_faces,
        "tags": tags,
        "cell_centers": sd.cell_centers[:, cells],
        "cell_volumes": sd.cell_volumes[cells],
        "face_centers": sd.face_centers[:, faces],
        "face_normals": sd.face_normals[:, faces],
        "face_areas": sd.face_areas[faces],
        "cell_l2g": cells,
        "face_l2g": faces,
        "node_l2g": nodes,
        "cell_owner": owner,
    }


def _slice_interface(
    mdg: pp.MixedDimensionalGrid,
    intf: pp.MortarGrid,
    index: int,
    cells: np.ndarray,
    owner: np.ndarray,
    subdomain_data: dict[int, dict],
) -> dict:
    """Data of an interface restricted to some mortar cells.

    Parameters:
        mdg: Global mixed-dimensional grid.
        intf: Global interface.
        index: Position of the interface among the global interfaces. It becomes the
            id of the local grid.
        cells: Sorted global indices of the local mortar cells.
        owner: Owning rank of each of these cells.
        subdomain_data: Output of :func:`_slice_subdomain` for the local subdomains,
            by their position among the global subdomains.

    Raises:
        ValueError: If the local mortar and subdomain cells do not fit together.

    Returns:
        The data needed to build the local mortar grid.

    """
    sd_primary, sd_secondary = mdg.interface_to_subdomain_pair(intf)
    subdomains = mdg.subdomains()
    primary, secondary = subdomains.index(sd_primary), subdomains.index(sd_secondary)
    if primary not in subdomain_data or secondary not in subdomain_data:
        raise ValueError("A local mortar grid needs both of its neighbor subdomains.")
    face_l2g = subdomain_data[primary]["face_l2g"]
    cell_l2g = subdomain_data[secondary]["cell_l2g"]

    # face_cells maps primary faces (columns) to secondary cells (rows).
    global_face_cells = mdg.interface_data(intf)["face_cells"]
    face_cells = global_face_cells.tocsr()[cell_l2g]
    local_face_cells = face_cells.tocsc()[:, face_l2g]
    if local_face_cells.nnz != face_cells.nnz or local_face_cells.nnz != cells.size:
        raise ValueError("Local mortar cells and local fracture cells do not match.")

    return {
        "id": index,
        "dim": intf.dim,
        "codim": intf.codim,
        "name": [s for s in intf.name if s != "mortar_grid"],
        "num_sides": intf.num_sides(),
        "primary": primary,
        "secondary": secondary,
        "face_cells": type(global_face_cells)(local_face_cells),
        "cell_l2g": cells,
        "cell_owner": owner,
    }


def slice_mdg(mdg: pp.MixedDimensionalGrid, part: MdPartition, rank: int) -> dict:
    """The part of the global mdg that one rank needs.

    Parameters:
        mdg: Global mixed-dimensional grid, as left by ``set_geometry()``.
        part: Its partition.
        rank: The receiving rank.

    Returns:
        A picklable description of the local mdg.

    """
    local = local_md_cells(part, rank)
    data: dict = {"subdomains": [], "interfaces": []}
    subdomain_data: dict[int, dict] = {}
    num_subdomains = len(mdg.subdomains())
    for i, g in enumerate(part.grids):
        md_range = slice(part.offsets[i], part.offsets[i + 1])
        cells = np.flatnonzero(local[md_range])
        if cells.size == 0:
            continue  # This rank does not hold the grid.
        owner = part.owner[md_range][cells]
        if isinstance(g, pp.MortarGrid):
            data["interfaces"].append(
                _slice_interface(
                    mdg, g, i - num_subdomains, cells, owner, subdomain_data
                )
            )
        else:
            sd_data = _slice_subdomain(g, i, cells, owner)
            # The local coordinate system of a fracture is given by one normal vector,
            # that of its first cell. Computed locally, it would be the first *local*
            # cell, which differs between the ranks.
            projection = mdg.subdomain_data(g).get("tangential_normal_projection")
            sd_data["fracture_normal"] = (
                None if projection is None else projection.normals[:, :1].copy()
            )
            data["subdomains"].append(sd_data)
            subdomain_data[i] = sd_data
    data["global_num_cells"] = [g.num_cells for g in part.grids]
    data["global_num_subdomains"] = num_subdomains
    return data


def global_grid_index(
    mdg: pp.MixedDimensionalGrid, grid: pp.Grid | pp.MortarGrid
) -> int:
    """Position of a local grid among the grids of the global mdg.

    Parameters:
        mdg: The local mixed-dimensional grid.
        grid: One of its subdomains or interfaces.

    Returns:
        The index into ``mdg.global_num_cells``, that is, into the global
        ``subdomains() + interfaces()``.

    """
    if isinstance(grid, pp.Grid):
        return grid.id
    return mdg.global_num_subdomains + grid.id


def build_local_mdg(data: dict) -> pp.MixedDimensionalGrid:
    """Build the local mdg of one rank.

    Parameters:
        data: Output of :func:`slice_mdg`.

    Returns:
        The local mixed-dimensional grid. Its grids are created in the global order,
        so subdomains and interfaces are sorted as in the global mdg.

    """
    subdomains: list[pp.Grid] = []
    by_index: dict[int, pp.Grid] = {}
    for p in data["subdomains"]:
        tags = {key: value.copy() for key, value in p["tags"].items()}
        sd: pp.Grid
        if p["dim"] == 0:
            sd = pp.PointGrid(
                p["cell_centers"],
                name=p["name"],
                id=p["id"],
                cell_l2g=p["cell_l2g"],
                cell_owner=p["cell_owner"],
            )
            sd.tags = tags
            sd._check_tags()
        else:
            # external_tags stops Grid from tagging partition faces as domain boundary.
            sd = pp.Grid(
                p["dim"],
                p["nodes"],
                p["face_nodes"],
                p["cell_faces"],
                p["name"],
                history=p["history"],
                external_tags=tags,
                id=p["id"],
                cell_l2g=p["cell_l2g"],
                cell_owner=p["cell_owner"],
                face_l2g=p["face_l2g"],
                node_l2g=p["node_l2g"],
            )
        # Set directly: compute_geometry() would undo moved cell centers.
        for key in _GEOMETRY + ["frac_num", "well_num"]:
            setattr(sd, key, p[key])
        subdomains.append(sd)
        by_index[p["id"]] = sd

    mdg = pp.MixedDimensionalGrid()
    mdg.add_subdomains(subdomains)

    for p in data["interfaces"]:
        sd_primary = by_index[p["primary"]]
        sd_secondary = by_index[p["secondary"]]
        sides = [MortarSides.LEFT_SIDE, MortarSides.RIGHT_SIDE][: p["num_sides"]]
        intf = pp.MortarGrid(
            p["dim"],
            {side: sd_secondary.copy() for side in sides},
            p["face_cells"],
            codim=p["codim"],
            name=p["name"],
            id=p["id"],
            cell_l2g=p["cell_l2g"],
            cell_owner=p["cell_owner"],
        )
        mdg.add_interface(intf, (sd_primary, sd_secondary), p["face_cells"])

    mdg.global_num_cells = list(data["global_num_cells"])
    mdg.global_num_subdomains = data["global_num_subdomains"]
    mdg.comm = MPICommunicator()

    # The remaining steps that meshing and set_geometry() do for a global mdg.
    mdg.set_boundary_grid_projections()
    for bg in mdg.boundaries():
        bg.compute_geometry()  # Copies face centers and areas of the parent grid.
    for sd, p in zip(subdomains, data["subdomains"]):
        if p["fracture_normal"] is not None:
            mdg.subdomain_data(sd)["tangential_normal_projection"] = (
                pp.TangentialNormalProjection(p["fracture_normal"])
            )
    return mdg
