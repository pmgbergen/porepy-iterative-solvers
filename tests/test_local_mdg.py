"""Tests of the partitioned (local) mixed-dimensional grids.

They run in a single process: the local mdgs of all ranks are built one by one and
compared with the global mdg. The communication itself is exercised by running
``examples/mpi_flow.py --check`` under ``mpiexec``.

"""

import numpy as np
import pytest

import porepy as pp
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)

pytest.importorskip("pymetis")
pytest.importorskip("mpi4py")

from pp_solvers.parallel import (  # noqa: E402
    build_local_mdg,
    global_grid_index,
    partition_mdg,
    slice_mdg,
)


class _Flow(SquareDomainOrthogonalFractures, pp.SinglePhaseFlow):
    """Flow with two fractures; optionally on a given local mdg."""

    local_mdg = None

    def set_geometry(self) -> None:
        super().set_geometry()
        if self.local_mdg is not None:
            self.mdg = self.local_mdg

    def initialize_data_saving(self) -> None:
        pass

    def save_data_time_step(self) -> None:
        pass


def _model(local_mdg=None) -> _Flow:
    model = _Flow(
        {
            "fracture_indices": [0, 1],
            "grid_type": "simplex",
            "meshing_arguments": {"cell_size": 0.1},
        }
    )
    model.local_mdg = local_mdg
    model.prepare_simulation()
    return model


# Six parts of this small grid leave some ranks without cells of some grids.
@pytest.mark.parametrize("num_parts", [1, 3, 6])
def test_owned_rows_match_global(num_parts: int):
    """Every cell has one owner, and the rows of owned cells of the flux
    discretization are those of the global grid."""
    reference = _model()
    mdg = reference.mdg
    partition = partition_mdg(mdg, num_parts)
    num_owners = [np.zeros(g.num_cells, dtype=int) for g in partition.grids]

    for rank in range(num_parts):
        local_mdg = build_local_mdg(slice_mdg(mdg, partition, rank))
        model = _model(local_mdg)
        grids = local_mdg.subdomains() + local_mdg.interfaces()
        for g in grids:
            assert g.num_cells > 0
            num_owners[global_grid_index(local_mdg, g)][
                g.cell_l2g[g.cell_owner == rank]
            ] += 1

        for sd in local_mdg.subdomains():
            global_sd = mdg.subdomains()[sd.id]
            if sd.dim == 0:
                continue
            owned_faces = np.flatnonzero(
                abs(sd.cell_faces) @ (sd.cell_owner == rank).astype(int)
            )
            local = model.mdg.subdomain_data(sd)[pp.DISCRETIZATION_MATRICES]
            ref = mdg.subdomain_data(global_sd)[pp.DISCRETIZATION_MATRICES]
            keyword = model.darcy_keyword
            flux = local[keyword]["flux"].tocsr()[owned_faces].toarray()
            expected = ref[keyword]["flux"].tocsr()[sd.face_l2g[owned_faces]]
            np.testing.assert_allclose(
                flux, expected[:, sd.cell_l2g].toarray(), atol=1e-10
            )
            # The global row has no entries outside the local cells.
            assert np.isclose(abs(flux).sum(), abs(expected).sum())

    for owners in num_owners:
        assert np.all(owners == 1)


@pytest.mark.parametrize("num_parts", [1, 3])
def test_local_grids_have_global_ids(num_parts: int):
    """Ids are the positions among the global subdomains and the global interfaces."""
    mdg = _model().mdg
    partition = partition_mdg(mdg, num_parts)
    for rank in range(num_parts):
        local_mdg = build_local_mdg(slice_mdg(mdg, partition, rank))
        ids = [sd.id for sd in local_mdg.subdomains()]
        assert ids == sorted(ids)
        for sd in local_mdg.subdomains():
            assert sd.dim == mdg.subdomains()[sd.id].dim
        for intf in local_mdg.interfaces():
            assert intf.dim == mdg.interfaces()[intf.id].dim
            pair = mdg.interface_to_subdomain_pair(mdg.interfaces()[intf.id])
            for sd in pair:
                assert mdg.subdomains().index(sd) in ids
