"""What do the empty grids of a local mdg cost?

Usage: ``python empty_grids.py LATTICE CELL_SIZE [NUM_PARTS] [--out file.json]``,
without ``mpiexec``.

The global mdg is partitioned as for ``NUM_PARTS`` ranks. For each part, the work a
rank does on its own (preparation with discretization, and the parts of one Newton
iteration) is timed twice: on the local mdg as used in parallel, which holds every
grid of the global one, and on the same mdg with the grids without cells removed. No
communication is involved, so this runs in one process, one part after another.

"""

from __future__ import annotations

import argparse
import json
import time

import porepy as pp
from run_case import Flow, model_params, warm_up

from pp_solvers.parallel import build_local_mdg, partition_mdg, slice_mdg


class OnGivenMdg(Flow):
    """The model on an existing mdg."""

    def __init__(self, params: dict, mdg: pp.MixedDimensionalGrid) -> None:
        super().__init__(params)
        self.given_mdg = mdg

    def set_geometry(self) -> None:
        self.set_domain()
        self.set_fractures()
        self.create_fracture_network()
        self.set_wells()
        self.set_well_network()
        self.mdg, self.nd = self.given_mdg, 3


def measure(params: dict, mdg: pp.MixedDimensionalGrid) -> dict:
    model = OnGivenMdg(params, mdg)
    seconds = {}

    def timed(name, function, *args, **kwargs):
        start = time.perf_counter()
        function(*args, **kwargs)
        seconds[name] = time.perf_counter() - start

    timed("prepare + discretization", model.prepare_simulation)
    model.before_nonlinear_loop()
    es = model.equation_system
    timed("flux update", model.update_derived_quantities)
    timed("Jacobian assembly", es.assemble)
    timed("residual assembly", es.assemble, evaluate_jacobian=False)
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lattice", type=int)
    parser.add_argument("cell_size", type=float)
    parser.add_argument("num_parts", type=int, nargs="?", default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    warm_up()
    params = model_params(args.cell_size, 0.01, args.lattice)
    builder = Flow(params)
    builder.set_materials()
    builder.set_geometry()
    mdg = builder.mdg
    partition = partition_mdg(mdg, args.num_parts)
    all_grids = len(mdg.subdomains()) + len(mdg.interfaces())
    result = {
        "fractures": args.lattice**3,
        "grids": all_grids,
        "cells": sum(g.num_cells for g in mdg.subdomains() + mdg.interfaces()),
        "parts": [],
    }
    for rank in range(args.num_parts):
        data = slice_mdg(mdg, partition, rank)
        part: dict = {}
        for variant in ["all grids", "without empty"]:
            best: dict = {}
            for _ in range(2):  # The model changes the mdg: build it anew.
                local = build_local_mdg(data)
                if variant == "without empty":
                    for sd in [s for s in local.subdomains() if s.num_cells == 0]:
                        local.remove_subdomain(sd)
                grids = local.subdomains() + local.interfaces()
                part[f"grids, {variant}"] = len(grids)
                part["cells"] = sum(g.num_cells for g in grids)
                for name, value in measure(params, local).items():
                    best[name] = min(value, best.get(name, value))
            part[variant] = best
        result["parts"].append(part)
        print(f"part {rank} done", flush=True)

    print(
        f"{result['fractures']} fractures, {result['cells']} cells, "
        f"{all_grids} grids; of these empty on a part: "
        f"{[all_grids - p['grids, without empty'] for p in result['parts']]}"
    )
    for name in result["parts"][0]["all grids"]:
        # The slowest part is what the other ranks wait for.
        full = max(p["all grids"][name] for p in result["parts"])
        stripped = max(p["without empty"][name] for p in result["parts"])
        print(
            f"  {name:26s} all {full:7.2f} s   without empty {stripped:7.2f} s   "
            f"cost of empty grids {full - stripped:6.2f} s ({1 - stripped / full:.0%})"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1, default=int)


if __name__ == "__main__":
    main()
