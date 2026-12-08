# MPI scaling of single-phase flow, 3d, ten fractures

One time step of compressible flow (6 Newton iterations, no failed steps), MPFA,
GMRES with a Schur fieldsplit (ILU on interfaces, BoomerAMG on pressure), the default
of the linear solver, untuned. One machine: 8 virtual cores (AMD EPYC), 31 GB RAM, no
swap, about 24 GB available; one thread per rank, ranks not pinned (not permitted in
the container). Best of two repetitions. Raw data in `runs/`, tables below are made
by `../report.py`.

Phases are timed between MPI barriers (time of the slowest rank). "Newton loop" is
the total and contains assembly, flux update, PETSc matrix, preconditioner and KSP.
No preconditioner setup was found inside the KSP solve (PETSc event log).

## Findings

- **Same results**: on the 401k-cell mesh, the solutions on 2, 4 and 8 ranks match the
  1-rank one to round-off (relative difference below 1e-15 in pressure and 6e-15 in
  interface flux; identical meshes). Checked with `--save-state` and `../compare.py`.
- **Strong scaling** (401k cells): the Newton loop speeds up 6.3x on 8 ranks, the
  whole run 4.6x. Discretization reaches 6.5x, close to the 8 / 1.22 = 6.6 that 22%
  ghost cells allow. The KSP solve, which has no ghost rows, reaches 7.6x.
- **Serial part**: meshing on rank 0 (10 s) plus partitioning and distribution
  (3 s) are a third of the 8-rank run.
- **Weak scaling** (about 50k cells per rank): the Newton loop keeps 59% efficiency.
  The mesh series is not self-similar: the share of 3d cells grows from 75% to 87%.
  With ghosts, the busiest of 8 ranks has about 1.44 times the 3d cells of the 1-rank
  case, which alone limits efficiency to about 70%. The rest is not explained here.
  Eight independent serial runs side by side were as fast as one, so CPU contention
  at 50k cells per process is not the reason.
- **Linear solver**: Krylov iterations per solve grow from 13.7 to 15.7.
- **Memory**: peak 18 GB on 1 rank; the peaks of 8 ranks sum to 25 GB (they do not
  occur at the same time). Available memory fell to 3-4 GB in the 8-rank runs. One of
  the two 8-rank repetitions was much slower in discretization (12.5 s against 5.4 s)
  and preconditioner setup (8.6 s against 4.3 s); memory pressure is a likely but
  untested cause.

![scaling](scaling.png)

## Strong scaling

| ranks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| md cells | 400,768 | 400,768 | 400,768 | 400,768 |
| cells per rank (owned) | 400,768 | 200,384 | 100,192 | 50,096 |
| ghost cells / owned | 0% | 7% | 14% | 22% |
| Newton iterations | 6 | 6 | 6 | 6 |
| Krylov iterations per solve | 15.3 | 15.5 | 15.5 | 15.7 |
| peak memory, sum over ranks (GB) | 18.2 | 19.7 | 21.8 | 24.6 |
| peak memory, largest rank (GB) | 18.2 | 10.0 | 5.6 | 3.3 |
| spread between repetitions | 5% | 2% | 4% | 36% |

| seconds | 1 ranks | 2 ranks | 4 ranks | 8 ranks | speedup at 8 |
|---|---|---|---|---|---|
| global mdg (rank 0 only) | 10.5 | 10.4 | 10.4 | 10.2 | 1.0x |
| partition + distribute | 2.0 | 2.2 | 2.5 | 2.8 | 0.7x |
| prepare (no discretization) | 12.2 | 6.9 | 2.7 | 1.7 | 7.3x |
| discretization | 35.4 | 20.1 | 9.8 | 5.4 | 6.5x |
| assembly | 30.8 | 17.9 | 9.4 | 5.2 | 5.9x |
| flux update, upwinding | 7.8 | 4.8 | 2.8 | 1.7 | 4.5x |
| PETSc matrix + ghosts | 5.4 | 2.9 | 1.3 | 0.7 | 7.7x |
| preconditioner setup | 23.5 | 14.5 | 7.6 | 4.3 | 5.4x |
| KSP solve | 49.6 | 27.9 | 13.4 | 6.6 | 7.6x |
| Newton loop (total) | 118.2 | 68.7 | 34.8 | 18.8 | 6.3x |
| whole run | 178.2 | 108.3 | 60.2 | 38.9 | 4.6x |

| slowest / fastest rank | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| discretization | 1.00 | 1.07 | 1.04 | 1.13 |
| Jacobian assembly | 1.00 | 1.05 | 1.19 | 1.14 |
| flux update | 1.00 | 1.06 | 1.12 | 1.12 |

## Weak scaling

| ranks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| md cells | 49,993 | 103,961 | 199,033 | 400,768 |
| cells per rank (owned) | 49,993 | 51,980 | 49,758 | 50,096 |
| ghost cells / owned | 0% | 11% | 16% | 22% |
| Newton iterations | 6 | 6 | 6 | 6 |
| Krylov iterations per solve | 13.7 | 13.8 | 14.7 | 15.7 |
| peak memory, sum over ranks (GB) | 2.3 | 5.4 | 11.3 | 24.6 |
| peak memory, largest rank (GB) | 2.3 | 2.7 | 3.0 | 3.3 |
| spread between repetitions | 4% | 4% | 0% | 36% |

| seconds | 1 ranks | 2 ranks | 4 ranks | 8 ranks | efficiency at 8 |
|---|---|---|---|---|---|
| global mdg (rank 0 only) | 4.2 | 3.2 | 5.3 | 10.2 | 41% |
| partition + distribute | 0.3 | 0.6 | 1.4 | 2.8 | 11% |
| prepare (no discretization) | 1.4 | 1.6 | 1.6 | 1.7 | 87% |
| discretization | 3.4 | 4.2 | 5.2 | 5.4 | 62% |
| assembly | 2.8 | 3.7 | 5.0 | 5.2 | 53% |
| flux update, upwinding | 1.1 | 1.4 | 1.6 | 1.7 | 66% |
| PETSc matrix + ghosts | 0.5 | 0.6 | 0.6 | 0.7 | 71% |
| preconditioner setup | 2.6 | 3.3 | 3.6 | 4.3 | 59% |
| KSP solve | 4.0 | 4.3 | 5.7 | 6.6 | 61% |
| Newton loop (total) | 11.1 | 13.5 | 16.7 | 18.8 | 59% |
| whole run | 20.4 | 23.1 | 30.1 | 38.9 | 53% |

| slowest / fastest rank | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| discretization | 1.00 | 1.07 | 1.25 | 1.13 |
| Jacobian assembly | 1.00 | 1.08 | 1.35 | 1.14 |
| flux update | 1.00 | 1.04 | 1.23 | 1.12 |

## Cost of empty grids (many small fractures)

Every rank holds every grid, also those without local cells. Measured with
`../empty_grids.py`: `k**3` disjoint small fractures, 8 partitions, each timed alone,
with all grids and with the empty ones removed (slowest partition).

| fractures (grids) | cells | prepare + discretization, all grids | without empty | due to empty |
|---|---|---|---|---|
| 27 (55) | 38k | 0.77 s | 0.64 s | 17% |
| 125 (251) | 72k | 3.8 s | 1.5 s | 61% |
| 216 (433) | 103k | 13.3 s | 2.5 s | 81% |
| 343 (687) | 150k | 30.0 s | 4.3 s | 86% |
| 216 (433), finer | 291k | 23.3 s | 5.0 s | 78% |

Flux update and assembly lose 34-69% to empty grids, but are below 0.6 s each.
In real 8-rank runs with 216 fractures, preparation with discretization (without
meshing and distribution) took 14 s (103k cells) and 36 s (291k cells).

Most of the cost is in the mortar projections (`grid_operators._construct_projection`):
for every interface it builds sparse matrices as large as *all* faces, so the cost is
(number of interfaces) x (number of faces), also for empty interfaces. Skipping empty
interfaces there (tried as a temporary patch, 216 fractures, partition 0; assembled
system unchanged) reduces prepare + discretization from 11.6 s to 4.7 s, against 2.2 s
without empty grids.
