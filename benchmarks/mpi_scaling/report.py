"""Tables and figures of the scaling study.

Usage: ``python report.py OUTPUT_DIR_OF_run_study.sh REPORT_DIR``. Of repeated runs of
a case, the one with the smallest total time is used; the spread of the totals is
reported.

"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRONG = [(1, "0.0229"), (2, "0.0229"), (4, "0.0229"), (8, "0.0229")]
WEAK = [(1, "0.08"), (2, "0.04"), (4, "0.03"), (8, "0.0229")]

# Name in the report -> seconds, from one run.
PHASES = {
    "global mdg (rank 0 only)": lambda r: r["rank_max"]["global_mdg"],
    "partition + distribute": lambda r: (
        r["total"]["geometry"] - r["rank_max"]["global_mdg"]
    ),
    "prepare (no discretization)": lambda r: r["self"]["prepare"],
    "discretization": lambda r: r["total"]["discretization"],
    "assembly": lambda r: (
        r["total"]["assembly_jacobian"] + r["total"]["assembly_residual"]
    ),
    "flux update, upwinding": lambda r: r["total"]["update_fluxes"],
    "PETSc matrix + ghosts": lambda r: sum(
        r["total"][k] for k in ("layout", "petsc_matrix", "ghost_update")
    ),
    "preconditioner setup": lambda r: r["total"]["preconditioner"],
    "KSP solve": lambda r: r["total"]["ksp_solve"],
    "Newton loop (total)": lambda r: r["total"]["newton"],
}
TOTAL = "whole run"


def times(r: dict) -> dict:
    values = {name: get(r) for name, get in PHASES.items()}
    values[TOTAL] = r["total"]["prepare"] + r["total"]["newton"]
    return values


def load(directory: Path, ranks: int, h: str) -> tuple[dict, float]:
    runs = [
        json.loads(p.read_text())
        for p in sorted(directory.glob(f"rep*/n{ranks}_h{h}.json"))
    ]
    totals = [times(r)[TOTAL] for r in runs]
    best = runs[totals.index(min(totals))]
    return best, max(totals) / min(totals) - 1


def table(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines) + "\n"


def facts(runs: list[dict], spreads: list[float]) -> str:
    rows = [["ranks"] + [str(r["ranks"]) for r in runs]]
    for name, get in [
        ("md cells", lambda r: f"{r['global_cells']:,}"),
        ("cells per rank (owned)", lambda r: f"{r['global_cells'] // r['ranks']:,}"),
        (
            "ghost cells / owned",
            lambda r: f"{sum(r['ghost_cells']) / sum(r['owned_cells']):.0%}",
        ),
        ("Newton iterations", lambda r: str(r["newton_iterations"])),
        (
            "Krylov iterations per solve",
            lambda r: (
                f"{sum(r['krylov_iterations']) / len(r['krylov_iterations']):.1f}"
            ),
        ),
        ("peak memory, sum over ranks (GB)", lambda r: f"{sum(r['peak_gb']):.1f}"),
        ("peak memory, largest rank (GB)", lambda r: f"{max(r['peak_gb']):.1f}"),
    ]:
        rows.append([name] + [get(r) for r in runs])
    rows.append(["spread between repetitions"] + [f"{s:.0%}" for s in spreads])
    return table(rows)


def imbalance(runs: list[dict]) -> str:
    """Slowest over fastest rank, for work without communication."""
    rows = [["slowest / fastest rank"] + [str(r["ranks"]) for r in runs]]
    for name, key in [
        ("discretization", "discretization"),
        ("Jacobian assembly", "assembly_jacobian"),
        ("flux update", "update_fluxes"),
    ]:
        rows.append(
            [name]
            + [f"{r['rank_max'][key] / r['rank_min'][key]:.2f}" for r in runs]
        )
    return table(rows)


def main() -> None:
    directory, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    text = []
    results = {}
    for study, cases in [("Strong", STRONG), ("Weak", WEAK)]:
        loaded = [load(directory, *case) for case in cases]
        runs, spreads = [a for a, _ in loaded], [b for _, b in loaded]
        results[study] = runs
        seconds = [times(r) for r in runs]
        ranks = [r["ranks"] for r in runs]
        text.append(f"## {study} scaling\n\n{facts(runs, spreads)}")
        what = "speedup" if study == "Strong" else "efficiency"
        rows = [["seconds"] + [f"{n} ranks" for n in ranks] + [f"{what} at 8"]]
        for name in [*PHASES, TOTAL]:
            t = [s[name] for s in seconds]
            ratio = t[0] / t[-1]
            metric = f"{ratio:.1f}x" if study == "Strong" else f"{ratio:.0%}"
            rows.append([name] + [f"{v:.1f}" for v in t] + [metric])
        text.append(table(rows))
        text.append(imbalance(runs))

    (out / "tables.md").write_text("\n".join(text))
    figure(results, out / "scaling.png")


def figure(results: dict, path: Path) -> None:
    """One small panel per phase: seconds against ranks, with the ideal line."""
    names = [*PHASES, TOTAL]
    ink, muted, blue = "#0b0b0b", "#898781", "#2a78d6"
    fig, axes = plt.subplots(
        len(names), 2, figsize=(8, 2.0 * len(names)), sharex=True
    )
    for column, study in enumerate(["Strong", "Weak"]):
        ranks = [r["ranks"] for r in results[study]]
        for row, name in enumerate(names):
            ax = axes[row][column]
            t = [times(r)[name] for r in results[study]]
            ideal = [t[0] / n for n in ranks] if study == "Strong" else [t[0]] * 4
            ax.plot(ranks, ideal, "--", color=muted, lw=1, label="ideal")
            ax.plot(ranks, t, "-o", color=blue, lw=2, ms=6, label="measured")
            ax.set_xscale("log", base=2)
            ax.set_xticks(ranks, [str(n) for n in ranks])
            ax.set_ylim(0, 1.15 * max(max(t), max(ideal)))
            ax.set_title(f"{study}: {name}", fontsize=9, color=ink)
            ax.set_ylabel("s", color=muted)
            ax.grid(axis="y", color="#e7e6e2", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=muted, labelsize=8)
        axes[-1][column].set_xlabel("ranks", color=muted)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
