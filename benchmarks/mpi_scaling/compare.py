"""Compare solutions saved by ``run_case.py --save-state``.

Usage: ``python compare.py REFERENCE.npz OTHER.npz ...``. Differences are relative to
the largest absolute value of each variable (taken over all grids).

"""

import sys

import numpy as np


def main() -> None:
    reference = np.load(sys.argv[1])
    names = sorted({key.split(":")[1] for key in reference.files})
    for path in sys.argv[2:]:
        other = np.load(path)
        assert sorted(other.files) == sorted(reference.files), "different grids"
        # Same mesh and cell numbering?
        mesh = max(
            np.abs(reference[k] - other[k]).max(initial=0)
            for k in reference.files
            if k.startswith("c:")
        )
        print(f"{path}: largest difference of cell centers {mesh:.1e}")
        for name in names:
            keys = [k for k in reference.files if k.startswith(f"x:{name}:")]
            a = np.concatenate([reference[k] for k in keys])
            b = np.concatenate([other[k] for k in keys])
            difference = np.abs(a - b).max()  # NaN if a cell is missing.
            print(
                f"  {name}: {a.size} values, max |difference| {difference:.2e}, "
                f"relative {difference / np.abs(a).max():.2e}"
            )


if __name__ == "__main__":
    main()
