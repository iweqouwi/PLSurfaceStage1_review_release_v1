#!/usr/bin/env python3
"""Generate r2SCAN-3c/def2-mTZVPP spherical pro-atoms for all study elements.

This produces a method-matched promolecular basis.  In particular, iodine uses
Def2-ECP and contains 25 explicit electrons, exactly matching the semantic
content of the molecular PySCF checkpoints.  The conversion follows the same
ORCA -> Molden -> Multiwfn standardisation path used for the production data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


BOHR_TO_ANG = 0.529177210903
ELEMENTS = {
    1: ("H", 2, 1, 1.20),
    6: ("C", 3, 6, 1.70),
    7: ("N", 4, 7, 1.55),
    8: ("O", 3, 8, 1.52),
    9: ("F", 2, 9, 1.47),
    15: ("P", 4, 15, 1.80),
    16: ("S", 3, 16, 1.80),
    17: ("Cl", 2, 17, 1.75),
    35: ("Br", 2, 35, 1.85),
    53: ("I", 2, 25, 1.98),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fibonacci_sphere(count: int) -> np.ndarray:
    index = np.arange(count, dtype=np.float64)
    angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (index + 0.5) / count
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((radial * np.cos(angle * index), radial * np.sin(angle * index), z))


def radial_grid() -> np.ndarray:
    return np.unique(
        np.round(
            np.concatenate(
                (
                    np.linspace(0.0, 0.04, 81),
                    np.arange(0.041, 0.201, 0.001),
                    np.arange(0.202, 0.501, 0.002),
                    np.arange(0.51, 1.01, 0.01),
                    np.arange(1.02, 4.01, 0.02),
                )
            ),
            10,
        )
    )


def run_checked(command: list[str], cwd: Path, stdout: Path, env: dict[str, str]) -> None:
    with stdout.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"command failed rc={result.returncode}: {command}; see {stdout}")


def prepare_molden(
    job_dir: Path,
    orca: str,
    orca_2mkl: str,
    multiwfn: str,
    symbol: str,
    multiplicity: int,
    overwrite: bool,
) -> tuple[Path, dict]:
    inp = job_dir / "job.inp"
    out = job_dir / "job.out"
    gbw = job_dir / "job.gbw"
    raw_molden = job_dir / "job.molden.input"
    inp.write_text(
        "! r2SCAN-3c TightSCF MiniPrint\n\n"
        "%pal nprocs 4 end\n%maxcore 2048\n%scf\n  MaxIter 200\nend\n\n"
        f"* xyz 0 {multiplicity}\n{symbol} 0.0 0.0 0.0\n*\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if overwrite or not gbw.exists() or not out.exists() or "ORCA TERMINATED NORMALLY" not in out.read_text(errors="replace"):
        run_checked([orca, inp.name], job_dir, out, env)
    if overwrite or not raw_molden.exists():
        run_checked([orca_2mkl, "job", "-molden"], job_dir, job_dir / "orca_2mkl.log", env)
    if not raw_molden.exists():
        raise FileNotFoundError(raw_molden)

    qm2mol = Path(__file__).resolve().parents[4] / "QM2mol"
    sys.path.insert(0, str(qm2mol))
    from pre_process.parse_molden import (  # type: ignore
        safe_shrink_molden,
        standardize_molden_with_multiwfn,
        super_clean_molden_for_pyscf,
    )

    conversion = job_dir / "conversion"
    conversion.mkdir(exist_ok=True)
    original = Path.cwd()
    os.chdir(conversion)
    try:
        shrink = Path(safe_shrink_molden(str(raw_molden))).resolve()
        standard = Path(standardize_molden_with_multiwfn(str(shrink), multiwfn_exe=multiwfn)).resolve()
        clean = Path(super_clean_molden_for_pyscf(str(standard))).resolve()
        clean_text = clean.read_text(encoding="utf-8")
        lines = []
        for line in clean_text.splitlines(True):
            if line.lstrip().startswith("Ene="):
                lines.append("Sym= A\n")
            lines.append(line)
        final = conversion / "job.clean.sym.molden"
        final.write_text("".join(lines), encoding="utf-8")
        shutil.copy2(shrink, conversion / "job.shrink.molden")
        if standard.resolve() != (conversion / "job.standardized.molden").resolve():
            shutil.copy2(standard, conversion / "job.standardized.molden")
    finally:
        os.chdir(original)
    provenance = {
        "input": str(inp.resolve()),
        "input_sha256": sha256(inp),
        "orca_output": str(out.resolve()),
        "orca_output_sha256": sha256(out),
        "gbw": str(gbw.resolve()),
        "gbw_sha256": sha256(gbw),
        "raw_molden": str(raw_molden.resolve()),
        "raw_molden_sha256": sha256(raw_molden),
        "clean_molden": str(final.resolve()),
        "clean_molden_sha256": sha256(final),
    }
    return final, provenance


def make_density_matrix(molden_path: Path):
    from pyscf import scf
    from pyscf.tools import molden

    mol, _energy, mo_coeff, mo_occ, *_rest = molden.load(str(molden_path))
    if isinstance(mo_coeff, tuple):
        density_matrix = np.asarray(scf.uhf.make_rdm1(mo_coeff, mo_occ), dtype=np.float64).sum(axis=0)
        electrons = float(sum(np.asarray(value).sum() for value in mo_occ))
    else:
        density_matrix = np.asarray(scf.hf.make_rdm1(mo_coeff, mo_occ), dtype=np.float64)
        electrons = float(np.asarray(mo_occ).sum())
    return mol, density_matrix, electrons


def reference_density(payload: dict, z: int, radii: np.ndarray) -> np.ndarray:
    specification = payload["elements"][str(z)]
    lower = float(specification.get("fit_r_norm_min", payload["fit_r_norm_min"]))
    upper = float(specification.get("fit_r_norm_max", payload["fit_r_norm_max"]))
    scaled = (2.0 * np.clip(radii, lower, upper) - (lower + upper)) / (upper - lower)
    return np.exp(np.polynomial.chebyshev.chebval(scaled, specification["coefficients"]))


def comparison(atomic: np.ndarray, reference: np.ndarray) -> dict:
    return {
        "rho_nmape_pct": 100.0 * float(np.abs(atomic - reference).sum()) / float(np.abs(reference).sum()),
        "max_abs_log_difference": float(np.max(np.abs(np.log(atomic) - np.log(reference)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--standard-reference", type=Path, required=True)
    parser.add_argument("--subcore-reference", type=Path, required=True)
    parser.add_argument("--directions", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--orca", default=os.environ.get("ORCA_BIN", "orca"))
    parser.add_argument(
        "--orca-2mkl", default=os.environ.get("ORCA_2MKL_BIN", "orca_2mkl")
    )
    parser.add_argument("--multiwfn", default=os.environ.get("MULTIWFN_BIN", "Multiwfn"))
    args = parser.parse_args()

    from pyscf import dft

    standard_reference = json.loads(args.standard_reference.read_text(encoding="utf-8"))
    subcore_reference = json.loads(args.subcore_reference.read_text(encoding="utf-8"))
    radii = radial_grid()
    directions = fibonacci_sphere(args.directions)
    results = {}
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for z, (symbol, multiplicity, expected_electrons, vdw_radius) in ELEMENTS.items():
        job_dir = args.output_dir / f"element_{z}_{symbol}"
        job_dir.mkdir(exist_ok=True)
        molden_path, provenance = prepare_molden(
            job_dir, args.orca, args.orca_2mkl, args.multiwfn,
            symbol, multiplicity, args.overwrite,
        )
        mol, dm, electrons = make_density_matrix(molden_path)
        if abs(electrons - expected_electrons) > 1e-8:
            raise ValueError(f"Z={z}: expected {expected_electrons} explicit electrons, got {electrons}")
        points_angs = np.concatenate(
            [directions * (float(radius) * vdw_radius) for radius in radii], axis=0
        )
        ao = dft.numint.eval_ao(mol, points_angs / BOHR_TO_ANG, deriv=1)
        rho_grad = dft.numint.eval_rho(mol, ao, dm, xctype="GGA", hermi=1)
        density = np.asarray(rho_grad[0], dtype=np.float64).reshape(len(radii), args.directions)
        gradient = np.asarray(rho_grad[1:4], dtype=np.float64).T.reshape(len(radii), args.directions, 3)
        radial_gradient = np.einsum("rdk,dk->rd", gradient, directions)
        mean_density = density.mean(axis=1)
        mean_radial_gradient = radial_gradient.mean(axis=1)
        density_std = density.std(axis=1, ddof=1)
        safe_density = np.maximum(mean_density, 1e-40)
        log_density = np.log(safe_density)
        spline = CubicSpline(radii, log_density, bc_type=((1, 0.0), (1, 0.0)))
        active_cv = density_std[mean_density > 1e-12] / mean_density[mean_density > 1e-12]

        standard_mask = (radii >= 0.04) & (radii <= 0.20)
        standard_compare = comparison(
            mean_density[standard_mask],
            reference_density(standard_reference, z, radii[standard_mask]),
        )
        subcore_compare = None
        if str(z) in subcore_reference["elements"]:
            subcore_mask = (radii >= 0.001) & (radii <= 0.04)
            subcore_compare = comparison(
                mean_density[subcore_mask],
                reference_density(subcore_reference, z, radii[subcore_mask]),
            )
        results[str(z)] = {
            "atomic_number": z,
            "symbol": symbol,
            "charge": 0,
            "multiplicity": multiplicity,
            "explicit_electrons": electrons,
            "vdw_radius_angs": vdw_radius,
            "directions": args.directions,
            "radii_norm": radii.tolist(),
            "mean_density": mean_density.tolist(),
            "mean_radial_gradient": mean_radial_gradient.tolist(),
            "angular_density_std": density_std.tolist(),
            "max_angular_density_cv_rho_gt_1e_12": float(np.max(active_cv)),
            "spline": {
                "kind": "CubicSpline-PPoly",
                "knots_r_norm": spline.x.tolist(),
                "coefficients_descending_power": spline.c.tolist(),
                "outside_support": "zero",
            },
            "comparison_to_train_shell_standard_reference": standard_compare,
            "comparison_to_train_shell_subcore_reference": subcore_compare,
            "provenance": provenance,
        }
        print(
            f"Z={z:2d} {symbol:>2s} electrons={electrons:.0f} "
            f"standard_nmape={standard_compare['rho_nmape_pct']:.6f}% "
            f"subcore_nmape={subcore_compare['rho_nmape_pct'] if subcore_compare else float('nan'):.6f}%",
            flush=True,
        )

    payload = {
        "schema": "r2scan3c-def2-mtzvpp-method-matched-spherical-proatoms-v1",
        "definition": (
            "neutral isolated-atom r2SCAN-3c/def2-mTZVPP spherical densities; Def2-ECP "
            "is retained where ORCA applies it; splines represent only explicit electrons"
        ),
        "coordinate_unit": "r_norm=radius_angs/R_vdW(element)",
        "density_unit": "e/Bohr^3",
        "gradient_unit": "e/Bohr^4",
        "standard_reference": str(args.standard_reference.resolve()),
        "standard_reference_sha256": sha256(args.standard_reference),
        "subcore_reference": str(args.subcore_reference.resolve()),
        "subcore_reference_sha256": sha256(args.subcore_reference),
        "elements": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output_json.resolve()}")


if __name__ == "__main__":
    main()
