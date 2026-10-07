"""Low-cost restrained minimization for prepared complexes."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

from pdbbind_prepare.tools import run_command, write_command_log


def run_restrained_minimization(
    top_path: str | Path,
    input_rst: str | Path,
    work_dir: str | Path,
    *,
    maxcyc: int = 200,
    ncyc: int = 100,
    restraint_wt: float = 10.0,
    restraint_mask: str = "!@H=",
    cutoff: float = 12.0,
    output_rst: str | Path | None = None,
) -> dict:
    """Run a short AMBER minimization, restraining heavy atoms by default."""

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    mdin = work / "min.in"
    out_rst = Path(output_rst) if output_rst is not None else work / "production.min.rst"
    mdin.write_text(
        "\n".join(
            [
                "Restrained minimization for Stage1 preparation",
                "&cntrl",
                "  imin=1,",
                f"  maxcyc={int(maxcyc)}, ncyc={int(ncyc)},",
                f"  cut={float(cutoff):.3f},",
                "  ntb=0,",
                "  igb=0,",
                "  ntr=1,",
                f"  restraint_wt={float(restraint_wt):.6f},",
                f"  restraintmask='{restraint_mask}',",
                "/",
                "",
            ]
        ),
        encoding="utf-8",
    )
    result = run_command(
        [
            "sander",
            "-O",
            "-i",
            str(mdin),
            "-o",
            str(work / "min.out"),
            "-p",
            str(top_path),
            "-c",
            str(input_rst),
            "-r",
            str(out_rst),
            "-ref",
            str(input_rst),
        ],
        cwd=work,
        check=True,
    )
    write_command_log(result, work / "sander_min.log")
    if output_rst is None:
        shutil.copy2(out_rst, input_rst)

    return {
        "mdin": str(mdin),
        "output_restart": str(out_rst),
        "maxcyc": int(maxcyc),
        "ncyc": int(ncyc),
        "restraint_wt": float(restraint_wt),
        "restraint_mask": restraint_mask,
        "cutoff": float(cutoff),
        "sander_returncode": result.returncode,
    }


def run_openmm_restrained_minimization(
    top_path: str | Path,
    input_rst: str | Path,
    work_dir: str | Path,
    *,
    max_iterations: int = 200,
    restraint_wt: float = 10.0,
    cutoff: float = 12.0,
    platform: str = "CUDA",
    cuda_device_index: int | str | None = None,
    precision: str = "mixed",
    cpu_threads: int = 1,
    output_rst: str | Path | None = None,
) -> dict:
    """Run restrained minimization through OpenMM, using CUDA when available.

    ``restraint_wt`` follows AMBER-style kcal/mol/A^2 units. Heavy atoms are
    restrained to their input coordinates, which relaxes hydrogens and local
    bad contacts without intentionally moving the deposited ligand pose.
    """

    try:
        import openmm as mm  # type: ignore
        from openmm import Platform, unit  # type: ignore
        from openmm.app import AmberInpcrdFile, AmberPrmtopFile, CutoffNonPeriodic, Simulation  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("OpenMM is required for openmm minimization") from exc

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out_rst = Path(output_rst) if output_rst is not None else work / "production.openmm_min.rst"

    prmtop = AmberPrmtopFile(str(top_path))
    inpcrd = AmberInpcrdFile(str(input_rst))
    system = prmtop.createSystem(
        nonbondedMethod=CutoffNonPeriodic,
        nonbondedCutoff=float(cutoff) * unit.angstrom,
        constraints=None,
        removeCMMotion=False,
    )

    if restraint_wt > 0:
        force = mm.CustomExternalForce(
            "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)"
        )
        force.addGlobalParameter(
            "k",
            float(restraint_wt)
            * unit.kilocalories_per_mole
            / unit.angstroms**2,
        )
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
        for atom, pos in zip(prmtop.topology.atoms(), inpcrd.positions):
            element = atom.element
            if element is not None and int(element.atomic_number) > 1:
                xyz = pos.value_in_unit(unit.nanometer)
                force.addParticle(atom.index, [xyz[0], xyz[1], xyz[2]])
        system.addForce(force)

    integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
    # OpenMM platform names are case-sensitive (``CPU``, not ``cpu``), while
    # JSON configuration is commonly written in lower case.  Normalize here
    # so a portable CPU configuration behaves consistently across systems.
    platform_name = str(platform).strip()
    available_platforms = [
        Platform.getPlatform(index).getName()
        for index in range(Platform.getNumPlatforms())
    ]
    matching_platform = next(
        (name for name in available_platforms if name.lower() == platform_name.lower()),
        None,
    )
    if matching_platform is None:
        raise ValueError(
            f"OpenMM platform {platform!r} is unavailable; available platforms: "
            + ", ".join(available_platforms)
        )
    platform_obj = Platform.getPlatformByName(matching_platform)
    properties = {}
    if matching_platform.upper() == "CUDA":
        properties["CudaPrecision"] = precision
        if cuda_device_index is not None:
            properties["CudaDeviceIndex"] = str(cuda_device_index)
    elif matching_platform.upper() == "CPU":
        properties["Threads"] = str(max(1, int(cpu_threads)))
    simulation = Simulation(prmtop.topology, system, integrator, platform_obj, properties)
    simulation.context.setPositions(inpcrd.positions)
    state0 = simulation.context.getState(getEnergy=True)
    e0 = state0.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
    simulation.minimizeEnergy(maxIterations=int(max_iterations))
    state1 = simulation.context.getState(getPositions=True, getEnergy=True)
    e1 = state1.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    positions = state1.getPositions()
    with open(out_rst, "w", encoding="utf-8") as f:
        f.write("OpenMM restrained minimization\n")
        f.write(f"{len(positions):6d}\n")
        vals = []
        for pos in positions:
            xyz = pos.value_in_unit(unit.angstrom)
            vals.extend([xyz[0], xyz[1], xyz[2]])
        for start in range(0, len(vals), 6):
            f.write("".join(f"{value:12.7f}" for value in vals[start:start + 6]) + "\n")

    if output_rst is None:
        shutil.copy2(out_rst, input_rst)

    return {
        "backend": "openmm",
        "platform": matching_platform,
        "cuda_device_index": None if cuda_device_index is None else str(cuda_device_index),
        "precision": precision,
        "cpu_threads": int(cpu_threads),
        "output_restart": str(out_rst),
        "max_iterations": int(max_iterations),
        "restraint_wt": float(restraint_wt),
        "cutoff": float(cutoff),
        "energy_initial_kcal_mol": float(e0),
        "energy_final_kcal_mol": float(e1),
    }


def run_minimization(
    top_path: str | Path,
    input_rst: str | Path,
    work_dir: str | Path,
    *,
    backend: Literal["sander", "openmm"] = "sander",
    max_iterations: int = 200,
    ncyc: int = 100,
    restraint_wt: float = 10.0,
    cutoff: float = 12.0,
    platform: str = "CUDA",
    cuda_device_index: int | str | None = None,
    cpu_threads: int = 1,
    output_rst: str | Path | None = None,
) -> dict:
    """Dispatch minimization to the selected backend."""

    if backend == "openmm":
        return run_openmm_restrained_minimization(
            top_path,
            input_rst,
            work_dir,
            max_iterations=max_iterations,
            restraint_wt=restraint_wt,
            cutoff=cutoff,
            platform=platform,
            cuda_device_index=cuda_device_index,
            cpu_threads=cpu_threads,
            output_rst=output_rst,
        )
    if backend == "sander":
        data = run_restrained_minimization(
            top_path,
            input_rst,
            work_dir,
            maxcyc=max_iterations,
            ncyc=ncyc,
            restraint_wt=restraint_wt,
            cutoff=cutoff,
            output_rst=output_rst,
        )
        data["backend"] = "sander"
        return data
    raise ValueError(f"Unsupported minimization backend: {backend}")
