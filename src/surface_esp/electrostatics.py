"""Free-space Coulomb potentials and embedded-wavefunction reference values.

All internal coordinates are Bohr and all potentials are atomic units.  Unit
conversion happens only when assembling output tables, which avoids mixing
volts, Hartree/e, and kcal mol-1 e-1 inside numerical kernels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import time

import h5py
import numpy as np
from threadpoolctl import threadpool_limits


BOHR_TO_ANGS = 0.529177210903
ANGS_TO_BOHR = 1.0 / BOHR_TO_ANGS
AU_TO_VOLT = 27.211386245988
AU_TO_KCAL_MOL_PER_E = 627.5094740631

# Karlsruhe def2 calculations in this archive use Def2-ECP for iodine.  The
# ORCA-to-PySCF chk conversion retains the valence density matrix but not
# ``mol.ecp``; PySCF therefore reports full Z=53 even though only 25 electrons
# are explicit.  Never infer effective nuclear charge from mol.atom_charges().
_DEF2_ECP_CORE_ELECTRONS = {53: 28.0}


@dataclass(frozen=True)
class PotentialComponents:
    """Physically named QM, embedding, and total QM/MM potentials."""

    esp_qm_polarized_au: np.ndarray
    esp_embedding_au: np.ndarray
    esp_qmmm_total_au: np.ndarray

    def as_units(self) -> dict[str, np.ndarray]:
        """Return all components in a.u., volts, and kcal mol-1 e-1."""

        out: dict[str, np.ndarray] = {}
        for name, values in (
            ("esp_qm_polarized", self.esp_qm_polarized_au),
            ("esp_embedding", self.esp_embedding_au),
            ("esp_qmmm_total", self.esp_qmmm_total_au),
        ):
            out[f"{name}_au"] = values
            out[f"{name}_volt"] = values * AU_TO_VOLT
            out[f"{name}_kcal_mol_e"] = values * AU_TO_KCAL_MOL_PER_E
        return out


def infer_ecp_consistent_nuclear_charges(
    atomic_numbers: np.ndarray,
    qm_charge: int,
    dm_electron_count: float,
    *,
    tolerance_e: float = 1.0e-3,
) -> tuple[np.ndarray, float]:
    """Recover effective core charges from electron count after chk conversion.

    The converted chk stores full atomic numbers but an ECP valence density.
    ``Tr[D S] + qm_charge`` is therefore the required total effective nuclear
    charge.  Only audited Def2-ECP iodine is supported; any other discrepancy
    fails rather than silently inventing an ECP assignment.
    """

    z = np.asarray(atomic_numbers, dtype=np.float64).reshape((-1,))
    required = float(dm_electron_count) + float(qm_charge)
    missing = float(np.sum(z) - required)
    if abs(missing) <= tolerance_e:
        return z.copy(), 0.0
    core = np.asarray([_DEF2_ECP_CORE_ELECTRONS.get(int(value), 0.0) for value in z])
    audited_missing = float(np.sum(core))
    if abs(missing - audited_missing) > tolerance_e:
        raise ValueError(
            "chk density implies unsupported or inconsistent ECP core removal: "
            f"full_Z={np.sum(z):.9f}, TrDS={dm_electron_count:.9f}, "
            f"qm_charge={qm_charge}, missing={missing:.9f}, "
            f"audited_def2_core={audited_missing:.9f}"
        )
    return z - core, audited_missing


def audited_effective_nuclear_charges(
    atomic_numbers: np.ndarray,
    *,
    model_mode: str,
) -> tuple[np.ndarray, float, str]:
    """Return nuclear charges for NN-only density reconstruction without chk.

    The NN deployment may be used when the ORCA/PySCF wavefunction checkpoint
    is intentionally unavailable.  In that setting there is no density matrix
    electron count from which to infer ECP cores, so the deployment's explicit
    ``model_mode`` becomes the contract.  For the current archive the only
    audited ECP correction is Karlsruhe Def2-ECP iodine (28 core electrons).
    Other elements are all-electron/effective-core identical.
    """

    mode = str(model_mode).strip().lower()
    z = np.asarray(atomic_numbers, dtype=np.float64).reshape((-1,))
    if mode == "ecp_consistent":
        core = np.asarray([_DEF2_ECP_CORE_ELECTRONS.get(int(value), 0.0) for value in z])
        return (
            z - core,
            float(np.sum(core)),
            "deployment-declared Def2-ECP effective charges (no chk required)",
        )
    if mode == "all_electron_reconstructed":
        return z.copy(), 0.0, "full nuclear Z for all-electron reconstructed NN density"
    raise ValueError(f"unknown nuclear/electron-density model mode {model_mode!r}")


def _potential_chunk(
    targets: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    source_norm2: np.ndarray,
    singular_tolerance_bohr: float,
) -> np.ndarray:
    # The quadratic identity avoids allocating a [target, source, 3] tensor.
    target_norm2 = np.einsum("ij,ij->i", targets, targets)
    r2 = target_norm2[:, None] + source_norm2[None, :] - 2.0 * targets @ sources.T
    minimum = float(singular_tolerance_bohr) ** 2
    if np.any(r2 < minimum):
        raise FloatingPointError(
            "Coulomb target coincides with a source within "
            f"{singular_tolerance_bohr:g} Bohr"
        )
    np.maximum(r2, minimum, out=r2)
    np.sqrt(r2, out=r2)
    np.reciprocal(r2, out=r2)
    return r2 @ charges


def coulomb_potential(
    targets_bohr: np.ndarray,
    sources_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    *,
    workers: int = 24,
    target_chunk_size: int = 32,
    singular_tolerance_bohr: float = 1.0e-8,
    backend: str = "cpu",
    device: str | None = None,
    gpu_target_chunk_size: int | None = None,
) -> np.ndarray:
    """Evaluate ``sum(q / |r-R|)`` with bounded-memory CPU or CUDA chunks.

    ``backend='torch_cuda'`` deliberately uses PyTorch rather than CuPy: the
    deployed PyTorch CUDA stack is validated on this host, whereas the local
    CuPy build can be linked against a mismatched cuBLASLt ABI.  GPU execution
    is restricted to one CUDA-visible device so the strict four-worker runner
    cannot accidentally allocate on every physical card.
    """

    targets = np.ascontiguousarray(targets_bohr, dtype=np.float64).reshape((-1, 3))
    sources = np.ascontiguousarray(sources_bohr, dtype=np.float64).reshape((-1, 3))
    charges = np.ascontiguousarray(source_charges_e, dtype=np.float64).reshape((-1,))
    if len(sources) != len(charges):
        raise ValueError("source coordinate and charge counts differ")
    if len(targets) == 0:
        return np.empty((0,), dtype=np.float64)
    if len(sources) == 0:
        return np.zeros((len(targets),), dtype=np.float64)
    if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(sources)):
        raise ValueError("Coulomb coordinates contain NaN or infinity")
    if not np.all(np.isfinite(charges)):
        raise ValueError("Coulomb charges contain NaN or infinity")

    backend = str(backend).strip().lower()
    if backend not in {"cpu", "torch_cuda"}:
        raise ValueError("Coulomb backend must be 'cpu' or 'torch_cuda'")
    if backend == "torch_cuda":
        return _torch_cuda_coulomb_potential(
            targets,
            sources,
            charges,
            singular_tolerance_bohr=singular_tolerance_bohr,
            device=device,
            target_chunk_size=gpu_target_chunk_size,
        )

    source_norm2 = np.einsum("ij,ij->i", sources, sources)
    chunks = [
        (start, min(start + int(target_chunk_size), len(targets)))
        for start in range(0, len(targets), int(target_chunk_size))
    ]

    def evaluate(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        start, end = bounds
        values = _potential_chunk(
            targets[start:end],
            sources,
            charges,
            source_norm2,
            singular_tolerance_bohr,
        )
        return start, end, values

    result = np.empty((len(targets),), dtype=np.float64)
    max_workers = max(1, min(int(workers), len(chunks)))
    # Set the process BLAS limit once around all workers.  Calling
    # threadpool_limits concurrently inside worker threads can serialize or
    # deadlock on the library's global controller.
    with threadpool_limits(limits=1, user_api="blas"):
        if max_workers == 1:
            evaluated = map(evaluate, chunks)
        else:
            executor = ThreadPoolExecutor(max_workers=max_workers)
            evaluated = executor.map(evaluate, chunks)
        try:
            for start, end, values in evaluated:
                result[start:end] = values
        finally:
            if max_workers != 1:
                executor.shutdown(wait=True)
    return result


def _torch_cuda_coulomb_potential(
    targets: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    *,
    singular_tolerance_bohr: float,
    device: str | None,
    target_chunk_size: int | None,
) -> np.ndarray:
    """Double-precision direct Coulomb sum on one isolated PyTorch CUDA GPU.

    The quadratic identity keeps the temporary tensor at ``[target, source]``
    rather than ``[target, source, xyz]``.  An adaptive chunk cap reserves
    headroom for the density model and GPU4PySCF AO buffers on a 24-GB RTX
    3090.  All arithmetic and accumulation remain float64.
    """

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment integration
        raise RuntimeError("torch_cuda Coulomb backend requested but PyTorch is unavailable") from exc

    requested = "cuda:0" if device is None else str(device).strip().lower()
    if requested not in {"cuda", "cuda:0", "0"}:
        raise ValueError(
            "torch_cuda Coulomb backend must use logical cuda:0 in a worker with "
            "one CUDA-visible physical device"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("torch_cuda Coulomb backend requested but CUDA is unavailable")
    visible = int(torch.cuda.device_count())
    if visible != 1:
        raise RuntimeError(
            "torch_cuda Coulomb backend requires exactly one CUDA-visible device; "
            "launch through the isolated multi-GPU batch runner or set "
            "CUDA_VISIBLE_DEVICES to one GPU before Python starts"
        )

    cuda_device = torch.device("cuda:0")
    torch.cuda.set_device(cuda_device)
    sources_gpu = torch.as_tensor(sources, dtype=torch.float64, device=cuda_device)
    charges_gpu = torch.as_tensor(charges, dtype=torch.float64, device=cuda_device)
    source_norm2 = (sources_gpu * sources_gpu).sum(dim=1)

    if target_chunk_size is None:
        # The matrix multiply output and its workspace can briefly coexist.
        # Budget one quarter of 12% of currently free memory for the r^2
        # matrix, then cap to a measured-efficient 64 target points.
        free_bytes, _ = torch.cuda.mem_get_info(cuda_device)
        bytes_per_target = max(1, len(sources) * np.dtype(np.float64).itemsize)
        memory_limited = int((0.12 * float(free_bytes)) // (4.0 * bytes_per_target))
        batch = max(1, min(64, memory_limited))
    else:
        batch = max(1, int(target_chunk_size))

    minimum = float(singular_tolerance_bohr) ** 2
    chunks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(targets), batch):
                end = min(start + batch, len(targets))
                target_gpu = torch.as_tensor(
                    targets[start:end], dtype=torch.float64, device=cuda_device
                )
                # r2 = |r|^2 + |R|^2 - 2 r.R, keeping the dominant array
                # in-place after the GEMM result is produced.
                r2 = target_gpu @ sources_gpu.T
                r2.mul_(-2.0)
                r2.add_((target_gpu * target_gpu).sum(dim=1)[:, None])
                r2.add_(source_norm2[None, :])
                if float(torch.min(r2).item()) < minimum:
                    raise FloatingPointError(
                        "Coulomb target coincides with a source within "
                        f"{singular_tolerance_bohr:g} Bohr"
                    )
                r2.clamp_(min=minimum).sqrt_().reciprocal_()
                chunks.append((r2 @ charges_gpu).detach().cpu().numpy())
                del target_gpu, r2
        torch.cuda.synchronize(cuda_device)
        return np.concatenate(chunks).astype(np.float64, copy=False)
    finally:
        # Sources and r2 can reach hundreds of MB for a density quadrature.
        # Returning blocks to the caching allocator between systems protects
        # four independent strict workers from gradual retained-memory growth.
        del sources_gpu, charges_gpu, source_norm2
        torch.cuda.empty_cache()


def embedding_potential(
    points_angs: np.ndarray,
    mm_coords_angs: np.ndarray,
    mm_charges_e: np.ndarray,
    *,
    workers: int = 24,
    backend: str = "cpu",
    device: str | None = None,
    gpu_target_chunk_size: int | None = None,
) -> np.ndarray:
    """Potential of ORCA's real-MM plus charge-shift point-charge cloud."""

    return coulomb_potential(
        np.asarray(points_angs) * ANGS_TO_BOHR,
        np.asarray(mm_coords_angs) * ANGS_TO_BOHR,
        mm_charges_e,
        workers=workers,
        target_chunk_size=128,
        backend=backend,
        device=device,
        gpu_target_chunk_size=gpu_target_chunk_size,
    )


def load_chk_mol_dm(chk_path: str | Path) -> tuple[Any, np.ndarray]:
    """Load the PySCF molecule and embedded polarized density matrix."""

    from pyscf.lib import chkfile

    path = Path(chk_path)
    mol = chkfile.load_mol(str(path))
    with h5py.File(path, "r") as handle:
        if "dm_real" not in handle:
            raise KeyError(f"{path}: missing dm_real reference density matrix")
        dm = np.asarray(handle["dm_real"], dtype=np.float64)
    if dm.shape != (mol.nao_nr(), mol.nao_nr()):
        raise ValueError(f"{path}: dm_real shape {dm.shape} != ({mol.nao_nr()}, {mol.nao_nr()})")
    return mol, dm


def density_matrix_electron_count(mol: Any, dm: np.ndarray) -> float:
    """Return Tr[D S], which remains reliable when a converted chk charge is stale."""

    overlap = mol.intor_symmetric("int1e_ovlp")
    return float(np.einsum("ij,ji->", dm, overlap))


def exact_qm_polarized_potential(
    chk_path: str | Path,
    points_angs: np.ndarray,
    *,
    workers: int = 24,
    point_batch_size: int | None = None,
    max_integral_memory_mb: float = 384.0,
    atomic_numbers: np.ndarray | None = None,
    qm_charge: int | None = None,
    backend: str = "cpu",
    device: str | None = None,
    gpu_direct_scf_tol: float = 1.0e-14,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate the embedded-wavefunction QM MEP at arbitrary surface points.

    This is the nuclear potential minus the Coulomb potential of ``dm_real``.
    It is deliberately *not* the total QM/MM potential; the ORCA embedding
    charges are added as a separately auditable component by the caller.
    """

    from pyscf import df, gto, lib

    mol, dm = load_chk_mol_dm(chk_path)
    dm_count = density_matrix_electron_count(mol, dm)
    if atomic_numbers is not None or qm_charge is not None:
        if atomic_numbers is None or qm_charge is None:
            raise ValueError("atomic_numbers and qm_charge must be provided together")
        nuclear_charges, removed_core = infer_ecp_consistent_nuclear_charges(
            atomic_numbers, qm_charge, dm_count
        )
        nuclear_source = "electron-count-inferred Def2-ECP effective charges"
    else:
        nuclear_charges = np.asarray(mol.atom_charges(), dtype=np.float64)
        removed_core = 0.0
        nuclear_source = "unadjusted chk molecule charges"
    lib.num_threads(max(1, int(workers)))
    coords = np.asarray(points_angs, dtype=np.float64).reshape((-1, 3)) * ANGS_TO_BOHR
    nuclear = coulomb_potential(
        coords,
        mol.atom_coords(unit="Bohr"),
        nuclear_charges,
        workers=workers,
        target_chunk_size=128,
    )
    backend = str(backend).strip().lower()
    if backend not in {"cpu", "gpu4pyscf"}:
        raise ValueError("exact-reference backend must be 'cpu' or 'gpu4pyscf'")
    started = time.perf_counter()
    gpu_meta: dict[str, Any] = {}
    if backend == "cpu":
        electron = np.empty((len(coords),), dtype=np.float64)
        if point_batch_size is None:
            bytes_per_point = max(1, int(mol.nao_nr()) ** 2 * 8)
            memory_bytes = max(1.0, float(max_integral_memory_mb)) * 1024.0**2
            batch = max(1, min(64, int(memory_bytes // bytes_per_point)))
        else:
            batch = max(1, int(point_batch_size))
        for start in range(0, len(coords), batch):
            end = min(start + batch, len(coords))
            fake_mol = gto.fakemol_for_charges(coords[start:end])
            integrals = df.incore.aux_e2(mol, fake_mol)
            electron[start:end] = np.einsum("ijp,ij->p", integrals, dm, optimize=True)
    else:
        electron, batch, gpu_meta = _gpu4pyscf_electron_potential(
            mol,
            dm,
            coords,
            point_batch_size=point_batch_size,
            device=device,
            direct_scf_tol=gpu_direct_scf_tol,
        )
    electron_seconds = time.perf_counter() - started
    values = nuclear - electron
    meta = {
        "dm_electron_count": dm_count,
        "effective_nuclear_charge": float(np.sum(nuclear_charges)),
        "removed_ecp_core_electrons": float(removed_core),
        "nuclear_charge_source": nuclear_source,
        "nao": int(mol.nao_nr()),
        "point_batch_size": int(batch),
        "backend": "pyscf_df_aux_e2" if backend == "cpu" else "gpu4pyscf_int1e_grids",
        "electron_integral_seconds": float(electron_seconds),
        **gpu_meta,
    }
    return values, meta


def _gpu4pyscf_electron_potential(
    mol: Any,
    dm: np.ndarray,
    coords_bohr: np.ndarray,
    *,
    point_batch_size: int | None,
    device: str | None,
    direct_scf_tol: float,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Contract AO Coulomb integrals on one isolated CUDA-visible GPU.

    ``gpu4pyscf.gto.int3c1e.VHFOpt.build`` initializes a cache for every
    *visible* CUDA device.  The production batch runner therefore starts each
    spawned worker with exactly one physical GPU in ``CUDA_VISIBLE_DEVICES``;
    enforcing that invariant here prevents four workers from each allocating
    caches on all four devices.  Inside such a worker that physical GPU is
    always logical ``cuda:0``.
    """

    try:
        import cupy as cp
        from gpu4pyscf.gto.int3c1e import VHFOpt, int1e_grids
    except ImportError as exc:  # pragma: no cover - environment integration
        raise RuntimeError(
            "gpu4pyscf reference requested but cupy/gpu4pyscf is unavailable"
        ) from exc

    visible = int(cp.cuda.runtime.getDeviceCount())
    requested = "cuda:0" if device is None else str(device).strip().lower()
    if requested not in {"cuda", "cuda:0", "0"}:
        raise ValueError(
            "gpu4pyscf exact reference must use logical cuda:0 in a worker with "
            "one CUDA-visible physical device"
        )
    if visible != 1:
        raise RuntimeError(
            "gpu4pyscf exact reference requires exactly one CUDA-visible device; "
            "launch through the isolated multi-GPU batch runner or set "
            "CUDA_VISIBLE_DEVICES to one GPU before Python starts"
        )
    if direct_scf_tol <= 0:
        raise ValueError("gpu_direct_scf_tol must be positive")

    # 2,048 points was validated on all four RTX 3090s for 3.8k AO systems;
    # chunking still lets unusually large SES patches stay bounded.
    batch = max(1, int(point_batch_size or 2048))
    electron = np.empty((len(coords_bohr),), dtype=np.float64)
    cp.cuda.Device(0).use()
    dm_gpu = cp.asarray(np.asarray(dm, dtype=np.float64))
    build_started = time.perf_counter()
    intopt = VHFOpt(mol)
    intopt.build(float(direct_scf_tol), aosym=True)
    cp.cuda.Stream.null.synchronize()
    build_seconds = time.perf_counter() - build_started
    for start in range(0, len(coords_bohr), batch):
        end = min(start + batch, len(coords_bohr))
        grids = cp.asarray(coords_bohr[start:end], dtype=cp.float64)
        contracted = int1e_grids(
            mol,
            grids,
            dm=dm_gpu,
            direct_scf_tol=float(direct_scf_tol),
            intopt=intopt,
        )
        cp.cuda.Stream.null.synchronize()
        values = cp.asnumpy(contracted)
        if values.shape != (end - start,):
            raise RuntimeError(
                "gpu4pyscf returned an unexpected contracted AO integral shape "
                f"{values.shape}; expected {(end - start,)}"
            )
        electron[start:end] = values
    # Explicitly release large arrays before the next system assigned to this
    # worker; VHFOpt owns its small reusable basis-product cache until scope
    # exit, while CuPy's pool otherwise retains output buffers indefinitely.
    del dm_gpu, intopt
    cp.get_default_memory_pool().free_all_blocks()
    return electron, batch, {
        "gpu_device": "cuda:0",
        "gpu_visible_device_count": visible,
        "gpu_vhfopt_build_seconds": float(build_seconds),
        "gpu_direct_scf_tol": float(direct_scf_tol),
    }


def compose_components(qm_potential_au: np.ndarray, embedding_au: np.ndarray) -> PotentialComponents:
    """Compose named fields while enforcing the component-sum invariant."""

    qm = np.asarray(qm_potential_au, dtype=np.float64)
    embedding = np.asarray(embedding_au, dtype=np.float64)
    if qm.shape != embedding.shape:
        raise ValueError("QM and embedding potential arrays have different shapes")
    total = qm + embedding
    if not np.allclose(total - qm, embedding, rtol=0.0, atol=1.0e-13):
        raise AssertionError("ESP component sum invariant failed")
    return PotentialComponents(qm, embedding, total)
