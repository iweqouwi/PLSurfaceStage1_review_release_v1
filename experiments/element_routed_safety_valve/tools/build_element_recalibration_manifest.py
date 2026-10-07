#!/usr/bin/env python3
"""Build PDB-group-disjoint element-center cohorts for a router recalibration.

The output intentionally separates the original train partition into a
physical-prior fit cohort and a degree-selection cohort.  Validation is used
only to select trust radii, while test centers are emitted for the final audit
and are never accepted by the fitting or selection tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.dataset import DensityData  # noqa: E402

from recalibration_common import (  # noqa: E402
    assert_disjoint_partitions,
    parse_int_csv,
    sha256_file,
    write_json_atomic,
)


DEFAULT_ELEMENTS = "1,6,7,8,9,15,16,17,35,53"


@dataclass(frozen=True)
class InventoryRow:
    dataset_index: int
    source_h5: str
    system_id: str
    pdb_group: str


def stable_u64(seed: int, *parts: object) -> int:
    payload = ":".join(str(part) for part in (seed, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def density_inventory(data_root: str) -> list[InventoryRow]:
    """Mirror ``DensityData`` ordering so manifest indices match inference."""

    dataset = DensityData(data_root)
    rows: list[InventoryRow] = []

    def visit(node) -> None:
        if hasattr(node, "member_list") and hasattr(node, "filepath"):
            source = str(Path(node.filepath).expanduser().resolve())
            for system_id in node.member_list:
                rows.append(
                    InventoryRow(
                        len(rows),
                        source,
                        str(system_id),
                        str(system_id).split("_", 1)[0].lower(),
                    )
                )
            return
        if hasattr(node, "datasets"):
            for child in node.datasets:
                visit(child)
            return
        if hasattr(node, "data"):
            visit(node.data)
            return
        raise TypeError(f"cannot inventory DensityData node {type(node)!r}")

    visit(dataset)
    return rows


def adjacency(atom_count: int, bonds: np.ndarray) -> list[list[int]]:
    graph = [[] for _ in range(atom_count)]
    array = np.asarray(bonds, dtype=np.int64)
    if array.size == 0:
        return graph
    for left, right in array.reshape(-1, 2):
        if 0 <= left < atom_count and 0 <= right < atom_count:
            graph[int(left)].append(int(right))
            graph[int(right)].append(int(left))
    return graph


def component_size_bucket(size: int) -> str:
    if size <= 1:
        return "1"
    if size <= 4:
        return "2-4"
    if size <= 12:
        return "5-12"
    return "13+"


def atom_descriptor(
    atom_index: int,
    numbers: np.ndarray,
    roles: np.ndarray,
    components: np.ndarray,
    graph: list[list[int]],
) -> tuple[dict, str]:
    neighbors = sorted(int(numbers[index]) for index in graph[atom_index])
    component = int(components[atom_index])
    component_size = int(np.sum(components == component))
    descriptor = {
        "atom_role": int(roles[atom_index]),
        "component_id": component,
        "component_size": component_size,
        "component_size_bucket": component_size_bucket(component_size),
        "degree": len(neighbors),
        "neighbor_elements": neighbors,
    }
    stratum = (
        f"role={descriptor['atom_role']}|component={component}|"
        f"component_size={descriptor['component_size_bucket']}|"
        f"degree={descriptor['degree']}|neighbors={','.join(map(str, neighbors))}"
    )
    return descriptor, stratum


def bounded_reservoir(
    store: dict[str, list[dict]],
    stratum: str,
    candidate: dict,
    *,
    cap: int,
) -> None:
    values = store[stratum]
    values.append(candidate)
    values.sort(key=lambda item: (item["selection_rank"], item["dataset_index"], item["atom_index"]))
    del values[cap:]


def select_stratified_centers(
    strata: dict[str, list[dict]],
    *,
    quota: int,
    seed: int,
    partition: str,
    element: int,
) -> list[dict]:
    """Round-robin strata while avoiding duplicate systems where possible."""

    ordered_strata = sorted(
        strata,
        key=lambda value: (stable_u64(seed, partition, element, value), value),
    )
    selected: list[dict] = []
    used_systems: set[str] = set()
    offsets = {stratum: 0 for stratum in ordered_strata}
    while len(selected) < quota:
        progressed = False
        for stratum in ordered_strata:
            candidates = strata[stratum]
            offset = offsets[stratum]
            while offset < len(candidates) and candidates[offset]["system_id"] in used_systems:
                offset += 1
            offsets[stratum] = offset
            if offset >= len(candidates):
                continue
            center = dict(candidates[offset])
            center.pop("selection_rank", None)
            center["selection_reasons"] = ["stratified"]
            selected.append(center)
            used_systems.add(center["system_id"])
            offsets[stratum] += 1
            progressed = True
            if len(selected) >= quota:
                break
        if not progressed:
            break
    return selected


def iter_forced_centers(payload: object) -> Iterable[dict]:
    """Find compact anomaly records without imposing one analyzer schema."""

    if isinstance(payload, dict):
        atom_index = payload.get("atom_index", payload.get("nearest_atom_index"))
        if "dataset_index" in payload and atom_index is not None:
            yield {
                "dataset_index": int(payload["dataset_index"]),
                "atom_index": int(atom_index),
                "reason": str(payload.get("reason", "reported_near_core_anomaly")),
            }
        for value in payload.values():
            yield from iter_forced_centers(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from iter_forced_centers(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--elements", default=DEFAULT_ELEMENTS)
    parser.add_argument("--prior-fit-fraction", type=float, default=0.80)
    parser.add_argument("--prior-fit-centers-per-element", type=int, default=192)
    parser.add_argument("--prior-degree-select-centers-per-element", type=int, default=64)
    parser.add_argument("--route-selection-centers-per-element", type=int, default=256)
    parser.add_argument("--test-audit-centers-per-element", type=int, default=256)
    parser.add_argument("--reservoir-per-stratum", type=int, default=8)
    parser.add_argument(
        "--force-anomaly-json",
        type=Path,
        action="append",
        default=[],
        help="Optional validation anomaly reports with dataset_index and atom_index fields.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.prior_fit_fraction < 1.0:
        raise ValueError("--prior-fit-fraction must lie strictly between zero and one")
    if args.reservoir_per_stratum < 1:
        raise ValueError("--reservoir-per-stratum must be positive")
    quotas = {
        "prior_fit": int(args.prior_fit_centers_per_element),
        "prior_degree_select": int(args.prior_degree_select_centers_per_element),
        "route_selection": int(args.route_selection_centers_per_element),
        "test_audit": int(args.test_audit_centers_per_element),
    }
    if any(value < 1 for value in quotas.values()):
        raise ValueError("all center quotas must be positive")
    elements = set(parse_int_csv(args.elements))
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("split file must contain exactly train, validation, and test")
    inventory = density_inventory(args.data_root)
    index_partition: dict[int, str] = {}
    for source_partition, indices in split.items():
        for raw_index in indices:
            index = int(raw_index)
            if index in index_partition:
                raise ValueError(f"dataset index {index} occurs in multiple source partitions")
            index_partition[index] = source_partition
    if set(index_partition) != set(range(len(inventory))):
        raise ValueError(
            "split/data inventory mismatch: expected every DensityData index exactly once"
        )

    train_groups = sorted(
        {row.pdb_group for row in inventory if index_partition[row.dataset_index] == "train"}
    )
    degree_group_count = max(1, int(round((1.0 - args.prior_fit_fraction) * len(train_groups))))
    degree_groups = set(
        sorted(train_groups, key=lambda group: (stable_u64(args.seed, "degree", group), group))[
            :degree_group_count
        ]
    )
    fit_groups = set(train_groups) - degree_groups
    if not fit_groups or not degree_groups:
        raise ValueError("train PDB-group split left an empty prior-fit or degree-selection cohort")

    target_partition: dict[int, str] = {}
    for row in inventory:
        source = index_partition[row.dataset_index]
        if source == "train":
            target_partition[row.dataset_index] = (
                "prior_degree_select" if row.pdb_group in degree_groups else "prior_fit"
            )
        elif source == "validation":
            target_partition[row.dataset_index] = "route_selection"
        else:
            target_partition[row.dataset_index] = "test_audit"

    reservoirs: dict[str, dict[int, dict[str, list[dict]]]] = {
        name: defaultdict(lambda: defaultdict(list)) for name in quotas
    }
    row_by_index = {row.dataset_index: row for row in inventory}
    for ordinal, row in enumerate(inventory, 1):
        partition = target_partition[row.dataset_index]
        with h5py.File(row.source_h5, "r") as handle:
            group = handle[row.system_id]
            numbers = group["qm/atomic_numbers"][:].astype(np.int64)
            roles = (
                group["qm/atom_role"][:].astype(np.int64)
                if "qm/atom_role" in group
                else np.zeros(len(numbers), dtype=np.int64)
            )
            components = (
                group["qm/component_id"][:].astype(np.int64)
                if "qm/component_id" in group
                else np.zeros(len(numbers), dtype=np.int64)
            )
            bonds = (
                group["qm/bonds"][:].astype(np.int64)
                if "qm/bonds" in group
                else np.empty((0, 2), dtype=np.int64)
            )
        graph = adjacency(len(numbers), bonds)
        for atom_index in np.flatnonzero(np.isin(numbers, list(elements))):
            atom_index = int(atom_index)
            element = int(numbers[atom_index])
            descriptor, stratum = atom_descriptor(atom_index, numbers, roles, components, graph)
            candidate = {
                "dataset_index": row.dataset_index,
                "source_h5": row.source_h5,
                "system_id": row.system_id,
                "pdb_group": row.pdb_group,
                "element": element,
                "atom_index": atom_index,
                "stratum": stratum,
                **descriptor,
                "selection_rank": stable_u64(
                    args.seed, partition, row.dataset_index, atom_index
                ),
            }
            bounded_reservoir(
                reservoirs[partition][element],
                stratum,
                candidate,
                cap=args.reservoir_per_stratum,
            )
        if ordinal % 1000 == 0 or ordinal == len(inventory):
            print(f"inventoried {ordinal}/{len(inventory)} systems", flush=True)

    forced: dict[tuple[int, int], list[str]] = defaultdict(list)
    for path in args.force_anomaly_json:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = list(iter_forced_centers(payload))
        if not records:
            raise ValueError(
                f"forced anomaly file has no dataset_index + atom_index/nearest_atom_index records: {path}"
            )
        for record in records:
            dataset_index = record["dataset_index"]
            atom_index = record["atom_index"]
            if dataset_index not in row_by_index:
                raise ValueError(f"forced anomaly references unknown dataset index {dataset_index}")
            if target_partition[dataset_index] != "route_selection":
                raise ValueError(
                    "forced anomalies may only augment validation route selection; "
                    f"index {dataset_index} belongs to {target_partition[dataset_index]}"
                )
            forced[(dataset_index, atom_index)].append(record["reason"])

    partitions: dict[str, dict] = {}
    source_names = {
        "prior_fit": "train",
        "prior_degree_select": "train",
        "route_selection": "validation",
        "test_audit": "test",
    }
    for partition, quota in quotas.items():
        centers: dict[tuple[int, int], dict] = {}
        for element in sorted(elements):
            for center in select_stratified_centers(
                reservoirs[partition].get(element, {}),
                quota=quota,
                seed=args.seed,
                partition=partition,
                element=element,
            ):
                centers[(center["dataset_index"], center["atom_index"])] = center
        if partition == "route_selection":
            for (dataset_index, atom_index), reasons in sorted(forced.items()):
                row = row_by_index[dataset_index]
                with h5py.File(row.source_h5, "r") as handle:
                    group = handle[row.system_id]
                    numbers = group["qm/atomic_numbers"][:].astype(np.int64)
                    if not 0 <= atom_index < len(numbers):
                        raise ValueError(
                            f"forced anomaly atom index {atom_index} is invalid for {row.system_id}"
                        )
                    element = int(numbers[atom_index])
                    if element not in elements:
                        continue
                    roles = (
                        group["qm/atom_role"][:].astype(np.int64)
                        if "qm/atom_role" in group
                        else np.zeros(len(numbers), dtype=np.int64)
                    )
                    components = (
                        group["qm/component_id"][:].astype(np.int64)
                        if "qm/component_id" in group
                        else np.zeros(len(numbers), dtype=np.int64)
                    )
                    bonds = (
                        group["qm/bonds"][:].astype(np.int64)
                        if "qm/bonds" in group
                        else np.empty((0, 2), dtype=np.int64)
                    )
                descriptor, stratum = atom_descriptor(
                    atom_index, numbers, roles, components, adjacency(len(numbers), bonds)
                )
                center = centers.setdefault(
                    (dataset_index, atom_index),
                    {
                        "dataset_index": dataset_index,
                        "source_h5": row.source_h5,
                        "system_id": row.system_id,
                        "pdb_group": row.pdb_group,
                        "element": element,
                        "atom_index": atom_index,
                        "stratum": stratum,
                        **descriptor,
                        "selection_reasons": [],
                    },
                )
                center["selection_reasons"] = sorted(
                    set(center.get("selection_reasons", []))
                    | {"forced_anomaly", *reasons}
                )
        ordered_centers = sorted(
            centers.values(), key=lambda center: (center["dataset_index"], center["atom_index"])
        )
        partitions[partition] = {
            "source_partition": source_names[partition],
            "centers": ordered_centers,
            "pdb_groups": sorted({center["pdb_group"] for center in ordered_centers}),
            "systems": len({center["system_id"] for center in ordered_centers}),
            "counts_by_element": {
                str(element): sum(center["element"] == element for center in ordered_centers)
                for element in sorted(elements)
            },
            "forced_anomaly_centers": sum(
                "forced_anomaly" in center.get("selection_reasons", [])
                for center in ordered_centers
            ),
        }
        if not ordered_centers:
            raise ValueError(f"no centers selected for {partition}")

    payload = {
        "schema": "element-router-recalibration-center-manifest-v1",
        "purpose": "post-training physical-prior fit, route selection, and held-out audit",
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "split_file": str(args.split_file.resolve()),
        "split_sha256": sha256_file(args.split_file),
        "seed": args.seed,
        "elements": sorted(elements),
        "forced_anomaly_sources": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for path in args.force_anomaly_json
        ],
        "policy": {
            "source_split": "original PDB-group-disjoint train/validation/test",
            "prior_fit_fraction_of_train_pdb_groups": args.prior_fit_fraction,
            "fit_radius_norm": [0.01, 0.20],
            "below_0p01": "stability diagnostics only; excluded from physical-prior regression",
            "center_strata": [
                "element",
                "atom_role",
                "component_id",
                "component_size",
                "degree",
                "neighbor_elements",
            ],
            "nearest_center_requirement": True,
            "test_access_before_route_lock": "forbidden",
        },
        "partitions": partitions,
        "route_manifest_frozen": False,
    }
    assert_disjoint_partitions(payload)
    write_json_atomic(args.output, payload)
    print(
        json.dumps(
            {
                name: {
                    "centers": len(value["centers"]),
                    "systems": value["systems"],
                    "forced_anomaly_centers": value["forced_anomaly_centers"],
                }
                for name, value in partitions.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
