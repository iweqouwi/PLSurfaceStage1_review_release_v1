"""Charge3Net adapter for PLSurfaceStage1 probe-density training.

The backbone modules come from the upstream Charge3Net source tree.  This file
only translates official atom representations into the PLSurfaceStage1 probe
contract:

    forward(input_dict, compute_color=True)
        -> {"log_rho": [B, P], "sign_logit": [B, P], ...}
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Optional

import ase
import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from src.data.layer import (
    cum_offset,
    unpad_and_cat,
)
from src.models.e3_probe_decoder import TensorAwareProbeDecoder
from src.models.qmmm_field import (
    PainnIsomorphicFieldEncoder,
    QMMMFieldFeatures,
)


def _repo_root() -> Path:
    """Return the release root rather than the author workspace root.

    This module lives at ``<release>/src/models/charge3net_adapter.py``.
    Keeping this calculation local is important because the vendored upstream
    source is part of the release itself and must not depend on an adjacent
    development checkout.
    """

    return Path(__file__).resolve().parents[2]


def _install_charge3net_import_bridge() -> None:
    """Expose the official Charge3Net source tree under its expected import path.

    Upstream Charge3Net imports modules as ``src.charge3net.*``.  This project
    also owns the top-level ``src`` package, so adding the external repository
    to ``sys.path`` globally would be ambiguous.  Extending ``src.__path__`` is
    narrower: project modules keep resolving from ``PLSurfaceStage1/src`` while
    the missing ``src.charge3net`` subpackage resolves from the official tree.
    """

    candidates = [
        _repo_root() / "third_party" / "charge3net" / "src",
        # Kept only for a source checkout before it is assembled into a
        # release; published archives use the first, vendored location.
        _repo_root() / ".external" / "charge3net-main" / "src",
    ]
    charge3net_src = next((path for path in candidates if path.is_dir()), None)
    if charge3net_src is None:
        raise ImportError(
            "Official Charge3Net source tree is missing. Expected it at "
            f"{candidates[0]} or {candidates[1]}. Download AIforGreatGood/charge3net "
            "before using deepdft_charge3net."
        )

    src_pkg = importlib.import_module("src")
    src_paths = [str(p) for p in getattr(src_pkg, "__path__", [])]
    charge3net_src_str = str(charge3net_src)
    if charge3net_src_str not in src_paths:
        src_pkg.__path__.append(charge3net_src_str)

    # Also expose top-level ``charge3net`` for interactive inspection without
    # disturbing the existing project ``src`` import root.
    if charge3net_src_str not in sys.path:
        sys.path.append(charge3net_src_str)

    charge3net_utils = charge3net_src / "utils"
    if charge3net_utils.is_dir():
        utils_pkg = importlib.import_module("src.utils")
        utils_paths = [str(p) for p in getattr(utils_pkg, "__path__", [])]
        charge3net_utils_str = str(charge3net_utils)
        if charge3net_utils_str not in utils_paths:
            utils_pkg.__path__.append(charge3net_utils_str)


class E3FieldAwareAtomRepresentationModel(nn.Module):
    """Charge3Net atom encoder with QM/MM field features in the initial nodes.

    The interaction stack mirrors the official ``E3AtomRepresentationModel``.
    Only the first node representation is extended so transformed MM potential
    and field features are available before the first atom-atom convolution.
    """

    def __init__(
        self,
        num_interactions: int,
        num_neighbors: int,
        mul: int = 500,
        lmax: int = 4,
        cutoff: float = 4.0,
        basis: str = "gaussian",
        num_basis: int = 10,
        field_channels: int = 16,
        use_gauge: bool = True,
    ):
        super().__init__()
        _install_charge3net_import_bridge()
        from src.charge3net.models.e3 import (
            Convolution,
            RadialBasis,
            calc_edge_vec,
            get_irreps,
            tp_path_exists,
        )

        self.lmax = int(lmax)
        self.cutoff = float(cutoff)
        self.number_of_basis = int(num_basis)
        self.num_species = len(ase.data.atomic_numbers)
        self.use_checkpoint = False
        self._checkpoint_warmed_layers = [False] * int(num_interactions)
        self._calc_edge_vec = calc_edge_vec
        self.field_encoder = PainnIsomorphicFieldEncoder(
            hidden_size=int(field_channels),
            num_species=self.num_species,
            use_potential_gauge_residual=bool(use_gauge),
        )
        irreps_node = self.field_encoder.irreps
        self.basis = RadialBasis(
            start=0.0,
            end=self.cutoff,
            number=self.number_of_basis,
            basis=str(basis),
            cutoff=False,
            normalize=True,
        )

        irreps_node_hidden = o3.Irreps(get_irreps(int(mul), self.lmax))
        irreps_node_attr = "0e"
        irreps_edge_attr = o3.Irreps.spherical_harmonics(self.lmax)
        fc_neurons = [self.number_of_basis, 100]
        act = {1: torch.nn.functional.silu, -1: torch.tanh}
        act_gates = {1: torch.sigmoid, -1: torch.tanh}

        self.input_irreps = irreps_node
        self.convolutions = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.atom_irreps_sequence = []

        for _ in range(int(num_interactions)):
            irreps_scalars = o3.Irreps(
                [
                    (mul_i, ir)
                    for mul_i, ir in irreps_node_hidden
                    if ir.l == 0 and tp_path_exists(irreps_node, irreps_edge_attr, ir)
                ]
            ).simplify()
            irreps_gated = o3.Irreps(
                [
                    (mul_i, ir)
                    for mul_i, ir in irreps_node_hidden
                    if ir.l > 0 and tp_path_exists(irreps_node, irreps_edge_attr, ir)
                ]
            )
            gate_ir = "0e" if tp_path_exists(irreps_node, irreps_edge_attr, "0e") else "0o"
            irreps_gates = o3.Irreps([(mul_i, gate_ir) for mul_i, _ in irreps_gated]).simplify()
            gate = Gate(
                irreps_scalars,
                [act[ir.p] for _, ir in irreps_scalars],
                irreps_gates,
                [act_gates[ir.p] for _, ir in irreps_gates],
                irreps_gated,
            )
            conv = Convolution(
                irreps_node,
                irreps_node_attr,
                irreps_edge_attr,
                gate.irreps_in,
                fc_neurons,
                int(num_neighbors),
            )
            irreps_node = gate.irreps_out
            self.convolutions.append(conv)
            self.gates.append(gate)
            self.atom_irreps_sequence.append(irreps_node)

    def forward(
        self,
        input_dict: dict,
        V_safe: torch.Tensor,
        E_safe: torch.Tensor,
        V_gauge: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        edges_displacement = unpad_and_cat(
            input_dict["atom_edges_displacement"],
            input_dict["num_atom_edges"],
        )
        edge_offset = cum_offset(input_dict["num_nodes"])[:, None, None]
        edges = unpad_and_cat(
            input_dict["atom_edges"] + edge_offset,
            input_dict["num_atom_edges"],
        ).long()
        edge_src = edges[:, 0]
        edge_dst = edges[:, 1]

        atom_xyz = unpad_and_cat(input_dict["atom_xyz"], input_dict["num_nodes"])
        atom_types = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"]).long()
        nodes = self.field_encoder(atom_types, V_safe, E_safe, V_gauge).to(atom_xyz.dtype)
        node_attr = nodes.new_ones(nodes.shape[0], 1)

        edge_vec = self._calc_edge_vec(
            atom_xyz,
            input_dict["cell"],
            edges,
            edges_displacement,
            input_dict["num_atom_edges"],
        )
        edge_attr = o3.spherical_harmonics(
            range(self.lmax + 1),
            edge_vec,
            True,
            normalization="component",
        )
        edge_attr = edge_attr.to(dtype=nodes.dtype)
        edge_length_embedding = self.basis(edge_vec.norm(dim=1)).to(dtype=nodes.dtype)

        nodes_list = []
        for layer_idx, (conv, gate) in enumerate(zip(self.convolutions, self.gates)):
            def _atom_conv(
                nodes_in: torch.Tensor,
                edge_attr_in: torch.Tensor,
                edge_length_embedding_in: torch.Tensor,
                conv_layer=conv,
            ) -> torch.Tensor:
                return conv_layer(
                    nodes_in,
                    node_attr,
                    edge_src,
                    edge_dst,
                    edge_attr_in,
                    edge_length_embedding_in,
                )

            if self.use_checkpoint and self.training:
                if not self._checkpoint_warmed_layers[layer_idx]:
                    with torch.no_grad():
                        _atom_conv(
                            nodes.detach(),
                            edge_attr.detach(),
                            edge_length_embedding.detach(),
                        )
                    self._checkpoint_warmed_layers[layer_idx] = True
                with set_checkpoint_early_stop(False):
                    nodes = checkpoint(
                        _atom_conv,
                        nodes,
                        edge_attr,
                        edge_length_embedding,
                        use_reentrant=False,
                    )
            else:
                nodes = _atom_conv(nodes, edge_attr, edge_length_embedding)
            nodes = gate(nodes)
            nodes_list.append(nodes)
        return nodes_list


class DeepDFTCharge3NetOfficialAdapter(nn.Module):
    """Official Charge3Net atom encoder with shared QM/MM field + E3 probe decoder."""

    def __init__(
        self,
        num_interactions: int = 3,
        num_neighbors: int = 20,
        mul: int = 128,
        lmax: int = 3,
        cutoff: float = 4.0,
        basis: str = "gaussian",
        num_basis: int = 10,
        spin: bool = False,
        output_bias_init: Optional[float] = None,
        field_channels: int = 32,
        field_kwargs: Optional[dict] = None,
        decoder_kwargs: Optional[dict] = None,
        **_: object,
    ):
        super().__init__()
        _install_charge3net_import_bridge()

        if spin:
            raise ValueError("deepdft_charge3net uses the non-spin official Charge3Net head.")

        field_kwargs = field_kwargs or _field_kwargs_from_config({})
        self.qmmm_field = QMMMFieldFeatures(**field_kwargs)
        self.official_atom_model = E3FieldAwareAtomRepresentationModel(
            num_interactions=int(num_interactions),
            num_neighbors=int(num_neighbors),
            mul=int(mul),
            lmax=int(lmax),
            cutoff=float(cutoff),
            basis=str(basis),
            num_basis=int(num_basis),
            field_channels=int(field_channels),
            use_gauge=bool(field_kwargs.get("use_potential_gauge_residual", True)),
        )
        atom_irreps_sequence = self.official_atom_model.atom_irreps_sequence
        if decoder_kwargs is None:
            decoder_kwargs = {
                "num_interactions": int(num_interactions),
                "num_neighbors": int(num_neighbors),
                "mul": int(mul),
                "lmax": int(lmax),
                "cutoff": float(cutoff),
                "basis": str(basis),
                "num_basis": int(num_basis),
                "output_bias_init": float(output_bias_init if output_bias_init is not None else -6.10),
            }
        official_dtype = next(self.official_atom_model.parameters()).dtype
        self.probe_decoder = TensorAwareProbeDecoder(
            atom_irreps_sequence=atom_irreps_sequence,
            **decoder_kwargs,
        )
        self.probe_decoder.to(dtype=official_dtype)

    def atom_model(self, input_dict: dict) -> tuple[list[torch.Tensor], None]:
        V_qm, E_qm, V_gauge_qm = self.qmmm_field(input_dict)
        return self.official_atom_model(input_dict, V_qm, E_qm, V_gauge_qm), None

    @property
    def needs_probe_grad_for_color(self) -> bool:
        return bool(getattr(self.probe_decoder, "needs_probe_grad_for_color", False))

    def probe_model(
        self,
        input_dict: dict,
        atom_repr: list[torch.Tensor],
        _unused_atom_repr_vector: object = None,
        compute_color: bool = True,
    ) -> dict[str, torch.Tensor]:
        atom_reps = atom_repr if isinstance(atom_repr, (list, tuple)) else [atom_repr]
        return self.probe_decoder(input_dict, atom_reps, compute_color=compute_color)

    def forward(self, input_dict: dict, compute_color: bool = True) -> dict[str, torch.Tensor]:
        atom_repr, _ = self.atom_model(input_dict)
        return self.probe_model(input_dict, atom_repr, compute_color=compute_color)


def _field_kwargs_from_config(p: dict) -> dict:
    return {
        "mm_eps": p.get("mm_eps", 1e-8),
        "mm_field_chunk_size": p.get("mm_field_chunk_size", 1024),
        "field_transform_mode": p.get("field_transform_mode", "asinh_rescaled"),
        "field_center_mode": p.get("field_center_mode", "qm_mean"),
        "field_v_scale": p.get("field_v_scale", 10.0),
        "field_e_scale": p.get("field_e_scale", 1.0),
        "field_feature_clip": p.get("field_feature_clip", 6.0),
        "use_potential_gauge_residual": p.get("use_potential_gauge_residual", True),
        "use_mm_field_embedding": p.get("use_mm_field_embedding", True),
    }


def _decoder_kwargs_from_config(
    p: dict,
    cutoff: float,
    default_num_interactions: int,
    default_mul: int,
    default_lmax: int,
    default_num_basis: int,
    default_num_neighbors: float = 20.0,
) -> dict:
    decoder_cfg = p.get("probe_decoder", {})
    return {
        "num_interactions": decoder_cfg.get("num_interactions", default_num_interactions),
        "num_neighbors": decoder_cfg.get("num_neighbors", p.get("num_neighbors", default_num_neighbors)),
        "mul": decoder_cfg.get("mul", decoder_cfg.get("hidden_size", default_mul)),
        "lmax": decoder_cfg.get("lmax", default_lmax),
        "cutoff": cutoff,
        "basis": decoder_cfg.get("basis", p.get("basis", "gaussian")),
        "num_basis": decoder_cfg.get(
            "num_basis",
            p.get("num_basis", p.get("distance_embedding_size", default_num_basis) or default_num_basis),
        ),
        "radial_hidden": decoder_cfg.get("radial_hidden", 100),
        "output_bias_init": p.get("output_bias_init", -6.10),
        "color_hidden": decoder_cfg.get("color_hidden", None),
        "color_dropout": decoder_cfg.get("color_dropout", 0.0),
        "element_physics_trust_router": decoder_cfg.get(
            "element_physics_trust_router", None
        ),
    }


def _charge3net_kwargs(backend: str, cfg: dict, cutoff: float) -> dict:
    p = cfg.get(backend, cfg.get("deepdft_charge3net_official", cfg.get("deepdft_charge3net", {})))
    num_interactions = p.get("num_interactions", 3)
    mul = p.get("mul", p.get("hidden_size", 128))
    lmax = p.get("lmax", 3)
    num_basis = p.get("num_basis", p.get("distance_embedding_size", 10) or 10)
    return {
        "num_interactions": num_interactions,
        "num_neighbors": p.get("num_neighbors", 20),
        "mul": mul,
        "lmax": lmax,
        "cutoff": cutoff,
        "basis": p.get("basis", "gaussian"),
        "num_basis": num_basis,
        "spin": p.get("spin", False),
        "output_bias_init": p.get("output_bias_init", -6.10),
        "field_channels": p.get("field_channels", 32),
        "field_kwargs": _field_kwargs_from_config(p),
        "decoder_kwargs": _decoder_kwargs_from_config(
            p,
            cutoff=cutoff,
            default_num_interactions=int(num_interactions),
            default_mul=int(mul),
            default_lmax=int(lmax),
            default_num_basis=int(num_basis),
            default_num_neighbors=float(p.get("num_neighbors", 20)),
        ),
    }



def make_charge3net_model(backend: str, cfg: dict, cutoff: float):
    if backend in {"deepdft_charge3net", "deepdft_charge3net_official"}:
        return DeepDFTCharge3NetOfficialAdapter(**_charge3net_kwargs(backend, cfg, cutoff))
    raise ValueError(f"Unsupported Charge3Net backend: {backend}")
