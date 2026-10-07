"""Charge3Net-style tensor-aware atom-to-probe decoder.

This module keeps backbone blocks separate from the QMField readout.  Backbones
only need to expose atom features with e3nn irreps; the decoder performs
equivariant atom-to-probe message passing and produces the Stage 1 density/color
contract.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from e3nn import o3
from e3nn.math import soft_one_hot_linspace
from e3nn.nn import FullyConnectedNet, Gate
from e3nn.o3 import FullyConnectedTensorProduct, Linear, TensorProduct
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from src.data.layer import cum_offset, pad_and_stack, unpad_and_cat
from src.models.color_head import GradientEnhancedColorHead
from src.models.physics_trust_router import ElementPhysicsTrustRouter


def charge3net_irreps(total_mul: int, lmax: int) -> o3.Irreps:
    """Return the balanced even/odd irreps used by Charge3Net."""

    return o3.Irreps(
        [
            (round(int(total_mul) / (int(lmax) + 1) / (2 * l + 1)), (l, p))
            for l in range(int(lmax) + 1)
            for p in [-1, 1]
        ]
    ).simplify()


def physical_l_irreps(channels: int, lmax: int) -> o3.Irreps:
    """Irreps with parity (-1)^l, matching scalar/vector/tensor fields."""

    return o3.Irreps(
        [(int(channels), (l, 1 if l % 2 == 0 else -1)) for l in range(int(lmax) + 1)]
    ).simplify()


def tp_path_exists(irreps_in1, irreps_in2, ir_out) -> bool:
    irreps_in1 = o3.Irreps(irreps_in1).simplify()
    irreps_in2 = o3.Irreps(irreps_in2).simplify()
    ir_out = o3.Irrep(ir_out)
    for _, ir1 in irreps_in1:
        for _, ir2 in irreps_in2:
            if ir_out in ir1 * ir2:
                return True
    return False


def scatter(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros(dim_size, src.shape[1])
    index = index.reshape(-1, 1).expand_as(src)
    return out.scatter_add_(0, index, src)


class RadialBasis(nn.Module):
    """Normalized e3nn radial basis used by Charge3Net."""

    def __init__(
        self,
        start: float,
        end: float,
        number: int,
        basis: str = "gaussian",
        cutoff: bool = False,
        normalize: bool = True,
        samples: int = 4000,
    ):
        super().__init__()
        self.start = float(start)
        self.end = float(end)
        self.number = int(number)
        self.basis = str(basis)
        self.cutoff = bool(cutoff)
        self.normalize = bool(normalize)
        if self.normalize:
            with torch.no_grad():
                rs = torch.linspace(self.start, self.end, int(samples) + 1)[1:]
                bs = soft_one_hot_linspace(
                    rs, self.start, self.end, self.number, self.basis, self.cutoff
                )
                std, mean = torch.std_mean(bs, dim=0)
            self.register_buffer("mean", mean)
            self.register_buffer("inv_std", torch.reciprocal(std.clamp_min(1e-12)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = soft_one_hot_linspace(
            x, self.start, self.end, self.number, self.basis, self.cutoff
        )
        if self.normalize:
            x = (x - self.mean.to(dtype=x.dtype, device=x.device)) * self.inv_std.to(
                dtype=x.dtype, device=x.device
            )
        return x


class E3OneWayConvolution(nn.Module):
    """Equivariant convolution from atom senders to probe receivers."""

    def __init__(
        self,
        irreps_sender_input,
        irreps_sender_attr,
        irreps_receiver_input,
        irreps_receiver_attr,
        irreps_edge_attr,
        irreps_node_output,
        fc_neurons: Sequence[int],
        num_neighbors: float,
    ):
        super().__init__()
        self.irreps_sender_input = o3.Irreps(irreps_sender_input)
        self.irreps_sender_attr = o3.Irreps(irreps_sender_attr)
        self.irreps_receiver_input = o3.Irreps(irreps_receiver_input)
        self.irreps_receiver_attr = o3.Irreps(irreps_receiver_attr)
        self.irreps_edge_attr = o3.Irreps(irreps_edge_attr)
        self.irreps_node_output = o3.Irreps(irreps_node_output)
        self.num_neighbors = float(num_neighbors)

        self.sc = FullyConnectedTensorProduct(
            self.irreps_receiver_input,
            self.irreps_receiver_attr,
            self.irreps_node_output,
        )
        self.lin1 = FullyConnectedTensorProduct(
            self.irreps_sender_input,
            self.irreps_sender_attr,
            self.irreps_sender_input,
        )

        irreps_mid = []
        instructions = []
        for i, (mul, ir_in) in enumerate(self.irreps_sender_input):
            for j, (_, ir_edge) in enumerate(self.irreps_edge_attr):
                for ir_out in ir_in * ir_edge:
                    if ir_out in self.irreps_node_output or ir_out == o3.Irrep(0, 1):
                        k = len(irreps_mid)
                        irreps_mid.append((mul, ir_out))
                        instructions.append((i, j, k, "uvu", True))
        irreps_mid = o3.Irreps(irreps_mid)
        irreps_mid, p, _ = irreps_mid.sort()
        instructions = [
            (i_1, i_2, p[i_out], mode, train)
            for i_1, i_2, i_out, mode, train in instructions
        ]

        self.tp = TensorProduct(
            self.irreps_sender_input,
            self.irreps_edge_attr,
            irreps_mid,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        self.fc = FullyConnectedNet(
            list(fc_neurons) + [self.tp.weight_numel], torch.nn.functional.silu
        )
        self.lin2 = FullyConnectedTensorProduct(
            irreps_mid,
            self.irreps_receiver_attr,
            self.irreps_node_output,
        )
        self.lin3 = FullyConnectedTensorProduct(
            irreps_mid,
            self.irreps_receiver_attr,
            "0e",
        )

    def forward(
        self,
        sender_input: torch.Tensor,
        sender_attr: torch.Tensor,
        receiver_input: torch.Tensor,
        receiver_attr: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_scalars: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.fc(edge_scalars)
        receiver_self_connection = self.sc(receiver_input, receiver_attr)
        sender_features = self.lin1(sender_input, sender_attr)
        edge_features = self.tp(sender_features[edge_src], edge_attr, weight)
        receiver_features = scatter(
            edge_features, edge_dst, dim_size=receiver_input.shape[0]
        ).div(self.num_neighbors**0.5)
        receiver_conv_out = self.lin2(receiver_features, receiver_attr)
        receiver_angle = 0.1 * self.lin3(receiver_features, receiver_attr)

        cos, sin = receiver_angle.cos(), receiver_angle.sin()
        mask = self.sc.output_mask
        sin = (1 - mask) + sin * mask
        return cos * receiver_self_connection + sin * receiver_conv_out


class TensorAwareProbeDecoder(nn.Module):
    """Unified tensor-aware probe decoder for log-density and color heads."""

    def __init__(
        self,
        atom_irreps_sequence: Sequence[o3.Irreps | str],
        num_interactions: Optional[int] = None,
        num_neighbors: float = 20.0,
        mul: int = 128,
        lmax: int = 3,
        cutoff: float = 4.0,
        basis: str = "gaussian",
        num_basis: int = 10,
        radial_hidden: int = 100,
        output_bias_init: float = -6.10,
        color_hidden: Optional[int] = None,
        color_dropout: float = 0.0,
        element_physics_trust_router: Optional[dict] = None,
    ):
        super().__init__()
        if num_interactions is None:
            num_interactions = len(atom_irreps_sequence)
        if int(num_interactions) <= 0:
            raise ValueError("num_interactions must be positive")
        if len(atom_irreps_sequence) == 1 and int(num_interactions) > 1:
            atom_irreps_sequence = list(atom_irreps_sequence) * int(num_interactions)
        if len(atom_irreps_sequence) != int(num_interactions):
            raise ValueError(
                "atom_irreps_sequence length must match num_interactions "
                f"({len(atom_irreps_sequence)} vs {num_interactions})"
            )

        self.atom_irreps_sequence = [o3.Irreps(ir).simplify() for ir in atom_irreps_sequence]
        self.num_interactions = int(num_interactions)
        self.num_neighbors = float(num_neighbors)
        self.lmax = int(lmax)
        self.cutoff = float(cutoff)
        self.use_checkpoint = False
        self._checkpoint_warmed_layers = [False] * self.num_interactions
        physics_router = dict(element_physics_trust_router or {})
        physics_router_enabled = bool(physics_router.pop("enabled", False))
        self.element_physics_trust_router = (
            ElementPhysicsTrustRouter(physics_router)
            if physics_router_enabled
            else None
        )
        self.basis = RadialBasis(
            start=0.0,
            end=self.cutoff,
            number=int(num_basis),
            basis=str(basis),
            cutoff=False,
            normalize=True,
        )

        irreps_receiver = o3.Irreps("0e")
        irreps_hidden = charge3net_irreps(int(mul), self.lmax)
        irreps_node_attr = o3.Irreps("0e")
        irreps_edge_attr = o3.Irreps.spherical_harmonics(self.lmax)
        fc_neurons = [int(num_basis), int(radial_hidden)]
        act = {1: torch.nn.functional.silu, -1: torch.tanh}
        act_gates = {1: torch.sigmoid, -1: torch.tanh}

        self.convolutions = nn.ModuleList()
        self.gates = nn.ModuleList()
        for atom_irreps in self.atom_irreps_sequence:
            irreps_scalars = o3.Irreps(
                [
                    (mul_i, ir)
                    for mul_i, ir in irreps_hidden
                    if ir.l == 0 and tp_path_exists(irreps_receiver, irreps_edge_attr, ir)
                ]
            ).simplify()
            irreps_gated = o3.Irreps(
                [
                    (mul_i, ir)
                    for mul_i, ir in irreps_hidden
                    if ir.l > 0 and tp_path_exists(irreps_receiver, irreps_edge_attr, ir)
                ]
            ).simplify()
            gate_ir = "0e" if tp_path_exists(irreps_receiver, irreps_edge_attr, "0e") else "0o"
            irreps_gates = o3.Irreps([(mul_i, gate_ir) for mul_i, _ in irreps_gated]).simplify()
            gate = Gate(
                irreps_scalars,
                [act[ir.p] for _, ir in irreps_scalars],
                irreps_gates,
                [act_gates[ir.p] for _, ir in irreps_gates],
                irreps_gated,
            )
            conv = E3OneWayConvolution(
                irreps_sender_input=atom_irreps,
                irreps_sender_attr=irreps_node_attr,
                irreps_receiver_input=irreps_receiver,
                irreps_receiver_attr=irreps_node_attr,
                irreps_edge_attr=irreps_edge_attr,
                irreps_node_output=gate.irreps_in,
                fc_neurons=fc_neurons,
                num_neighbors=self.num_neighbors,
            )
            irreps_receiver = gate.irreps_out
            self.convolutions.append(conv)
            self.gates.append(gate)

        self.probe_irreps = irreps_receiver
        self.density_readout = Linear(self.probe_irreps, "0e")
        # e3nn Linear defaults to no bias. Keep the bias separate so
        # output_bias_init actually affects new runs without changing the
        # e3nn Linear state layout used by existing checkpoints.
        self.log_rho_bias = nn.Parameter(torch.tensor(float(output_bias_init)))

        self.color_scalar_slices = self._irrep_slices(self.probe_irreps, "0e")
        self.color_scalar_dim = sum(s.stop - s.start for s in self.color_scalar_slices)
        if self.color_scalar_dim <= 0:
            raise ValueError(
                "sign head requires at least one 0e scalar channel"
            )
        self.color_vector_chunks = self._vector_odd_chunks(self.probe_irreps)
        self.color_vector_dim = sum(mul for _, mul in self.color_vector_chunks)
        if self.color_vector_dim <= 0:
            raise ValueError(
                "gradient-enhanced sign head requires at least one 1o vector channel"
            )
        self.color_classifier = GradientEnhancedColorHead(
            scalar_dim=self.color_scalar_dim,
            vector_dim=self.color_vector_dim,
            hidden_size=color_hidden,
            bottleneck_size=max(64, self.color_scalar_dim),
            dropout=color_dropout,
        )

    @property
    def needs_probe_grad_for_color(self) -> bool:
        return True

    @staticmethod
    def _irrep_slices(irreps: o3.Irreps, target: str) -> list[slice]:
        target_ir = o3.Irrep(target)
        slices = []
        offset = 0
        for mul, ir in o3.Irreps(irreps):
            width = int(mul) * ir.dim
            if ir == target_ir:
                slices.append(slice(offset, offset + width))
            offset += width
        return slices

    @staticmethod
    def _vector_odd_chunks(irreps: o3.Irreps) -> list[tuple[slice, int]]:
        chunks = []
        offset = 0
        for mul, ir in o3.Irreps(irreps):
            width = int(mul) * ir.dim
            if ir.l == 1 and ir.p == -1:
                chunks.append((slice(offset, offset + width), int(mul)))
            offset += width
        return chunks

    def _scalar_even_features(self, features: torch.Tensor) -> torch.Tensor:
        if len(self.color_scalar_slices) == 1:
            return features[:, self.color_scalar_slices[0]]
        return torch.cat([features[:, s] for s in self.color_scalar_slices], dim=-1)

    def _vector_odd_features(self, features: torch.Tensor) -> torch.Tensor:
        vectors = []
        for slc, mul in self.color_vector_chunks:
            chunk = features[:, slc].reshape(features.shape[0], int(mul), 3)
            vectors.append(chunk.permute(0, 2, 1))
        return torch.cat(vectors, dim=-1)

    @staticmethod
    def _zero_param_dependency(
        ref: torch.Tensor,
        modules: Sequence[Optional[nn.Module]],
    ) -> torch.Tensor:
        zero = ref.new_zeros(())
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                if param.requires_grad:
                    zero = zero + param.reshape(-1)[0].to(dtype=ref.dtype) * ref.new_tensor(0.0)
        return zero

    @staticmethod
    def _probe_edges(input_dict: dict) -> torch.Tensor:
        atom_offset = cum_offset(input_dict["num_nodes"])[:, None, None]
        probe_offset = cum_offset(input_dict["num_probes"])[:, None, None]
        combined_offset = torch.cat([atom_offset, probe_offset], dim=2)
        return unpad_and_cat(
            input_dict["probe_edges"] + combined_offset,
            input_dict["num_probe_edges"],
        ).long()

    @staticmethod
    def _probe_edge_vec(
        atom_xyz: torch.Tensor,
        probe_xyz: torch.Tensor,
        input_dict: dict,
        probe_edges: torch.Tensor,
    ) -> torch.Tensor:
        probe_edges_displacement = unpad_and_cat(
            input_dict["probe_edges_displacement"],
            input_dict["num_probe_edges"],
        )
        cells = input_dict["cell"]
        splits = input_dict["num_probe_edges"]
        unitcell_repeat = torch.repeat_interleave(cells, splits, dim=0)
        displacement = torch.matmul(
            probe_edges_displacement.unsqueeze(1), unitcell_repeat
        ).squeeze(1)
        neigh_pos = atom_xyz[probe_edges[:, 0]]
        neigh_abs_pos = neigh_pos + displacement
        return probe_xyz[probe_edges[:, 1]] - neigh_abs_pos

    def forward(
        self,
        input_dict: dict,
        atom_representations: Sequence[torch.Tensor],
        compute_color: bool = True,
    ) -> dict[str, torch.Tensor]:
        if len(atom_representations) == 1 and self.num_interactions > 1:
            atom_representations = list(atom_representations) * self.num_interactions
        if len(atom_representations) != self.num_interactions:
            raise ValueError(
                "atom_representations length must match decoder num_interactions"
            )

        atom_xyz = unpad_and_cat(input_dict["atom_xyz"], input_dict["num_nodes"])
        probe_xyz = unpad_and_cat(input_dict["probe_xyz"], input_dict["num_probes"])
        probe_edges = self._probe_edges(input_dict)
        probe_edge_vec = self._probe_edge_vec(atom_xyz, probe_xyz, input_dict, probe_edges)
        probe_edge_attr = o3.spherical_harmonics(
            range(self.lmax + 1),
            probe_edge_vec,
            True,
            normalization="component",
        )
        probe_edge_length = probe_edge_vec.norm(dim=1)
        probe_edge_length_embedding = self.basis(probe_edge_length)

        edge_src = probe_edges[:, 0]
        edge_dst = probe_edges[:, 1]
        p_total = int(input_dict["num_probes"].sum().item())
        device = atom_representations[0].device
        dtype = atom_representations[0].dtype
        probes = torch.zeros((p_total, 1), device=device, dtype=dtype)
        probe_attr = probes.new_ones((p_total, 1))
        atom_attr = probes.new_ones((atom_xyz.shape[0], 1))
        probe_edge_attr = probe_edge_attr.to(dtype=dtype)
        probe_edge_length_embedding = probe_edge_length_embedding.to(dtype=dtype)

        for layer_idx, (conv, gate, atom_nodes) in enumerate(zip(
            self.convolutions,
            self.gates,
            atom_representations,
        )):
            def _probe_conv(
                probes_in: torch.Tensor,
                atom_nodes_in: torch.Tensor,
                edge_attr_in: torch.Tensor,
                edge_length_embedding_in: torch.Tensor,
                conv_layer=conv,
            ) -> torch.Tensor:
                return conv_layer(
                    atom_nodes_in,
                    atom_attr,
                    probes_in,
                    probe_attr,
                    edge_src,
                    edge_dst,
                    edge_attr_in,
                    edge_length_embedding_in,
                )

            if self.use_checkpoint and self.training:
                if not self._checkpoint_warmed_layers[layer_idx]:
                    with torch.no_grad():
                        _probe_conv(
                            probes.detach(),
                            atom_nodes.detach(),
                            probe_edge_attr.detach(),
                            probe_edge_length_embedding.detach(),
                        )
                    self._checkpoint_warmed_layers[layer_idx] = True
                with set_checkpoint_early_stop(False):
                    probes = checkpoint(
                        _probe_conv,
                        probes,
                        atom_nodes,
                        probe_edge_attr,
                        probe_edge_length_embedding,
                        use_reentrant=False,
                    )
            else:
                probes = _probe_conv(
                    probes,
                    atom_nodes,
                    probe_edge_attr,
                    probe_edge_length_embedding,
                )
            probes = gate(probes)

        raw_log_rho_nn = self.density_readout(probes).squeeze(-1) + self.log_rho_bias
        log_rho = raw_log_rho_nn
        public_rho = None
        if self.element_physics_trust_router is not None:
            atom_numbers = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])
            log_rho, public_rho = self.element_physics_trust_router.forward_with_public_density(
                raw_log_rho_nn,
                atom_xyz,
                atom_numbers,
                probe_xyz,
                [int(value) for value in input_dict["num_nodes"].tolist()],
                [int(value) for value in input_dict["num_probes"].tolist()],
            )

        color = None
        sign_logit = None
        color_class = None
        if compute_color:
            color_scalar = self._scalar_even_features(probes)
            color_vector = self._vector_odd_features(probes)
            sign_logit = self.color_classifier(
                color_scalar,
                color_vector,
                log_rho,
                probe_xyz,
            )
            log_rho = log_rho + sign_logit.sum().to(dtype=log_rho.dtype) * log_rho.new_tensor(0.0)
            if not self.training:
                color = 2.0 * torch.sigmoid(sign_logit) - 1.0
                color_class = torch.where(
                    sign_logit >= 0,
                    sign_logit.new_tensor(1.0),
                    sign_logit.new_tensor(-1.0),
                )
        else:
            log_rho = log_rho + self._zero_param_dependency(
                log_rho,
                (self.color_classifier,),
            )

        counts = input_dict["num_probes"].detach().cpu().tolist()
        output = {
            "log_rho": pad_and_stack(torch.split(log_rho, counts, dim=0)),
            "raw_log_rho_nn": pad_and_stack(
                torch.split(raw_log_rho_nn, counts, dim=0)
            ),
            "public_rho": pad_and_stack(torch.split(public_rho, counts, dim=0))
            if public_rho is not None
            else None,
            "color": pad_and_stack(torch.split(color, counts, dim=0))
            if color is not None
            else None,
        }
        if sign_logit is not None:
            output["sign_logit"] = pad_and_stack(torch.split(sign_logit, counts, dim=0))
            if color_class is not None:
                output["color_class"] = pad_and_stack(torch.split(color_class, counts, dim=0))
        return output


def painn_irreps_sequence(num_layers: int, hidden_size: int) -> list[o3.Irreps]:
    return [o3.Irreps(f"{int(hidden_size)}x0e + {int(hidden_size)}x1o")] * int(num_layers)


def painn_representations_to_e3(
    atom_scalar: Sequence[torch.Tensor],
    atom_vector: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    reps = []
    for scalar, vector in zip(atom_scalar, atom_vector):
        vector_flat = vector.permute(0, 2, 1).reshape(vector.shape[0], -1)
        reps.append(torch.cat([scalar, vector_flat], dim=-1))
    return reps
