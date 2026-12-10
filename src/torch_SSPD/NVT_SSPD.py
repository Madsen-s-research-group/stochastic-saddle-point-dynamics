"""State of an SSPD ensemble (NVT).

Defines :class:`SSPDStateNVT`, a torch-sim ``MDState`` extended with the
quantities Stochastic Saddle Point Dynamics needs: a per-replica weight vector,
the replica weights derived from it, and bookkeeping for resampling. It also
provides the projection that removes rigid-body (and optionally user-defined)
modes from the weight vector.
"""

import logging
from dataclasses import dataclass

import torch

from torch_sim.integrators.md import MDState

from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class SSPDStateNVT(MDState):
    """State of a batch of SSPD replicas.

    Each system in the batch is one replica of the same atomistic system (same
    atoms, same masses, same number of atoms). Besides the usual ``MDState``
    quantities, every replica carries a weight vector ``Y`` that is propagated with
    the Hessian; the norm of ``Y`` determines the replica's weight in the ensemble.

    The inherited ``MDState`` attributes are ``positions`` [n_atoms, 3],
    ``masses`` [n_atoms], ``cell`` [n_systems, 3, 3], ``pbc``, ``system_idx``
    [n_atoms], ``atomic_numbers`` [n_atoms], ``momenta`` [n_atoms, 3],
    ``energy`` [n_systems] and ``forces`` [n_atoms, 3]; the random generator is
    available as ``state.rng`` (set it to an int to seed it). Momenta are kept for
    compatibility but are not used by the overdamped SSPD dynamics.

    Attributes:
        weight_vector (torch.Tensor): Weight vector ``Y`` per replica,
            shape [n_systems, 3 * n_atoms_per_system].
        weights (torch.Tensor): Normalised replica weights, shape [n_systems],
            non-negative and summing to 1.
        resampling_number (int): Number of resampling events so far (global).
        iteration_counter (int): Number of SSPD steps taken, i.e. steps that were
            not ``overdamped_only`` (global; carried across integration stages).
        tilt_strength (float): Exponent applied to the mass-weighted norm of
            ``Y`` when forming the weights. Larger values steer the ensemble more
            aggressively towards saddle regions (global, default 1.0).
    """

    weight_vector: torch.Tensor
    weights: torch.Tensor
    resampling_number: int = 0
    iteration_counter: int = 0
    tilt_strength: float = 1.0

    _system_attributes = (
        MDState._system_attributes | {"weights", "weight_vector"}  # noqa: SLF001
    )

    _global_attributes = (
        MDState._global_attributes | {"resampling_number", "iteration_counter", "tilt_strength"}  # noqa: SLF001
    )

    def calc_weights(self) -> None:
        """Project rigid modes out of ``weight_vector`` and recompute ``weights``.

        For each replica the translation and rotation are projected out of ``Y``. ``Y`` is then rescaled to its
        pre-projection mass-weighted norm, so the projection does not by itself
        change the weights. The weights are
        ``w_b ∝ ||Y_b||_M ** tilt_strength``, normalised to sum to 1; the
        computation is done in log space and shifted by its maximum for numerical
        stability.

        Updates ``weight_vector`` and ``weights`` in place. Uses the mass vector of
        the first replica for all replicas.
        """
        sm = torch.sqrt(self.masses).repeat_interleave(3).reshape(self.weight_vector.shape)
        old_weights = torch.linalg.norm(sm * self.weight_vector, dim=(1), keepdim=True)
        masses_one = self.masses.view(self.n_systems, -1)[0, :]     # system b
        self.weight_vector = self.project_out_modes_from_Y(R=self.positions.reshape(self.n_systems, -1, 3), Y=self.weight_vector.reshape(self.n_systems, -1, 3),  masses=masses_one).reshape(self.weight_vector.shape)
        new_weights = torch.linalg.norm(sm * self.weight_vector, dim=(1), keepdim=True)
        self.weight_vector = self.weight_vector / new_weights * old_weights # rescaling the lengths of the Y's so that projecting out the translation and rotation does not affect the ESS
        weights = torch.linalg.norm(sm * self.weight_vector, dim=(1)) ** self.tilt_strength
        weights = torch.log(weights)
        weights = torch.exp(weights - torch.max(weights, dim=0).values)
        self.weights = torch.divide(weights, torch.sum(weights))

    def normalize_weight_vector(self) -> None:
        """Rescale each replica's ``weight_vector`` to unit mass-weighted norm.

        A zero vector yields NaNs. Only ``weight_vector`` is modified; call
        :meth:`calc_weights` to refresh ``weights``.
        """
        sm = torch.sqrt(self.masses).repeat_interleave(3).reshape(self.weight_vector.shape)
        self.weight_vector = self.weight_vector / torch.linalg.norm(sm * self.weight_vector, dim=(1),  keepdim=True)


    def ESS(self) -> torch.Tensor:
        """Effective sample size ``1 / sum_b w_b**2`` of the replica weights.

        Returns:
            A 0-d tensor between 1 (one replica carries all the weight) and
            ``n_systems`` (uniform weights).
        """
        return 1. / torch.inner(self.weights, self.weights)

    @staticmethod
    def _rigid_generators(R: torch.Tensor,
                        masses: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Rigid-body modes of each configuration.

        Args:
            R: Positions, shape (B, N, 3).
            masses: Optional atomic masses, shape (N,). If given, rotations are
                taken about the mass-weighted centre of mass, otherwise about the
                geometric centre.

        Returns:
            Tensor of shape (B, N, 3, 6): the three unit translations followed by
            the three infinitesimal rotations about the x, y and z axes. The
            columns are not normalised and not mass-weighted.
        """
        B, N, _ = R.shape
        if masses is None:
            com = R.mean(dim=1, keepdim=True)
        else:
            w = masses.view(1, N, 1)
            com = (w * R).sum(dim=1, keepdim=True) / w.sum()
        Rc = R - com
        gens = []
        eye = torch.eye(3, dtype=R.dtype, device=R.device)
        for k in range(3):                                     # translations
            t = torch.zeros_like(R)
            t[..., k] = 1.0
            gens.append(t)
        for k in range(3):                                     # rotations
            e = eye[k].view(1, 1, 3).expand_as(Rc)
            gens.append(torch.cross(e, Rc, dim=-1))
        return torch.stack(gens, dim=-1)


    def build_generators(self, R: torch.Tensor, masses: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Matrix of the modes that are projected out of the weight vector.

        Args:
            R: Positions, shape (B, N, 3).
            masses: Optional atomic masses, shape (N,). If given, the columns are
                mass-weighted (multiplied by ``sqrt(m)``), matching the
                mass-weighted inner product used for the projection.

        Returns:
            Tensor of shape (B, 3N, k), one (unnormalised) mode per column. By
            default ``k = 6`` (translations and rotations).
        """
        B, N, _ = R.shape
        A = R.new_zeros(B, N, 3, 0)                     # (B, N, 3, k_t)
        A = torch.cat([A, self._rigid_generators(R=R, masses=masses)], dim=-1)
        if masses is not None:
            A = A * masses.sqrt().view(1, N, 1, 1)
        return A.reshape(B, N * 3, A.shape[-1])


    def project_out_modes_from_Y(self, R: torch.Tensor, Y: torch.Tensor,
                masses: Optional[torch.Tensor] = None,
                method: str = "normal", eps: float = 1e-10,
                renormalise: bool = False) -> torch.Tensor:
        """Remove the span of the modes from ``build_generators`` from ``Y``.

        Computes the orthogonal projection of ``Y`` onto the complement of the
        mode subspace, in the mass-weighted inner product if ``masses`` is given.

        Args:
            R: Positions, shape (B, N, 3).
            Y: Vectors to project, shape (B, N, 3).
            masses: Optional atomic masses, shape (N,).
            method: ``"normal"`` solves the normal equations with a relative
                Tikhonov regularisation ``eps`` (fast, but can fail in low precision
                for degenerate geometries such as collinear atoms); ``"svd"`` uses a
                rank-revealing SVD that drops singular values below
                ``eps * s_max``.
            eps: Relative regularisation / rank threshold.
            renormalise: If True, rescale each projected vector to unit norm.

        Returns:
            Projected vectors, shape (B, N, 3), in the same (unweighted)
            coordinates as the input.

        Raises:
            ValueError: If ``R`` and ``Y`` are not both of shape (B, N, 3), or
                ``method`` is neither ``"normal"`` nor ``"svd"``.
        """
        if R.shape != Y.shape or R.dim() != 3 or R.shape[-1] != 3:
            raise ValueError(f"expected R, Y of shape (B, N, 3); "
                            f"got {tuple(R.shape)} and {tuple(Y.shape)}")
        B, N, _ = R.shape
        A = self.build_generators(R=R, masses=masses)   # (B, 3N, k)

        if masses is None:
            Yf = Y.reshape(B, N * 3, 1)
        else:                                                      # mass-weighted
            w = masses.sqrt().view(1, N, 1)
            Yf = (Y * w).reshape(B, N * 3, 1)

        if method == "svd":
            U, S, _ = torch.linalg.svd(A, full_matrices=False)      # (B,3N,k),(B,k)
            keep = (S > eps * S[:, :1].clamp_min(1e-30)).to(A.dtype)
            U = U * keep.unsqueeze(1)
            Yp = Yf - U @ (U.transpose(1, 2) @ Yf)
        elif method == "normal":
            G = A.transpose(1, 2) @ A                               # (B, k, k)
            G = G + eps * torch.diagonal(G, dim1=1, dim2=2).mean(
                dim=1).clamp_min(1e-30).view(B, 1, 1) * torch.eye(
                    G.shape[-1], dtype=A.dtype, device=A.device)
            c = torch.linalg.solve(G, A.transpose(1, 2) @ Yf)       # (B, k, 1)
            Yp = Yf - A @ c
        else:
            raise ValueError("method must be 'normal' or 'svd'")

        Yp = Yp.reshape(B, N, 3)
        if masses is not None:
            Yp = Yp / masses.sqrt().view(1, N, 1)
        if renormalise:
            Yp = Yp / Yp.reshape(B, -1).norm(dim=1).clamp_min(1e-30).view(B, 1, 1)
        return Yp


