# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight integration of the released WCM v2 heads.

The public WCM model contains image and language encoders because it is also a
stand-alone offline critic.  RLinf already runs a VLM for every observation,
so instantiating a second pair of encoders would duplicate a large amount of
compute and, more importantly, would regularize a representation that is not
the representation used by the policy.  This module therefore reuses only the
action-free context trunk, value head, and action-conditioned dynamics from the
released implementation and consumes VLM hidden states directly.

The import is deliberately lazy.  ``WCM_PATH`` is added to ``PYTHONPATH`` by
the embodiment launchers, while keeping the import here lazy means policies
that do not request a WCM value head can still be imported in a minimal RLinf
installation.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn


def _load_wcm_components():
    """Load the encoder-free building blocks from WCM v2.

    Returns:
        ``(ActionFreeContextTrunk, ActionConditionedDynamics, MLP)``.

    Raises:
        ImportError: If the released WCM checkout is not importable.
    """

    try:
        from world_critic.model import (
            ActionConditionedDynamics,
            ActionFreeContextTrunk,
            MLP,
        )
    except ImportError as exc:  # pragma: no cover - exercised on misconfigured hosts
        wcm_path = os.environ.get("WCM_PATH", "<unset>")
        # Launchers normally put WCM_PATH on PYTHONPATH.  Adding it lazily here
        # also makes the adapter usable from notebooks, pytest, and Ray workers
        # whose interpreter was started before the launcher assembled PYTHONPATH.
        if wcm_path not in {"", "<unset>"}:
            candidate = os.path.abspath(
                os.path.expanduser(os.path.expandvars(wcm_path))
            )
            if os.path.isdir(candidate) and candidate not in sys.path:
                sys.path.insert(0, candidate)
                try:
                    from world_critic.model import (
                        ActionConditionedDynamics,
                        ActionFreeContextTrunk,
                        MLP,
                    )
                    return ActionFreeContextTrunk, ActionConditionedDynamics, MLP
                except ImportError:
                    pass
        raise ImportError(
            "WCM v2 is required for the requested value head. Add the released "
            f"WCM checkout (containing world_critic/model.py) to PYTHONPATH; "
            f"currently WCM_PATH={wcm_path!r}."
        ) from exc
    return ActionFreeContextTrunk, ActionConditionedDynamics, MLP


def _compatible_num_heads(latent_dim: int, requested: int) -> int:
    """Choose a valid attention head count for arbitrary VLM widths."""

    requested = max(1, min(int(requested), int(latent_dim)))
    if latent_dim % requested == 0:
        return requested
    for candidate in range(requested, 0, -1):
        if latent_dim % candidate == 0:
            warnings.warn(
                "WCM trunk_heads was adjusted from "
                f"{requested} to {candidate} because latent_dim={latent_dim} "
                "must be divisible by the number of attention heads.",
                RuntimeWarning,
                stacklevel=3,
            )
            return candidate
    return 1


class WCMValueDynamics(nn.Module):
    """WCM v2 context/value/dynamics operating on VLM latents.

    Args:
        input_dim: Width of the VLM hidden state.
        action_dim: Width of one environment action consumed by WCM dynamics.
        latent_dim: Internal WCM width.  Defaults to ``input_dim`` so the VLM
            latent is used directly, as requested by the RL integration.
        max_history: Maximum number of observation latents in the causal trunk.
        trunk_depth: Number of transformer blocks in the WCM context trunk.
        trunk_heads: Requested number of transformer attention heads.
        trunk_mlp_ratio: Feed-forward width multiplier in the context/dynamics
            blocks.
        dropout: Dropout used by WCM v2 modules.
        value_hidden_dim: Hidden width of the WCM value MLP.
        dynamics_depth: Number of gated dynamics blocks.
        action_hidden_dim: Hidden width of the WCM action encoder.
        checkpoint_path: Optional WCM deploy/full checkpoint.  Only keys that
            belong to the encoder-free submodules and have matching shapes are
            loaded; vision/language/SIGReg state is intentionally ignored.
            When the checkpoint contains ``config.data`` action statistics,
            policy adapters can convert raw environment actions to the exact
            WCM training scale through :meth:`prepare_action`.  Checkpoints
            without that metadata retain the policy's normalized-action
            contract.
        dtype: Optional parameter dtype. FP32 is recommended when the head is
            trained jointly with a BF16 VLA backbone.
        fsdp_force_full_precision: Place this head in an independent FSDP unit
            with mixed precision disabled. This is intended for VLA adapters
            whose backbone remains BF16 while WCM uses FP32 master parameters.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        action_dim: int,
        latent_dim: int | None = None,
        max_history: int = 3,
        trunk_depth: int = 6,
        trunk_heads: int = 8,
        trunk_mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        value_hidden_dim: int | None = None,
        dynamics_depth: int = 3,
        action_hidden_dim: int | None = None,
        checkpoint_path: str | None = None,
        action_normalize: bool | None = None,
        action_mean: Sequence[float] | torch.Tensor | None = None,
        action_std: Sequence[float] | torch.Tensor | None = None,
        dtype: torch.dtype | None = None,
        fsdp_force_full_precision: bool = False,
    ) -> None:
        super().__init__()
        input_dim = int(input_dim)
        action_dim = int(action_dim)
        max_history = int(max_history)
        if input_dim < 1:
            raise ValueError(f"input_dim must be positive, got {input_dim}.")
        if action_dim < 1:
            raise ValueError(f"action_dim must be positive, got {action_dim}.")
        if max_history < 1:
            raise ValueError(f"max_history must be positive, got {max_history}.")
        if trunk_depth < 1 or dynamics_depth < 1:
            raise ValueError("trunk_depth and dynamics_depth must be positive.")

        ActionFreeContextTrunk, ActionConditionedDynamics, MLP = _load_wcm_components()

        self.input_dim = int(input_dim)
        self.latent_dim = self.input_dim if latent_dim is None else int(latent_dim)
        self.action_dim = int(action_dim)
        value_hidden_dim = (
            self.latent_dim
            if value_hidden_dim is None
            else int(value_hidden_dim)
        )
        action_hidden_dim = (
            self.latent_dim
            if action_hidden_dim is None
            else int(action_hidden_dim)
        )
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be positive, got {self.latent_dim}.")
        if value_hidden_dim < 1:
            raise ValueError(
                f"value_hidden_dim must be positive, got {value_hidden_dim}."
            )
        if action_hidden_dim < 1:
            raise ValueError(
                f"action_hidden_dim must be positive, got {action_hidden_dim}."
            )
        self.max_history = int(max_history)
        self.trunk_heads = _compatible_num_heads(self.latent_dim, trunk_heads)
        # FSDP integration inspects this opt-in marker and places the complete
        # WCM head in its own full-precision shard.  This is needed for VLA
        # backbones that otherwise apply their BF16 mixed-precision policy to
        # every descendant of the root model.  Keeping the marker opt-in lets
        # existing policies retain their current precision unless their adapter
        # explicitly requests the numerically safer path.
        self._fsdp_force_full_precision = bool(fsdp_force_full_precision)

        # WCM v2 standardizes actions before they reach the dynamics branch.
        # Keep the legacy policy-normalized behavior when no recipe metadata is
        # available, but automatically switch to the checkpoint's action scale
        # when a released WCM artifact provides it.  These are non-persistent
        # buffers because they are metadata, not learned WCM parameters.
        buffer_dtype = dtype or torch.float32
        self.register_buffer(
            "action_mean",
            torch.zeros(self.action_dim, dtype=buffer_dtype),
            persistent=False,
        )
        self.register_buffer(
            "action_std",
            torch.ones(self.action_dim, dtype=buffer_dtype),
            persistent=False,
        )
        self.action_input_mode = "policy"
        if (
            action_normalize is not None
            or action_mean is not None
            or action_std is not None
        ):
            self._set_action_metadata(
                normalize_action=action_normalize,
                action_mean=action_mean,
                action_std=action_std,
                source="constructor",
            )

        # Keep the common case truly latent-preserving.  A projection is only
        # introduced when users explicitly select a different WCM width.
        if self.input_dim == self.latent_dim:
            self.input_projection: nn.Module = nn.Identity()
        else:
            self.input_projection = nn.Sequential(
                nn.LayerNorm(self.input_dim),
                nn.Linear(self.input_dim, self.latent_dim),
            )

        trunk_config = SimpleNamespace(
            max_history=self.max_history,
            latent_dim=self.latent_dim,
            trunk_heads=self.trunk_heads,
            trunk_mlp_ratio=float(trunk_mlp_ratio),
            dropout=float(dropout),
            trunk_depth=int(trunk_depth),
        )
        dynamics_config = SimpleNamespace(
            action_dim=self.action_dim,
            action_hidden_dim=action_hidden_dim,
            latent_dim=self.latent_dim,
            dropout=float(dropout),
            dynamics_depth=int(dynamics_depth),
            trunk_mlp_ratio=float(trunk_mlp_ratio),
        )

        self.context_trunk = ActionFreeContextTrunk(trunk_config)
        self.value_head = MLP(
            self.latent_dim,
            value_hidden_dim,
            1,
            float(dropout),
        )
        self.dynamics = ActionConditionedDynamics(dynamics_config)

        # RLinf's LoRA FSDP auto-wrap policy treats every trainable leaf
        # module as a LoRA candidate unless it explicitly carries
        # ``_to_lora=False``.  WCM is an auxiliary head, not part of the VLM
        # LoRA subtree.  In particular, wrapping its
        # MultiheadAttention.out_proj independently is unsafe because
        # MultiheadAttention reads that weight directly instead of invoking
        # the child module's forward method; a sharded 1-D weight then reaches
        # F.linear and raises ``mat2 must be a matrix``.  Mark every WCM
        # descendant so both PEFT-aware and FSDP-only LoRA policies skip it.
        for submodule in self.modules():
            setattr(submodule, "_to_lora", False)

        if dtype is not None:
            self.to(dtype=dtype)

        if checkpoint_path:
            self.load_compatible_checkpoint(checkpoint_path)

    def _set_action_metadata(
        self,
        *,
        normalize_action: bool | None,
        action_mean: Sequence[float] | torch.Tensor | None,
        action_std: Sequence[float] | torch.Tensor | None,
        source: str,
    ) -> None:
        """Configure the numerical action scale expected by WCM dynamics."""

        if normalize_action is None:
            normalize_action = action_mean is not None or action_std is not None
        if action_mean is None or action_std is None:
            if normalize_action:
                self.action_input_mode = "policy"
                warnings.warn(
                    f"WCM action metadata from {source} requests normalized actions "
                    "but does not include both action_mean and action_std; keeping "
                    "the policy action scale instead.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return
            # An explicit normalize_action=false means that WCM was trained on
            # raw environment actions.  No statistics are needed in that case.
            self.action_input_mode = "raw"
            return

        mean = torch.as_tensor(action_mean, dtype=self.action_mean.dtype)
        std = torch.as_tensor(action_std, dtype=self.action_std.dtype)
        if mean.ndim != 1 or std.ndim != 1:
            raise ValueError(
                "WCM action_mean/action_std must be one-dimensional, got "
                f"{tuple(mean.shape)} and {tuple(std.shape)}."
            )
        if mean.numel() != self.action_dim or std.numel() != self.action_dim:
            raise ValueError(
                "WCM action statistics do not match action_dim: expected "
                f"{self.action_dim}, got {mean.numel()} and {std.numel()}."
            )
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()):
            raise ValueError("WCM action statistics must be finite.")
        if bool((std <= 0).any()):
            raise ValueError("WCM action_std must be strictly positive.")
        self.action_mean.copy_(mean)
        self.action_std.copy_(std)
        self.action_input_mode = "standardized" if normalize_action else "raw"

    @property
    def requires_raw_actions(self) -> bool:
        """Whether callers must provide raw environment actions."""

        return self.action_input_mode != "policy"

    def prepare_action(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Convert raw environment actions to the WCM training scale.

        If no WCM recipe metadata was supplied, this method is intentionally
        unavailable so policy adapters can preserve their historical normalized
        action contract.  When metadata is present, the returned tensor matches
        either the raw-action or z-score convention used to train the checkpoint.
        """

        if raw_action.ndim < 2 or raw_action.shape[-1] != self.action_dim:
            raise ValueError(
                "Expected raw actions with trailing dimension "
                f"{self.action_dim}, got {tuple(raw_action.shape)}."
            )
        if self.action_input_mode == "policy":
            raise RuntimeError(
                "WCM action statistics are unavailable; policy adapters should "
                "keep their normalized action scale."
            )
        if self.action_input_mode == "raw":
            return raw_action
        mean = self.action_mean.to(device=raw_action.device, dtype=raw_action.dtype)
        std = self.action_std.to(device=raw_action.device, dtype=raw_action.dtype)
        return (raw_action - mean) / std

    @staticmethod
    def _checkpoint_action_metadata(payload: Any) -> dict[str, Any] | None:
        """Find WCM data normalization metadata in common checkpoint layouts."""

        if not isinstance(payload, Mapping):
            return None

        candidates: list[Any] = [payload]
        for key in ("config", "cfg", "train_config", "resolved_config"):
            value = payload.get(key)
            if value is not None:
                candidates.append(value)

        for candidate in candidates:
            if isinstance(candidate, Mapping):
                data = candidate.get("data", candidate)
                if isinstance(data, Mapping):
                    keys = {"normalize_action", "action_mean", "action_std"}
                    if keys.intersection(data):
                        return {
                            "normalize_action": data.get("normalize_action"),
                            "action_mean": data.get("action_mean"),
                            "action_std": data.get("action_std"),
                        }
            else:
                data = getattr(candidate, "data", None)
                if data is not None:
                    return {
                        "normalize_action": getattr(data, "normalize_action", None),
                        "action_mean": getattr(data, "action_mean", None),
                        "action_std": getattr(data, "action_std", None),
                    }
        return None

    @staticmethod
    def _causal_valid_mask(
        history: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if history.ndim != 3:
            raise ValueError(f"history must be [B,T,D], got {tuple(history.shape)}")
        if valid_mask is None:
            return torch.ones(
                history.shape[:2], dtype=torch.bool, device=history.device
            )
        if valid_mask.shape != history.shape[:2]:
            raise ValueError(
                "valid_mask must match the history batch/time dimensions: "
                f"{tuple(valid_mask.shape)} != {tuple(history.shape[:2])}."
            )
        valid_mask = valid_mask.to(device=history.device, dtype=torch.bool)
        if not valid_mask.any(dim=1).all():
            raise ValueError(
                "Each WCM history sequence needs at least one valid latent."
            )
        return valid_mask

    def _pack_history(
        self,
        projected: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trim and compact valid history tokens without changing their order.

        RLinf stores recurrent metadata in fixed-size tensors so that rollout
        steps can be stacked.  WCM itself is trained on contiguous windows,
        however, and its learned time embeddings are positional.  Compacting
        the valid tokens here keeps the latest observation at its true relative
        position instead of making a short history look like a full window
        merely because ``max_history`` is larger than the number of valid steps.
        """

        if projected.ndim != 3:
            raise ValueError(
                f"projected history must be [B,T,D], got {tuple(projected.shape)}"
            )
        valid = self._causal_valid_mask(projected, valid_mask)
        if bool(valid.all()) and projected.size(1) <= self.max_history:
            return projected, valid

        lengths = valid.sum(dim=1)
        max_length = int(lengths.max().item())
        # Stable sorting places valid tokens first while preserving temporal
        # order; invalid padding is discarded from the packed sequence.
        order = torch.argsort((~valid).to(torch.int64), dim=1, stable=True)
        order = order[:, :max_length]
        compacted = projected.gather(
            1, order.unsqueeze(-1).expand(-1, -1, projected.size(-1))
        )
        # Truncate per sample after compaction.  A single batch-wide slice
        # would drop valid history from shorter samples whenever another
        # sample has a longer sequence.
        output_length = min(max_length, self.max_history)
        kept_lengths = lengths.clamp_max(self.max_history)
        starts = lengths - kept_lengths
        offsets = torch.arange(output_length, device=projected.device)[None, :]
        indices = starts[:, None] + offsets
        safe_indices = indices.clamp_min(0)
        safe_indices = torch.minimum(
            safe_indices, (lengths - 1).clamp_min(0)[:, None]
        )
        packed = compacted.gather(
            1, safe_indices.unsqueeze(-1).expand(-1, -1, compacted.size(-1))
        )
        packed_mask = offsets < kept_lengths[:, None]
        packed = packed * packed_mask.unsqueeze(-1).to(dtype=packed.dtype)
        return packed, packed_mask

    @staticmethod
    def _gather_last_valid(
        sequence: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Gather each sample's final valid token from a compacted history.

        ``_pack_history`` places valid tokens at the beginning of the sequence
        so learned time embeddings always start at position zero. A minibatch
        can contain episodes with different valid lengths, so the final tensor
        column is not necessarily valid for every sample.
        """

        if sequence.ndim < 2 or valid_mask.ndim != 2:
            raise ValueError(
                "sequence must be [B,T,...] and valid_mask must be [B,T]; "
                f"got {tuple(sequence.shape)} and {tuple(valid_mask.shape)}."
            )
        if sequence.shape[:2] != valid_mask.shape:
            raise ValueError(
                "sequence and valid_mask batch/time dimensions differ: "
                f"{tuple(sequence.shape[:2])} != {tuple(valid_mask.shape)}."
            )
        lengths = valid_mask.to(torch.int64).sum(dim=1)
        if not bool((lengths > 0).all()):
            raise ValueError(
                "Each WCM history sequence needs at least one valid latent."
            )
        indices = lengths - 1
        batch = torch.arange(sequence.size(0), device=sequence.device)
        return sequence[batch, indices]

    def encode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Project a VLM latent into the WCM latent space."""

        if latent.ndim < 2 or latent.shape[-1] != self.input_dim:
            raise ValueError(
                "Expected latent with trailing dimension "
                f"{self.input_dim}, got {tuple(latent.shape)}."
            )
        # Linear/LayerNorm modules carry the desired dtype after ``to``.  Keep
        # input conversion local so callers can retain fp32 observations.
        parameter = next(self.parameters())
        return self.input_projection(
            latent.to(device=parameter.device, dtype=parameter.dtype)
        )

    def context(
        self,
        history: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return projected history and action-free context tokens."""

        projected = self.encode_latent(history)
        projected, valid_mask = self._pack_history(projected, valid_mask)
        context = self.context_trunk(projected, valid_mask)
        return projected, context

    def _context_with_mask(
        self,
        history: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal context path that also returns the compacted validity mask."""

        projected = self.encode_latent(history)
        projected, valid_mask = self._pack_history(projected, valid_mask)
        context = self.context_trunk(projected, valid_mask)
        return projected, context, valid_mask

    def value_from_history(
        self,
        history: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute values without ever consuming an action tensor.

        Returns:
            ``(values, projected_latents, context_tokens)`` with values shaped
            ``[B,T,1]``.
        """

        projected, context = self.context(history, valid_mask)
        values = self.value_head(context)
        return values, projected, context

    def last_value_from_history(
        self,
        history: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the value at each sample's most recent valid observation."""

        projected, context, packed_mask = self._context_with_mask(history, valid_mask)
        values = self.value_head(context)
        return self._gather_last_valid(values, packed_mask), projected, context

    def step(
        self,
        history: torch.Tensor,
        actions: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action-free values followed by one-step dynamics.

        ``value`` is intentionally evaluated before ``actions`` is touched.
        This preserves WCM's action-isolation guarantee and makes the property
        easy to verify with autograd. When ``valid_mask`` contains padding,
        the returned history/context tensors use the compacted time dimension
        (the largest number of valid tokens in the batch); a multi-step action
        tensor must use that same compacted length, while a single action is
        always accepted and is applied to each sample's latest valid token.
        """

        projected, context, packed_mask = self._context_with_mask(history, valid_mask)
        values = self.value_head(context)
        if actions.ndim == 2:
            actions = actions.unsqueeze(1)
        if actions.ndim != 3:
            raise ValueError(
                f"actions must be [B,T,A] or [B,A], got {tuple(actions.shape)}"
            )
        if actions.size(0) != projected.size(0):
            raise ValueError("History and action batch sizes differ.")
        # The dynamics branch is the first consumer of actions.
        if actions.size(1) not in (1, projected.size(1)):
            raise ValueError(
                "History/action time dimensions differ: "
                f"{projected.shape} vs {actions.shape}."
            )
        # The released WCM rollout consumes one action together with the last
        # history token.  Do not broadcast a one-step action over the complete
        # history: doing so changes the learned residual for old observations
        # and makes the adapter disagree with WCM's own rollout path.
        if actions.size(1) == 1 and projected.size(1) != 1:
            current_state = self._gather_last_valid(projected, packed_mask).unsqueeze(1)
            current_context = self._gather_last_valid(context, packed_mask).unsqueeze(1)
        else:
            current_state = projected
            current_context = context
        next_state = self.dynamics(
            current_state_latent=current_state,
            context=current_context,
            actions=actions.to(device=projected.device, dtype=projected.dtype),
        )
        return values, next_state, projected, context

    def value_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Convenience path for one-step VLM-value configurations."""
        if latent.ndim == 2:
            latent = latent.unsqueeze(1)
        elif latent.ndim != 3:
            raise ValueError(
                f"Expected latent [B,D] or [B,T,D], got {tuple(latent.shape)}"
            )
        values, _, _ = self.last_value_from_history(latent)
        return values

    def forward(
        self,
        history: torch.Tensor,
        actions: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate value, dynamics, and the current projected target.

        OFT calls this standard ``nn.Module.forward`` entry point so a nested
        FSDP wrapper can all-gather the complete WCM parameter set before any
        attention or linear layer reads its weights. Calling custom submodule
        methods directly on an FSDP wrapper would bypass those hooks.

        Returns:
            ``(value, next_state, current_target)`` where the target is the
            projected most-recent observed latent and is detached by callers
            before it participates in the dynamics objective.
        """

        projected = self.encode_latent(history)
        projected, packed_mask = self._pack_history(projected, valid_mask)
        current_target = self._gather_last_valid(projected, packed_mask)
        value, next_state, _, _ = self.rollout(history, actions, valid_mask)
        return value, next_state, current_target

    def rollout(
        self,
        history: torch.Tensor,
        actions: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll the WCM dynamics through a sequence of environment actions.

        The released WCM is trained with one environment action per dynamics
        step.  VLA policies emit action chunks, so this method applies the
        chunk autoregressively while recomputing the causal context after each
        predicted latent.  The returned value is the value of the observed
        state *before* any action is consumed; consequently it has no gradient
        path from ``actions``.

        Returns:
            ``(value, final_prediction, history_latents, history_context)``.
            ``value`` is ``[B, 1]`` and ``final_prediction`` is ``[B, D]``.
        """

        if actions.ndim == 2:
            actions = actions.unsqueeze(1)
        if actions.ndim != 3:
            raise ValueError(
                f"actions must be [B,K,A] or [B,A], got {tuple(actions.shape)}"
            )
        if actions.size(-1) != self.action_dim:
            raise ValueError(
                f"Expected action dim {self.action_dim}, got {actions.size(-1)}"
            )
        if actions.size(1) < 1:
            raise ValueError("actions must contain at least one environment step")
        projected, context, current_mask = self._context_with_mask(
            history, valid_mask
        )
        value = self._gather_last_valid(
            self.value_head(context), current_mask
        )
        next_state = self._gather_last_valid(projected, current_mask).unsqueeze(1)
        for step in range(actions.size(1)):
            current_state = self._gather_last_valid(
                projected, current_mask
            ).unsqueeze(1)
            current_context = self._gather_last_valid(
                context, current_mask
            ).unsqueeze(1)
            next_state = self.dynamics(
                current_state_latent=current_state,
                context=current_context,
                actions=actions[:, step : step + 1].to(
                    device=projected.device, dtype=projected.dtype
                ),
            )
            projected = torch.cat([projected, next_state], dim=1)
            current_mask = torch.cat(
                [
                    current_mask,
                    torch.ones(
                        current_mask.shape[0], 1,
                        dtype=torch.bool,
                        device=current_mask.device,
                    ),
                ],
                dim=1,
            )
            projected, current_mask = self._pack_history(projected, current_mask)
            context = self.context_trunk(projected, current_mask)
        return value, next_state[:, 0], projected, context

    def load_compatible_checkpoint(self, checkpoint_path: str) -> None:
        """Load matching WCM head weights while ignoring encoders/SIGReg.

        The released deploy artifact contains the full stand-alone WCM model.
        Its encoder keys are intentionally ignored here.  Shape mismatches are
        also skipped so a checkpoint trained at another latent width remains a
        valid initialization for a VLM with a different hidden size.
        """

        path = Path(os.path.expanduser(os.path.expandvars(str(checkpoint_path))))
        if path.is_dir():
            # Both full-resume and deploy artifacts are accepted.  WCM's
            # launcher writes resume files under ``checkpoints`` while
            # ``deploy.pt`` is written at the output root, so support both
            # layouts and prefer compact deploy artifacts when available. This
            # avoids loading optimizer state into every RLinf worker; encoder
            # tensors in the deploy bundle are still ignored below.
            candidate_paths = [
                path / "deploy.pt",
                path / "checkpoints" / "deploy.pt",
                path / "best.pt",
                path / "checkpoints" / "best.pt",
                path / "last.pt",
                path / "checkpoints" / "last.pt",
            ]
            path = next(
                (candidate for candidate in candidate_paths if candidate.is_file()),
                path,
            )
        if not path.is_file():
            raise FileNotFoundError(f"WCM checkpoint does not exist: {path}")
        path = str(path)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch < 2.6
            payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict):
            state = payload.get("model")
            if state is None:
                state = payload.get("state_dict")
            if state is None:
                state = payload.get("model_state_dict")
            if state is None:
                state = payload
        else:
            state = payload
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported WCM checkpoint payload in {path}")

        action_metadata = self._checkpoint_action_metadata(payload)
        if action_metadata is not None:
            self._set_action_metadata(
                normalize_action=action_metadata.get("normalize_action"),
                action_mean=action_metadata.get("action_mean"),
                action_std=action_metadata.get("action_std"),
                source=f"checkpoint {path}",
            )

        current = self.state_dict()
        compatible: dict[str, Any] = {}
        skipped_encoder = 0
        skipped_mismatch = 0
        partially_loaded = 0
        for key, value in state.items():
            # DDP/FSDP and a few WCM export utilities add a wrapper prefix.
            # Normalize only known wrappers; the released module names remain
            # unchanged, so this cannot accidentally load encoder parameters.
            candidate_keys = [key]
            pending = key
            while True:
                for prefix in ("module.", "model.", "world_critic."):
                    if pending.startswith(prefix):
                        pending = pending[len(prefix) :]
                        candidate_keys.append(pending)
                        break
                else:
                    break
            target_key = next(
                (candidate for candidate in candidate_keys if candidate in current),
                None,
            )
            if (
                target_key is not None
                and torch.is_tensor(value)
                and current[target_key].shape == value.shape
            ):
                compatible[target_key] = value
            elif (
                target_key == "context_trunk.time_embedding"
                and torch.is_tensor(value)
                and value.ndim == current[target_key].ndim == 3
                and value.shape[0] == current[target_key].shape[0]
                and value.shape[2] == current[target_key].shape[2]
            ):
                # WCM v2 checkpoints commonly reserve 16 positions while the
                # RL adapter defaults to the three observations used by the
                # released training recipe.  Reuse the shared prefix instead
                # of discarding the complete learned temporal embedding.
                adapted = current[target_key].clone()
                shared_length = min(value.shape[1], adapted.shape[1])
                adapted[:, :shared_length] = value[:, :shared_length].to(
                    device=adapted.device, dtype=adapted.dtype
                )
                compatible[target_key] = adapted
                partially_loaded += 1
            elif any(
                candidate.startswith(("vision_encoder.", "language_encoder.", "sigreg."))
                for candidate in candidate_keys
            ):
                skipped_encoder += 1
            else:
                skipped_mismatch += 1
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        loaded = len(compatible)
        warnings.warn(
            f"Loaded {loaded} compatible WCM head tensors from {path}; "
            f"partially adapted {partially_loaded} temporal tensors; "
            f"ignored {skipped_encoder} encoder/SIGReg tensors and "
            f"{skipped_mismatch} incompatible tensors, missing {len(missing)} "
            f"adapter tensors and ignoring {len(unexpected)} unexpected tensors.",
            RuntimeWarning,
            stacklevel=2,
        )


def require_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    """Raise a diagnostic error when a WCM boundary tensor is non-finite."""

    if not (tensor.is_floating_point() or tensor.is_complex()):
        return
    finite = torch.isfinite(tensor)
    if bool(finite.all()):
        return

    detached = tensor.detach()
    bad_count = int((~finite).sum().item())
    finite_values = detached[finite]
    if finite_values.numel() == 0:
        finite_range = "no finite values"
    else:
        finite_values = finite_values.float()
        finite_range = (
            f"finite_min={finite_values.min().item():.6g}, "
            f"finite_max={finite_values.max().item():.6g}"
        )
    raise FloatingPointError(
        f"{name} contains {bad_count}/{tensor.numel()} non-finite values "
        f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, {finite_range})."
    )


def wcm_prediction_loss(predicted: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor:
    """Return a per-sample one-step latent MSE compatible with RLinf losses."""

    if predicted is None:
        return target.new_zeros((target.shape[0], 1))
    if predicted.shape != target.shape:
        raise ValueError(
            "WCM prediction/target shapes differ: "
            f"{tuple(predicted.shape)} vs {tuple(target.shape)}"
        )
    # Squaring in BF16/FP16 can overflow even when both latent tensors are
    # individually finite.  RLinf's critic losses are FP32, so compute the
    # reduction in FP32 at this boundary as well.
    error = predicted.float() - target.float()
    return error.square().mean(dim=-1, keepdim=True)
