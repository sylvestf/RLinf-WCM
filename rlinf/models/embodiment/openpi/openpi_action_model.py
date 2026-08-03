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

import math
import random
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import csv
import os
from datetime import datetime

import jax
import numpy as np
import torch
import torch.nn.functional as F
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.modules.wcm import WCMValueDynamics, wcm_prediction_loss
from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import copy_dict_tensor

@dataclass(frozen=True)
class OpenPi0Config(Pi0Config):
    # config for rl
    config_name: str = "pi0_libero"  # pi0_libero, pi05_libero, pi0_maniskill, pi05_maniskill, pi0_metaworld, pi05_metaworld
    num_images_in_input: int = 2  # number of images in input
    noise_method: str = "flow_sde"  # flow_sde, flow_noise, flow_cps
    # noise config for flow-sde
    noise_level: float = 0.5
    noise_anneal: bool = False
    noise_params: list = field(
        default_factory=lambda: [0.7, 0.3, 400]
    )  # noise_start, noise_end, noise_anneal_steps
    # noise config for flow-noise
    noise_logvar_range: list = field(
        default_factory=lambda: [0.08, 0.16]
    )  # [min_std, max_std]
    # hyper-parameters
    action_chunk: int = 5  # action chunk
    action_env_dim: int = 7  # for environment action dim
    num_steps: int = 10  # denoise steps
    # training config
    train_expert_only: bool = False
    safe_get_logprob: bool = False
    joint_logprob: bool = False  # designed for flow-noise
    double_layer: bool = False  # designed for flow-sde without acceleration
    ignore_last: bool = False  # ignore the last action for noise injection
    # critic
    detach_critic_input: bool = False  # detach critic input with the action expert
    chunk_critic_input: bool = False  # use only the action chunk for critic estimation
    add_value_head: bool = False  # add value head for ppo
    value_after_vlm: bool = False  # value after vlm, pi05 mode
    value_vlm_mode: str = "mean_token"  # last_token, mean_token, first_token
    
    save_trajectory_data: bool = False  # Whether to save trajectory data (state, action, value, image)
    trajectory_save_dir: str = "/tmp/traj"  # Directory to save trajectory data
    save_interval: int = 1  # Save every N steps (1 = every step)

    # ===== WCM critic parameters =====
    # The released WCM head is 384-wide. The adapter projects the
    # action-free VLM latent into this compact width without instantiating a
    # second vision/language encoder.
    wcm_latent_dim: Optional[int] = 384
    wcm_max_history: Optional[int] = 3
    wcm_trunk_depth: int = 6
    wcm_trunk_heads: int = 8
    wcm_trunk_mlp_ratio: float = 4.0
    wcm_dropout: float = 0.1
    wcm_value_hidden_dim: Optional[int] = None
    wcm_dynamics_depth: int = 3
    wcm_action_hidden_dim: Optional[int] = None
    wcm_action_dim: Optional[int] = None
    # Optional override for custom PyTorch Pi backbones whose prefix width is
    # not exposed through the standard PaliGemma config hierarchy.
    wcm_input_dim: Optional[int] = None
    wcm_checkpoint_path: Optional[str] = None

    # ===== DSRL-specific parameters =====
    use_dsrl: bool = False  # Enable DSRL algorithm
    dsrl_state_dim: int = 8  # Raw state dimension for DSRL encoders
    dsrl_action_noise_dim: int = 32  # Noise dimension output by GaussianPolicy
    dsrl_num_q_heads: int = 10  # Number of Q-networks
    dsrl_agg_q: str = "mean"  # Q aggregation method: 'mean' | 'min'
    dsrl_image_latent_dim: int = 64  # Latent dim for lightweight image encoder
    dsrl_state_latent_dim: int = 64  # Hidden dim for state encoder
    dsrl_hidden_dims: tuple = field(
        default_factory=lambda: (128, 128, 128)
    )  # Hidden dims for Q-head and GaussianPolicy

class OpenPi0ForRLActionPrediction(PI0Pytorch, BasePolicy):
    """
    Pi0 model for reinforcement learning action prediction.
    """

    config: OpenPi0Config

    @property
    def _no_split_modules(self) -> list[str]:
        if self.config.train_expert_only:
            no_split_modules = [
                "GemmaDecoderLayer",
                "SiglipVisionEmbeddings",
                "GemmaRMSNorm",
                "GemmaRotaryEmbedding",
            ]
        else:
            no_split_modules = [
                "GemmaMLP",
                "SiglipVisionEmbeddings",
                "GemmaRMSNorm",
                "GemmaRotaryEmbedding",
            ]
        if self.config.noise_method == "flow_noise":
            no_split_modules.append("ExploreNoiseNet")
        return no_split_modules

    @property
    def _no_split_names(self) -> list[str]:
        return [
            "action_in_proj",
            "action_out_proj",
            "lm_head",
            # --pi0 only--
            "state_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            # --pi05 only--
            "time_mlp_in",
            "time_mlp_out",
        ]

    def __init__(
        self,
        config: OpenPi0Config,
    ):
        # Override `sample_actions` to prevent parent class polymorphic call
        sample_actions_func = self.sample_actions
        super().__init__(config)
        self.sample_actions = sample_actions_func
        self.logger = get_logger()
        self.global_step = 0
        # assert
        assert not (self.config.double_layer and self.config.joint_logprob), (
            "double_layer and joint_logprob can not be set at the same time"
        )

        # WCM critic consumes the VLM latent directly; its own encoders and
        # SIGReg loss are intentionally not instantiated in RLinf.
        proj_width = self._infer_vlm_hidden_size()
        self.wcm_vlm_dim = proj_width
        # Encoder-free WCM critic is initialized below when requested.

        # Construct the encoder-free WCM adapter only when values are used.
        if self.config.add_value_head:
            # Pi0 keeps a padded model action width (usually 32) in
            # ``action_dim``.  ``action_env_dim`` is the width of one action
            # actually sent to the environment and is the action schema used
            # by WCM v2's dynamics branch.
            env_action_dim = int(
                getattr(self.config, "action_env_dim", None)
                or self.config.action_dim
            )
            wcm_action_dim = int(self.config.wcm_action_dim or env_action_dim)
            if wcm_action_dim != env_action_dim:
                raise ValueError(
                    "WCM action_dim must match one environment action width; "
                    f"got wcm_action_dim={wcm_action_dim}, "
                    f"action_env_dim={env_action_dim}."
                )
            if wcm_action_dim > int(self.config.action_dim):
                raise ValueError(
                    "action_env_dim cannot exceed the padded Pi action width: "
                "action_env_dim="
                f"{env_action_dim}, action_dim={self.config.action_dim}."
                )
            self.wcm_action_dim = wcm_action_dim
            wcm_latent_dim = (
                384
                if self.config.wcm_latent_dim is None
                else int(self.config.wcm_latent_dim)
            )
            wcm_max_history = (
                3
                if self.config.wcm_max_history is None
                else int(self.config.wcm_max_history)
            )
            self.value_head = WCMValueDynamics(
                input_dim=proj_width,
                action_dim=wcm_action_dim,
                latent_dim=wcm_latent_dim,
                max_history=wcm_max_history,
                trunk_depth=self.config.wcm_trunk_depth,
                trunk_heads=self.config.wcm_trunk_heads,
                trunk_mlp_ratio=self.config.wcm_trunk_mlp_ratio,
                dropout=self.config.wcm_dropout,
                value_hidden_dim=self.config.wcm_value_hidden_dim,
                dynamics_depth=self.config.wcm_dynamics_depth,
                action_hidden_dim=self.config.wcm_action_hidden_dim,
                checkpoint_path=self.config.wcm_checkpoint_path
                or os.environ.get("WCM_CHECKPOINT_PATH")
                or None,
                dtype=torch.bfloat16,
            )
        self.predict_state = None
        self.wcm_history: list[torch.Tensor] = []
        self.predict_loss = []
        # noise head for flow-noise
        if self.config.noise_method == "flow_noise":
            self.noise_head = ExploreNoiseNet(
                in_dim=1024,
                out_dim=self.config.action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=self.config.noise_logvar_range,
                noise_scheduler_type="learn",
            )
            
        # WCM encodes actions inside ``ActionConditionedDynamics``; no
        # legacy fixed-width Embedder is needed here.

        # 初始化 trajectory 保存相关的变量
        if self.config.save_trajectory_data:
            self.trajectory_data = []  # 存储当前 episode 的数据
            self.trajectory_counter = 0
            self.current_episode_id = None
            os.makedirs(self.config.trajectory_save_dir, exist_ok=True)
            self.logger.info(f"Trajectory data will be saved to: {self.config.trajectory_save_dir}")

        # ===== DSRL components initialization =====
        if self.config.use_dsrl:
            from rlinf.models.embodiment.modules.compact_encoders import (
                CompactMultiQHead,
                CompactStateEncoder,
                LightweightImageEncoder64,
            )
            from rlinf.models.embodiment.modules.gaussian_policy import GaussianPolicy

            # Use explicit bfloat16 to match the backbone dtype that will be
            # loaded from the checkpoint later.  At __init__ time the backbone
            # parameters are still float32 (weights are loaded afterwards by
            # safetensors.torch.load_model), so next(self.parameters()).dtype
            # would incorrectly return float32.  Hardcoding bfloat16 here
            # ensures all parameters share a single dtype when FSDP creates
            # its FlatParameter, avoiding the writeback shape-mismatch error.
            _dsrl_dtype = torch.bfloat16

            dsrl_input_dim = (
                self.config.dsrl_state_latent_dim + self.config.dsrl_image_latent_dim
            )  # e.g. 64 + 64 = 128

            self.dsrl_action_noise_net = GaussianPolicy(
                input_dim=dsrl_input_dim,
                output_dim=self.config.dsrl_action_noise_dim,
                hidden_dims=self.config.dsrl_hidden_dims,
                low=None,
                high=None,
                action_horizon=self.config.action_horizon,
            ).to(dtype=_dsrl_dtype)

            self.actor_image_encoder = LightweightImageEncoder64(
                num_images=1,
                latent_dim=self.config.dsrl_image_latent_dim,
                image_size=64,
            ).to(dtype=_dsrl_dtype)
            self.actor_state_encoder = CompactStateEncoder(
                state_dim=self.config.dsrl_state_dim,
                hidden_dim=self.config.dsrl_state_latent_dim,
            ).to(dtype=_dsrl_dtype)
            self.critic_image_encoder = LightweightImageEncoder64(
                num_images=1,
                latent_dim=self.config.dsrl_image_latent_dim,
                image_size=64,
            ).to(dtype=_dsrl_dtype)
            self.critic_state_encoder = CompactStateEncoder(
                state_dim=self.config.dsrl_state_dim,
                hidden_dim=self.config.dsrl_state_latent_dim,
            ).to(dtype=_dsrl_dtype)
            self.q_head = CompactMultiQHead(
                state_dim=self.config.dsrl_state_latent_dim,
                image_dim=self.config.dsrl_image_latent_dim,
                action_dim=self.config.dsrl_action_noise_dim,
                hidden_dims=self.config.dsrl_hidden_dims,
                num_q_heads=self.config.dsrl_num_q_heads,
                output_dim=1,
            ).to(dtype=_dsrl_dtype)

        for name, module in self.named_modules():
            # Set _fsdp_wrap_name to the last part of the path (e.g., "model.action_in_proj" -> "action_in_proj")
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

    def _infer_vlm_hidden_size(self) -> int:
        """Infer the hidden width used by the active pi VLM backbone."""

        configured = getattr(self.config, "wcm_input_dim", None)
        if configured is not None:
            configured = int(configured)
            if configured < 1:
                raise ValueError(f"wcm_input_dim must be positive, got {configured}.")
            return configured

        backbone = getattr(self, "paligemma_with_expert", None)
        # ``prefix_output`` is emitted by PaliGemma, not by the action expert.
        # Check that exact module first; generic ``backbone.config`` fallbacks
        # can otherwise accidentally report the expert's (usually 1024-wide)
        # hidden size for a Pi0 model whose VLM prefix is 2048-wide.
        candidates = [
            getattr(
                getattr(
                    getattr(backbone, "paligemma", None),
                    "language_model",
                    None,
                ),
                "config",
                None,
            ),
            getattr(
                getattr(getattr(backbone, "paligemma", None), "config", None),
                "text_config",
                None,
            ),
            getattr(self.config, "hidden_size", None),
            getattr(getattr(backbone, "config", None), "hidden_size", None),
            getattr(getattr(getattr(backbone, "paligemma", None), "config", None), "hidden_size", None),
            getattr(
                getattr(
                    getattr(backbone, "paligemma", None), "language_model", None
                ),
                "config",
                None,
            ),
            getattr(getattr(getattr(backbone, "gemma_expert", None), "config", None), "hidden_size", None),
            getattr(
                getattr(
                    getattr(getattr(backbone, "gemma_expert", None), "model", None),
                    "config",
                    None,
                ),
                "hidden_size",
                None,
            ),
        ]
        for candidate in candidates:
            if candidate is None:
                continue
            if isinstance(candidate, int):
                return int(candidate)
            for attr in ("hidden_size", "projection_dim", "embed_dim"):
                value = getattr(candidate, attr, None)
                if value is not None:
                    return int(value)
            nested = getattr(candidate, "config", None)
            if nested is not None:
                value = getattr(nested, "hidden_size", None)
                if value is not None:
                    return int(value)
        # Both released Pi backbones use a 2048-wide PaliGemma prefix. Keep
        # this fallback only for lightweight test doubles that omit configs.
        return 2048

    def set_global_step(self, global_step):
        self.global_step = global_step

    def clear_predict_loss(self):
        self.predict_loss = []

    def clear_predict_state(self):
        self.predict_state = None
        self.wcm_history = []

    def _pool_prefix_latent(
        self,
        prefix_output: torch.Tensor,
        prefix_pad_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool action-free pi prefix tokens into one VLM state latent."""

        if prefix_output.ndim != 3:
            raise ValueError(
                f"Expected pi prefix hidden states [B,L,D], got {tuple(prefix_output.shape)}"
            )
        if hasattr(self, "wcm_vlm_dim") and prefix_output.shape[-1] != self.wcm_vlm_dim:
            raise ValueError(
                "The active Pi prefix width does not match the WCM adapter input: "
                f"got {prefix_output.shape[-1]}, expected {self.wcm_vlm_dim}. "
                "Set openpi.wcm_input_dim for a custom backbone."
            )
        if prefix_pad_masks is None:
            valid = torch.ones(
                prefix_output.shape[:2], dtype=torch.bool, device=prefix_output.device
            )
        else:
            if prefix_pad_masks.shape != prefix_output.shape[:2]:
                raise ValueError(
                    "prefix_pad_masks must match prefix hidden states: "
                    f"{tuple(prefix_pad_masks.shape)} != {tuple(prefix_output.shape[:2])}"
                )
            valid = prefix_pad_masks.to(device=prefix_output.device, dtype=torch.bool)
        if not valid.any(dim=1).all():
            raise ValueError("Every pi prefix must contain at least one valid token.")

        mode = getattr(self.config, "value_vlm_mode", "mean_token")
        if mode == "first_token":
            first = valid.to(torch.int64).argmax(dim=1)
            return prefix_output[torch.arange(prefix_output.shape[0], device=prefix_output.device), first]
        if mode == "last_token":
            positions = torch.arange(prefix_output.shape[1], device=prefix_output.device)
            last = (valid * positions).argmax(dim=1)
            return prefix_output[torch.arange(prefix_output.shape[0], device=prefix_output.device), last]
        if mode != "mean_token":
            raise ValueError(f"Unsupported value_vlm_mode={mode!r}")
        weights = valid.unsqueeze(-1).to(dtype=prefix_output.dtype)
        return (prefix_output * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)

    def _prepare_wcm_history(
        self, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append one latent and return a fixed-shape history plus valid mask."""

        if not hasattr(self, "value_head"):
            return latent.unsqueeze(1), torch.ones(
                latent.shape[0], 1, dtype=torch.bool, device=latent.device
            )
        if self.config.detach_critic_input:
            latent = latent.detach()
        if self.wcm_history and (
            self.wcm_history[-1].shape != latent.shape
            or self.wcm_history[-1].device != latent.device
        ):
            self.wcm_history = []
        self.wcm_history.append(latent)
        self.wcm_history = self.wcm_history[-self.value_head.max_history :]
        history = latent.new_zeros(
            latent.shape[0], self.value_head.max_history, latent.shape[-1]
        )
        valid = torch.zeros(
            latent.shape[0], self.value_head.max_history,
            dtype=torch.bool,
            device=latent.device,
        )
        length = len(self.wcm_history)
        history[:, -length:] = torch.stack(self.wcm_history, dim=1)
        valid[:, -length:] = True
        return history, valid

    def _prepare_wcm_actions(self, action: torch.Tensor) -> torch.Tensor:
        """Return a VLA action chunk as ``[B,K,environment_action_dim]``."""

        if action.ndim == 2:
            width = action.shape[-1]
            model_width = int(self.config.action_dim)
            env_width = int(self.wcm_action_dim)
            # Pi's denoiser emits the padded model width.  Replay buffers and
            # lightweight callers may already provide environment-width
            # actions, so accept both representations explicitly.
            if width % model_width == 0:
                action = action.reshape(action.shape[0], -1, model_width)[..., :env_width]
            elif width % env_width == 0:
                action = action.reshape(action.shape[0], -1, env_width)
            elif width >= model_width:
                action = action[:, :model_width].reshape(
                    action.shape[0], 1, model_width
                )[..., :env_width]
            else:
                raise ValueError(
                    "Flattened Pi action width must be divisible by either the "
                    f"padded width {model_width} or environment width {env_width}; "
                    f"got {tuple(action.shape)}."
                )
        elif action.ndim == 3:
            if action.shape[-1] == self.wcm_action_dim:
                pass
            elif action.shape[-1] == int(self.config.action_dim):
                action = action[..., : self.wcm_action_dim]
            else:
                raise ValueError(
                    "Expected Pi action chunk with either the padded model width "
                    f"{self.config.action_dim} or environment width {self.wcm_action_dim}; "
                    f"got {tuple(action.shape)}."
                )
        else:
            raise ValueError(
                "Expected action chunk [B,K,A] with the environment action width; "
                f"got {tuple(action.shape)}."
            )
        # The diffusion head may predict a longer ``action_horizon`` than the
        # environment executes (``action_chunk``).  Roll WCM only through the
        # executed prefix so values and next-state targets do not depend on
        # actions that are discarded by ``output_transform``.
        return action[:, : int(self.config.action_chunk)]

    def _wcm_action_input(
        self,
        normalized_action: torch.Tensor,
        *,
        raw_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map Pi actions to the numerical scale used by WCM v2.

        OpenPI's diffusion state is normalized for the policy.  When a released
        WCM checkpoint carries action statistics, invert only OpenPI's action
        normalization before applying WCM's raw or z-score convention.  This
        deliberately does not run ``AbsoluteActions``: WCM is trained on the
        dataset action field, before environment-specific post-processing.
        """

        policy_actions = self._prepare_wcm_actions(normalized_action)
        if not self.value_head.requires_raw_actions:
            return policy_actions
        if raw_action is None:
            raw_action = self._invert_policy_action_normalization(policy_actions)
            if raw_action is None:
                warnings.warn(
                    "OpenPI norm statistics are unavailable while WCM action "
                    "statistics are active; passing policy actions unchanged.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                raw_action = policy_actions
        else:
            raw_action = raw_action.to(
                device=policy_actions.device, dtype=policy_actions.dtype
            )
        return self.value_head.prepare_action(self._prepare_wcm_actions(raw_action))

    def _invert_policy_action_normalization(
        self, policy_actions: torch.Tensor
    ) -> torch.Tensor | None:
        """Undo OpenPI normalization without applying environment transforms.

        WCM is trained on the dataset action field.  In particular, this
        must happen before output transforms such as ``AbsoluteActions`` that
        are only needed by the environment-facing policy interface.
        """

        stats = getattr(self, "wcm_policy_norm_stats", None)
        if stats is None:
            return None

        # OpenPI has used both ``dict[str, NormStats]`` and plain mappings in
        # released checkpoints.  ``NormStats`` itself is a small dataclass in
        # some versions, so do not require the nested action statistics to be
        # a Mapping.  Keeping this normalization boundary permissive makes the
        # WCM adapter independent of the exact OpenPI checkpoint serializer.
        if isinstance(stats, Mapping):
            action_stats = stats.get("actions", stats.get("action", stats))
        else:
            action_stats = getattr(stats, "actions", None)
            if action_stats is None:
                action_stats = stats

        def stat(name: str) -> Any:
            if isinstance(action_stats, Mapping):
                return action_stats.get(name)
            return getattr(action_stats, name, None)

        use_quantiles = bool(getattr(self, "wcm_policy_use_quantile_norm", False))
        if (
            not use_quantiles
            and (stat("mean") is None or stat("std") is None)
            and stat("q01") is not None
            and stat("q99") is not None
        ):
            # Some checkpoints persist only quantiles even when the config
            # does not expose the normalization mode.
            use_quantiles = True
        if use_quantiles:
            low = stat("q01")
            high = stat("q99")
            if low is None or high is None:
                raise ValueError(
                    "OpenPI quantile normalization requires action q01/q99 "
                    "statistics."
                )
            low = self._expand_policy_action_stat(low, policy_actions)
            high = self._expand_policy_action_stat(high, policy_actions)
            converted = 0.5 * (policy_actions + 1) * (high - low) + low
        else:
            mean = stat("mean")
            std = stat("std")
            if mean is None or std is None:
                raise ValueError(
                    "OpenPI standard normalization requires action mean/std "
                    "statistics."
                )
            mean = self._expand_policy_action_stat(mean, policy_actions)
            std = self._expand_policy_action_stat(std, policy_actions)
            converted = policy_actions * std + mean
        mask = stat("mask")
        if mask is None:
            return converted
        valid = self._expand_policy_action_stat(mask, policy_actions).bool()
        return torch.where(valid, converted, policy_actions)

    @staticmethod
    def _expand_policy_action_stat(
        stat: Any,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast an OpenPI action statistic to ``action``'s last width."""

        tensor = torch.as_tensor(
            stat, device=action.device, dtype=action.dtype
        ).flatten()
        width = action.shape[-1]
        if tensor.numel() == 1:
            return tensor.reshape((1,) * (action.ndim - 1) + (1,))
        if tensor.numel() != width:
            if width % tensor.numel() != 0:
                raise ValueError(
                    "OpenPI action statistics do not match the WCM action width: "
                    f"{tensor.numel()} vs {width}."
                )
            tensor = tensor.repeat(width // tensor.numel())
        return tensor.reshape((1,) * (action.ndim - 1) + (width,))

    def _wcm_forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor | None,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        *,
        calculate_dynamics: bool = True,
        track_rollout_state: bool = False,
        raw_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the WCM value branch and (optionally) one-step dynamics."""

        if not hasattr(self, "value_head"):
            zeros = latent.new_zeros((latent.shape[0], 1))
            return zeros, zeros
        if history is None:
            history = latent.unsqueeze(1)
            history_mask = torch.ones(
                history.shape[:2], dtype=torch.bool, device=history.device
            )
        elif history_mask is None:
            history_mask = torch.ones(
                history.shape[:2], dtype=torch.bool, device=history.device
            )
        if self.config.detach_critic_input:
            history = history.detach()
        if calculate_dynamics and action is not None:
            values, predicted, _, _ = self.value_head.rollout(
                history,
                self._wcm_action_input(
                    action,
                    raw_action=raw_action,
                ),
                valid_mask=history_mask,
            )
            target = self.value_head.encode_latent(latent).detach()
            previous_prediction = self.predict_state if track_rollout_state else None
            if previous_prediction is not None and (
                previous_prediction.shape != target.shape
                or previous_prediction.device != target.device
            ):
                previous_prediction = None
            prediction_loss = wcm_prediction_loss(previous_prediction, target)
            if track_rollout_state:
                self.predict_state = predicted.detach()
        else:
            values, projected, _ = self.value_head.last_value_from_history(
                history, history_mask
            )
            prediction_loss = projected.new_zeros((projected.shape[0], 1))
        # Keep the RLinf value contract two-dimensional ([B, 1]); callers that
        # need a scalar per sample can remove the trailing singleton explicitly.
        value_output = values
        return value_output, prediction_loss
        
    def save_trajectory_step(self, obs_image, state, action, value, task_description, step=0, episode_id=0):
        """保存单个轨迹步骤的数据"""
        if not self.config.save_trajectory_data:
            return
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_task_name = task_description.replace(" ", "_").replace("/", "_")
        filename_base = f"{safe_task_name}_{timestamp}"
        
        # 保存图像
        if obs_image is not None:
            from PIL import Image
            img_path = os.path.join(self.config.trajectory_save_dir, f"{filename_base}.png")
            if isinstance(obs_image, np.ndarray):
                img = Image.fromarray(obs_image.astype(np.uint8))
                img.save(img_path)
            elif isinstance(obs_image, torch.Tensor):
                img_array = obs_image.detach().cpu().numpy()
                if img_array.shape[0] == 3:  # CHW format
                    img_array = img_array.transpose(1, 2, 0)
                img_array = ((img_array + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(img_array)
                img.save(img_path)
        
        # 保存 state
        state_path = os.path.join(self.config.trajectory_save_dir, f"{filename_base}_state.npy")
        np.save(state_path, state)
        
        # 保存 action
        action_path = os.path.join(self.config.trajectory_save_dir, f"{filename_base}_action.npy")
        np.save(action_path, action)
        
        # 记录到 CSV
        csv_path = os.path.join(self.config.trajectory_save_dir, "trajectory_data.csv")
        file_exists = os.path.exists(csv_path)
        
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                # 写入表头
                writer.writerow([
                    'episode_id', 'step', 'timestamp', 'task_description',
                    'image_path', 'state_path', 'action_path', 'value',
                    'state_x', 'state_y', 'state_z',  # 前3维 state
                    'action_x', 'action_y', 'action_z', 'action_rot', 'action_gripper'  # 前几维 action
                ])
            
            # 准备数据
            state_flat = state.flatten() if isinstance(state, np.ndarray) else np.array(state).flatten()
            action_flat = action.flatten() if isinstance(action, np.ndarray) else np.array(action).flatten()
            
            writer.writerow([
                episode_id,
                step,
                timestamp,
                task_description,
                f"{filename_base}.png",
                f"{filename_base}_state.npy",
                f"{filename_base}_action.npy",
                value if isinstance(value, (int, float)) else float(value),
                state_flat[0] if len(state_flat) > 0 else 0,
                state_flat[1] if len(state_flat) > 1 else 0,
                state_flat[2] if len(state_flat) > 2 else 0,
                action_flat[0] if len(action_flat) > 0 else 0,
                action_flat[1] if len(action_flat) > 1 else 0,
                action_flat[2] if len(action_flat) > 2 else 0,
                action_flat[3] if len(action_flat) > 3 else 0,
                action_flat[6] if len(action_flat) > 6 else 0,  # gripper
            ])
    
    def clear_trajectory_data(self):
        """清理当前 episode 的数据"""
        self.trajectory_data = []

    def setup_wrappers(
        self,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
    ):
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)

    def input_transform(self, obs: dict, transpose=True):
        inputs = jax.tree.map(lambda x: x, obs)
        # process input
        first_process = "prompt" in inputs.keys()
        if first_process:
            inputs.pop("prompt")
        else:
            inputs = {key: inputs[key] for key in inputs.keys() if "/" in key}

        # tensor -> numpy
        inputs = jax.tree.map(
            lambda x: np.asarray(x.detach().cpu()) if torch.is_tensor(x) else x, inputs
        )
        batch_size = next(v.shape[0] for v in inputs.values() if hasattr(v, "shape"))
        # split & transform
        transformed_samples = []
        for i in range(batch_size):
            sample = jax.tree.map(lambda x: x[i], inputs)
            if transpose:
                # convert from [3,256,256] -> [256,256,3]
                sample = jax.tree.map(
                    lambda x: (
                        x.transpose(1, 2, 0) if len(x.shape) == 3 and transpose else x
                    ),
                    sample,
                )
            else:
                sample = jax.tree.map(lambda x: x if len(x.shape) == 3 else x, sample)
            if first_process:
                sample["prompt"] = obs["prompt"][i]
            else:
                sample["prompt"] = "xxxx"
            transformed_sample = self._input_transform(sample)
            transformed_samples.append(transformed_sample)
        # recombine
        inputs = jax.tree.map(
            lambda *torch_arr: torch.from_numpy(np.asarray(torch_arr).copy()),
            *transformed_samples,
        )
        # inputs = jax.tree.map(lambda *x: torch.stack(x, axis=0), inputs)
        if not first_process:
            inputs["tokenized_prompt"] = obs["tokenized_prompt"]
            inputs["tokenized_prompt_mask"] = obs["tokenized_prompt_mask"]
        return inputs

    def output_transform(self, outputs):
        # split & transform
        batch_size = outputs["actions"].shape[0]
        transformed_samples = []
        for i in range(batch_size):
            sample = jax.tree.map(lambda x: np.asarray(x[i].detach().cpu()), outputs)
            sample = self._output_transform(sample)
            transformed_samples.append(sample)
        # recombine
        outputs = jax.tree.map(
            lambda *torch_arr: torch.from_numpy(np.asarray(torch_arr).copy()),
            *transformed_samples,
        )
        outputs["actions"] = outputs["actions"][:, : self.config.action_chunk]
        return outputs

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        elif forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        elif forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        else:
            raise NotImplementedError

    def sft_forward(self, data, **kwargs):
        if hasattr(self, "gradient_checkpointing_disable"):
            self.gradient_checkpointing_disable()
        observation = data["observation"]
        actions = data["actions"]
        return super().forward(observation, actions)

    def prepare_dagger_sft_batch(self, batch):
        """Prepare replay-buffer samples for DAgger SFT updates."""
        device = next(self.parameters()).device
        obs_dict = {}
        obs_prefix_keys = [k for k in batch.keys() if k.startswith("observation/")]
        for key in obs_prefix_keys:
            obs_dict[key] = batch[key]
        if "tokenized_prompt" in batch:
            obs_dict["tokenized_prompt"] = batch["tokenized_prompt"]
        if "tokenized_prompt_mask" in batch:
            obs_dict["tokenized_prompt_mask"] = batch["tokenized_prompt_mask"]

        bsz = batch["action"].shape[0]
        if "model_action" in batch:
            actions = (
                batch["model_action"]
                .reshape(bsz, self.config.action_horizon, self.config.action_dim)
                .clone()
            )
            processed_obs = self.input_transform(obs_dict, transpose=False)
            processed_obs = self.precision_processor(processed_obs)
            observation = _model.Observation.from_dict(processed_obs)
        else:
            obs_dict["actions"] = batch["action"].reshape(
                bsz, self.config.action_chunk, -1
            )
            if obs_dict["actions"].shape[2] < self.config.action_dim:
                padding_action_dim = torch.zeros(
                    bsz,
                    obs_dict["actions"].shape[1],
                    self.config.action_dim - obs_dict["actions"].shape[2],
                    device=obs_dict["actions"].device,
                )
                obs_dict["actions"] = torch.cat(
                    [obs_dict["actions"], padding_action_dim], dim=2
                )
            if obs_dict["actions"].shape[1] < self.config.action_horizon:
                padding_action_chunk = torch.zeros(
                    bsz,
                    self.config.action_horizon - obs_dict["actions"].shape[1],
                    self.config.action_dim,
                    device=obs_dict["actions"].device,
                )
                obs_dict["actions"] = torch.cat(
                    [obs_dict["actions"], padding_action_chunk], dim=1
                )
            obs_dict["prompt"] = ["empty" for _ in range(bsz)]
            processed_obs = self.input_transform(obs_dict, transpose=False)
            if "tokenized_prompt" in batch:
                processed_obs["tokenized_prompt"] = batch["tokenized_prompt"]
            if "tokenized_prompt_mask" in batch:
                processed_obs["tokenized_prompt_mask"] = batch["tokenized_prompt_mask"]
            processed_obs = self.precision_processor(processed_obs)
            observation = _model.Observation.from_dict(processed_obs)
            actions = processed_obs["actions"].clone()
            processed_obs.pop("actions")

        observation = jax.tree.map(
            lambda x: torch.as_tensor(x, device=device).contiguous().clone(),
            observation,
        )
        return {
            "observation": observation,
            "actions": actions.to(torch.float32).to(device),
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, Any]:
        # get kwargs
        compute_values = kwargs.get("compute_values", False)
        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]
        wcm_latent = forward_inputs.get("wcm_latent")
        wcm_history = forward_inputs.get("wcm_history")
        wcm_history_mask = forward_inputs.get("wcm_history_mask")
        wcm_action = forward_inputs.get("wcm_action")
        model_forward_inputs = {
            key: value
            for key, value in forward_inputs.items()
            if key
            not in {"wcm_latent", "wcm_history", "wcm_history_mask", "wcm_action"}
        }
        # input transform
        observation = self.input_transform(model_forward_inputs, transpose=False)
        observation = _model.Observation.from_dict(observation)
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        # transfer to device
        device = chains.device
        images = [img.to(device) for img in images]
        img_masks = [img_mask.to(device) for img_mask in img_masks]
        state = state.to(device)
        # get log prob
        log_probs, value_t, entropy, predict_loss = self.get_log_prob_value(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            chains,
            denoise_inds,
            compute_values,
            wcm_latent=wcm_latent,
            wcm_history=wcm_history,
            wcm_history_mask=wcm_history_mask,
            wcm_action=wcm_action,
        )
        log_probs = log_probs[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        entropy = entropy[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        # post process
        log_probs = log_probs.mean(dim=1)
        entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[
            :, None
        ]  # [:,None] to align with loss-mask shape
        value_t = value_t.mean(dim=-1, keepdim=False)
        return {
            "logprobs": log_probs,
            "values": value_t,
            "entropy": entropy,
            "predict_loss": predict_loss, # [bs, 1]
        }

    def obs_processor(self, env_obs):
        # base observation
        processed_obs = {
            "observation/image": env_obs["main_images"],
            "prompt": env_obs["task_descriptions"],
        }
        # state observation
        if "calvin" in self.config.config_name:
            state = env_obs["states"]
            processed_obs["observation/state_ee_pos"] = state[:, :3]
            processed_obs["observation/state_ee_rot"] = state[:, 3:6]
            processed_obs["observation/state_gripper"] = state[:, 6:7]
        else:
            processed_obs["observation/state"] = env_obs["states"]
        # wrist image observation
        if env_obs["wrist_images"] is not None:
            processed_obs["observation/wrist_image"] = env_obs["wrist_images"]
        # extra view image observation
        if env_obs["extra_view_images"] is not None:
            processed_obs["observation/extra_view_image"] = env_obs["extra_view_images"]
        # store used keys
        return processed_obs

    def precision_processor(self, processed_obs):
        device = next(self.parameters()).device
        for key, value in processed_obs.items():
            if isinstance(value, list):
                processed_obs[key] = [
                    item.to(device=device).contiguous()
                    if torch.is_tensor(item)
                    else item
                    for item in value
                ]
            elif torch.is_tensor(value):
                processed_obs[key] = value.to(device=device).contiguous()
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    processed_obs[key][sub_key] = sub_value.to(
                        device=device
                    ).contiguous()
        return processed_obs

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        to_process_obs = self.obs_processor(env_obs)  # env obs -> policy input obs
        processed_obs = self.input_transform(
            to_process_obs, transpose=False
        )  # policy input obs -> model input obs
        processed_obs = self.precision_processor(
            processed_obs
        )  # obs precision processor
        observation = _model.Observation.from_dict(processed_obs)
        
        # 获取当前 episode 信息（如果有）
        if self.config.save_trajectory_data:
            episode_id = kwargs.get('episode_id', self.trajectory_counter)
            step = kwargs.get('step', len(self.trajectory_data))
            task_description = to_process_obs.get('prompt', ['unknown'])[0] if isinstance(to_process_obs.get('prompt'), list) else to_process_obs.get('prompt', 'unknown')

        is_dsrl_active = self.config.use_dsrl
        if is_dsrl_active:
            # DSRL mode (both train and eval)

            # Step 1: SAC agent outputs noise
            dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}

            noise_actions, noise_logprob, _ = self.sac_forward(
                dsrl_obs, train=False, mode=mode
            )

            # Step 2: Use noise to sample actual actions from diffusion model
            outputs = self.sample_actions(
                observation,
                noise=noise_actions,
                mode="eval",
                compute_values=compute_values,
            )

            # Step 3: Extract actual actions for environment interaction
            real_actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"]

            # Return actual actions to environment, but forward_inputs stores noise.
            actions = real_actions
            prev_logprobs = noise_logprob  # SAC noise logprob
            prev_values = outputs.get("prev_values")
            forward_action = noise_actions  # Used for SAC training
            
            if self.config.save_trajectory_data:
                value = prev_values[0].item() if prev_values is not None else None

        else:
            # Non-DSRL or eval mode
            outputs = self.sample_actions(
                observation, mode=mode, compute_values=compute_values
            )
            actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"]
            prev_logprobs = outputs["prev_logprobs"]
            prev_values = outputs["prev_values"]
            forward_action = None
            
            if self.config.save_trajectory_data:
                value = prev_values[0].item() if prev_values is not None else None

        # ========== 保存轨迹数据 ==========
        if self.config.save_trajectory_data:
            # 只在 eval 模式下保存数据
            # 获取原始图像（用于保存）
            raw_image = env_obs.get("main_images")
            if raw_image is not None:
                # 如果是 tensor，转换为 numpy
                if torch.is_tensor(raw_image):
                    raw_image = raw_image.detach().cpu().numpy()
                # 如果是 batch，取第一个
                if len(raw_image.shape) == 4:
                    raw_image = raw_image[0]
                # 如果是 CHW，转换为 HWC
                if raw_image.shape[0] == 3:
                    raw_image = raw_image.transpose(1, 2, 0)
                # 归一化到 [0, 255]
                if raw_image.max() <= 1.0:
                    raw_image = (raw_image * 255).astype(np.uint8)
                else:
                    raw_image = raw_image.astype(np.uint8)
            
            # 获取 state
            state = observation.state.detach().cpu().numpy()
            if len(state.shape) == 2:
                state = state[0]  # 取第一个 batch
            
            # 获取 action
            action = actions[0].detach().cpu().numpy() if len(actions.shape) == 2 else actions.detach().cpu().numpy()
            
            # 保存数据
            self.save_trajectory_step(
                obs_image=raw_image,
                state=state,
                action=action,
                value=value,
                # step=step,
                # episode_id=episode_id,
                task_description=task_description
            )
            
            # 更新计数器
            self.trajectory_data.append({
                'step': step,
                'state': state.copy(),
                'action': action.copy(),
                'value': value
            })
        # =================================

        forward_inputs = {
            "chains": outputs["chains"],
            "denoise_inds": outputs["denoise_inds"],
            "tokenized_prompt": processed_obs["tokenized_prompt"],
            "tokenized_prompt_mask": processed_obs["tokenized_prompt_mask"],
            # "action" is the env-executed action, and "model_action" is the original output by the model.
            # For small models, they are consistent. For large models (like pi), "action" is the result after output_transform.
            # For realworld human-in-the-loop training, only "action" can be provided by human.
            "action": actions.reshape(actions.shape[0], -1).contiguous(),
            "model_action": outputs["actions"]
            .reshape(outputs["actions"].shape[0], -1)
            .contiguous(),
        }
        if outputs.get("wcm_latent") is not None:
            forward_inputs["wcm_latent"] = outputs["wcm_latent"]
        if outputs.get("wcm_history") is not None:
            forward_inputs["wcm_history"] = outputs["wcm_history"]
        if outputs.get("wcm_history_mask") is not None:
            forward_inputs["wcm_history_mask"] = outputs["wcm_history_mask"]
        if self.config.add_value_head and compute_values:
            # Preserve the action in OpenPI's data/model domain.  Do not use
            # ``actions`` here: that tensor has already passed the
            # environment-facing output transform and may have been converted
            # from delta to absolute actions.  The WCM checkpoint is trained
            # before that post-processing step.
            policy_action = self._prepare_wcm_actions(outputs["actions"])
            raw_policy_action = self._invert_policy_action_normalization(policy_action)
            if raw_policy_action is not None:
                forward_inputs["wcm_action"] = raw_policy_action.detach()
        if forward_action is not None:
            forward_inputs["action"] = forward_action

        # Clone observations to avoid cross-step reference issues.
        cloned_obs = copy_dict_tensor(
            {k: v for k, v in to_process_obs.items() if k != "prompt"}
        )
        forward_inputs.update(cloned_obs)

        result = {
            "prev_logprobs": prev_logprobs,
            "prev_values": prev_values,
            "forward_inputs": forward_inputs,
            "predict_loss": outputs["predict_loss"], # [bs,1]
        }
        
        return actions, result

    @torch.no_grad()
    def sample_actions(
        self,
        observation: _model.Observation,
        noise=None,
        mode="train",
        compute_values=True,
    ) -> torch.Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = observation.state.shape[0]
        device = observation.state.device
        num_steps = self.config.num_steps
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            # DSRL: SAC provides noise, convert dtype to match action_in_proj
            noise = noise.to(self.action_in_proj.weight.dtype)

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        (prefix_output, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        if self.config.add_value_head:
            wcm_latent = self._pool_prefix_latent(prefix_output, prefix_pad_masks)
            wcm_history, wcm_history_mask = self._prepare_wcm_history(wcm_latent)
        else:
            # Avoid imposing WCM-specific latent-shape assumptions on ordinary
            # policy-only inference.  The prefix is still used by the action
            # denoiser below, but no critic latent is needed in this mode.
            wcm_latent = None
            wcm_history, wcm_history_mask = None, None

        x_t = noise
        # add sde sample and traj collect
        chains = []
        log_probs = []
        values = []
        chains.append(x_t)

        if self.config.joint_logprob:
            initial_log_prob = self.get_logprob_norm(
                x_t, torch.zeros_like(noise), torch.ones_like(noise)
            )
            log_probs.append(initial_log_prob)

        # In the joint logprob mode, we need to sample the logprob for each denoise step
        # In the non-joint logprob mode, only one denoise step is sampled and ode-sde mix sampling is used
        # denoise index
        if mode == "train":
            if self.config.joint_logprob:
                denoise_inds = torch.arange(num_steps)
            else:
                if self.config.ignore_last:
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 2)] * num_steps
                    )
                else:
                    denoise_inds = torch.tensor(
                        [random.randint(0, num_steps - 1)] * num_steps
                    )
        else:
            denoise_inds = torch.tensor([-1] * num_steps)
        denoise_inds = denoise_inds[None].repeat(bsize, 1)

        # denoise step
        for idx in range(num_steps):
            # sample mean var val
            if idx == denoise_inds[0][idx]:
                sample_mode = "train"
            else:
                sample_mode = "eval"
            x_t_mean, x_t_std, value_t = self.sample_mean_var_val(
                x_t,
                idx,
                state,
                prefix_pad_masks,
                past_key_values,
                sample_mode,
                num_steps,
                compute_values,
            )
            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t_mean + self.sample_noise(x_t.shape, device) * x_t_std
            log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)
            # store
            values.append(value_t)
            chains.append(x_t)
            log_probs.append(log_prob)
        x_0 = x_t
        chains = torch.stack(chains, dim=1)
        # post process for logprob
        log_probs = torch.stack(log_probs, dim=1)[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        if self.config.joint_logprob:
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[
                torch.arange(log_probs.shape[0]),
                denoise_inds[:, 0],
            ]
        # WCM consumes the action-free prefix latent for value estimation and
        # the sampled policy action chunk for the dynamics branch.  The helper
        # below converts that normalized policy action to the WCM data scale;
        # environment-facing output transforms are deliberately excluded.
        if self.config.add_value_head and compute_values:
            values, predict_loss = self._wcm_forward(
                wcm_latent,
                x_0,
                wcm_history,
                wcm_history_mask,
                calculate_dynamics=True,
                track_rollout_state=True,
            )
        else:
            values = torch.zeros((bsize, 1), device=device, dtype=x_0.dtype)
            predict_loss = torch.zeros_like(values)
        self.clear_predict_loss()

        return {
            "actions": x_0,
            "chains": chains,
            "prev_logprobs": log_probs,
            "prev_values": values,
            "denoise_inds": denoise_inds,
            "predict_loss": predict_loss,
            "wcm_latent": None if wcm_latent is None else wcm_latent.detach(),
            "wcm_history": None if wcm_history is None else wcm_history.detach(),
            "wcm_history_mask": (
                None if wcm_history_mask is None else wcm_history_mask.detach()
            ),
        }

    def sample_mean_var_val(
        self,
        x_t,
        idx,
        state,
        prefix_pad_masks,
        past_key_values,
        mode,
        denoise_steps,
        compute_values=True,
    ):
        """
        Sample the mean, variance and value of the action at a given timestep.
        Rollout sample (idx is int) and actor get_log_prob_value (idx is tensor) will load this function.
        """
        # expand the shape
        bsize = state.shape[0]
        device = state.device
        if isinstance(idx, int):
            idx = torch.tensor(idx).expand(bsize)
        # build parameters
        if self.config.noise_anneal:
            # noise annealing
            noise_start, noise_end, anneal_steps = self.config.noise_params
            noise_level = (
                noise_start
                + (noise_end - noise_start)
                * min(self.global_step, anneal_steps)
                / anneal_steps
            )
            noise_level = torch.tensor(noise_level).to(device)
        else:
            # fixed noise level
            noise_level = torch.tensor(self.config.noise_level).to(device)
        timesteps = torch.linspace(1, 1 / denoise_steps, denoise_steps, device=device)
        timesteps = torch.cat([timesteps, torch.tensor([0.0], device=device)])
        # input parameters
        t_input = timesteps[idx]
        delta = timesteps[idx] - timesteps[idx + 1]
        # velocity prediction
        suffix_out = self.get_suffix_out(
            state,
            prefix_pad_masks,
            past_key_values,
            x_t,
            t_input,
        ) # [bs,n_action_steps,hidden_dim]
        v_t = self.action_out_proj(suffix_out)  # [bs,n_action_steps,max_action_dim]
        # WCM value/dynamics are evaluated once on the action-free prefix
        # latent and the final environment action in ``sample_actions``.  The
        # diffusion suffix above is action/noise dependent and must not enter
        # the value branch.
        value_t = torch.zeros((bsize), device=device, dtype=x_t.dtype)
        # ode sde mix sampling
        delta = delta[:, None, None].expand_as(x_t)
        t_input = t_input[:, None, None].expand_as(x_t)
        x0_pred = x_t - v_t * t_input
        x1_pred = x_t + v_t * (1 - t_input)
        if mode == "eval":
            x0_weight = 1 - (t_input - delta)
            x1_weight = t_input - delta
            x_t_std = torch.zeros_like(t_input)
        elif mode == "train":
            if self.config.noise_method == "flow_sde":
                sigmas = (
                    noise_level
                    * torch.sqrt(
                        timesteps
                        / (1 - torch.where(timesteps == 1, timesteps[1], timesteps))
                    )[:-1]
                )
                sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
                x0_weight = torch.ones_like(t_input) - (t_input - delta)
                x1_weight = t_input - delta - sigma_i**2 * delta / (2 * t_input)
                x_t_std = torch.sqrt(delta) * sigma_i
            elif self.config.noise_method == "flow_cps":
                pi = torch.pi
                cos_term = torch.cos(pi * noise_level / 2).to(device)
                sin_term = torch.sin(pi * noise_level / 2).to(device)
                x0_weight = torch.ones_like(t_input) - (t_input - delta)
                x1_weight = (t_input - delta) * cos_term
                x_t_std = (t_input - delta) * sin_term
            elif self.config.noise_method == "flow_noise":
                x0_weight = 1 - (t_input - delta)
                x1_weight = t_input - delta
                x_t_std = self.noise_head(suffix_out)
            else:
                raise ValueError(f"Invalid noise method: {self.config.noise_method}")
        x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
        return x_t_mean, x_t_std, value_t

    def get_suffix_out(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(state, x_t, timestep)
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "eager"  # noqa: SLF001
        )

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return suffix_out

    # TODO: to check potential nan here
    def get_logprob_norm(self, sample, mu, sigma):
        # logprob = log p(x|mu,sigma) = -log(sigma) - 0.5 * log(2 * pi) - 0.5 * ((x - mu) / sigma) ** 2
        if self.config.safe_get_logprob:
            log_prob = -torch.pow((sample - mu), 2)
        else:
            mask = sigma == 0
            sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
            constant_term = -torch.log(sigma_safe) - 0.5 * torch.log(
                2 * torch.pi * torch.ones_like(sample)
            )
            exponent_term = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
            log_prob = constant_term + exponent_term
            log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)
        return log_prob

    def preprocess_for_train(self, data):
        return data

    def get_log_prob_value(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        chains,
        denoise_inds,
        compute_values=False,
        wcm_latent=None,
        wcm_history=None,
        wcm_history_mask=None,
        wcm_action=None,
    ):
        bsize = state.shape[0]
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        # Compute image and language key value cache
        [prefix_output, _], past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        if self.config.add_value_head and wcm_latent is None:
            wcm_latent = self._pool_prefix_latent(prefix_output, prefix_pad_masks)
        if wcm_history is None and self.config.add_value_head:
            wcm_history = wcm_latent.unsqueeze(1)
            wcm_history_mask = torch.ones(
                wcm_history.shape[:2], dtype=torch.bool, device=wcm_history.device
            )
        chains_log_probs = []
        chains_values = []
        chains_entropy = []

        # get log prob
        if self.config.joint_logprob:
            num_steps = self.config.num_steps
            initial_log_prob = self.get_logprob_norm(
                chains[:, 0],
                torch.zeros_like(chains[:, 0]),
                torch.ones_like(chains[:, 0]),
            )
            initial_entropy = self.gaussian_entropy(torch.ones_like(chains[:, 0]))
            chains_log_probs.append(initial_log_prob)
            chains_entropy.append(initial_entropy)
        else:
            num_steps = 1
        for idx in range(num_steps):
            denoise_ind = denoise_inds[:, idx]
            chains_pre = chains[torch.arange(bsize), denoise_ind]
            chains_next = chains[torch.arange(bsize), denoise_ind + 1]
            x_t_mean, x_t_std, value_t = self.sample_mean_var_val(
                chains_pre,
                denoise_ind,
                state,
                prefix_pad_masks,
                past_key_values,
                "train",
                self.config.num_steps,
                compute_values,
            )
            log_probs = self.get_logprob_norm(chains_next, x_t_mean, x_t_std)
            entropy = self.gaussian_entropy(x_t_std)
            chains_log_probs.append(log_probs)
            chains_entropy.append(entropy)
        if self.config.add_value_head and compute_values:
            final_action = chains[:, -1]
            value_t, predict_loss = self._wcm_forward(
                wcm_latent,
                final_action,
                wcm_history,
                wcm_history_mask,
                calculate_dynamics=True,
                track_rollout_state=False,
                raw_action=wcm_action,
            )
            value_t = value_t[:, 0]
        else:
            value_t = torch.zeros((bsize,), device=state.device, dtype=state.dtype)
            predict_loss = torch.zeros((bsize, 1), device=state.device, dtype=state.dtype)
        # Keep one value per log-probability entry, matching RLinf's existing
        # chain contract.  The WCM value itself is computed once from the
        # action-free prefix and is therefore repeated without action leakage.
        chains_values = [value_t for _ in range(len(chains_log_probs))]
        self.clear_predict_loss()
        chains_log_probs = torch.stack(chains_log_probs, dim=1)
        chains_values = torch.stack(chains_values, dim=1)

        # entropy is only available for flow-noise method
        if self.config.noise_method == "flow_noise":
            chains_entropy = torch.stack(chains_entropy, dim=1)
        else:
            chains_entropy = torch.zeros_like(chains_log_probs)
        return chains_log_probs, chains_values, chains_entropy, predict_loss

    def get_value_from_vlm(self, prefix_output, prefix_pad_masks=None):
        if not hasattr(self, "value_head"):
            return prefix_output.new_zeros((prefix_output.shape[0],))
        latent = self._pool_prefix_latent(prefix_output, prefix_pad_masks)
        return self.value_head.value_from_latent(latent)[:, 0]

    def gaussian_entropy(self, sigma):
        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
        entropy = 0.5 * torch.log(2 * math.pi * math.e * (sigma_safe**2))
        return entropy

    def freeze_vlm(self):
        if self.config.train_expert_only:
            # Base freeze: paligemma (SigLIP vision encoder + Gemma)
            self.paligemma_with_expert.paligemma.eval()
            for params in self.paligemma_with_expert.paligemma.parameters():
                params.requires_grad = False

            # ========== DSRL additional freezing ==========
            if self.config.use_dsrl:
                self.logger.info(
                    "[FREEZE_VLM] DSRL mode: freezing gemma_expert parameters"
                )
                self.paligemma_with_expert.gemma_expert.eval()
                for params in self.paligemma_with_expert.gemma_expert.parameters():
                    params.requires_grad = False

                # Freeze projection layers (used in rollout/eval but not optimized).
                # Pi0 has: action_in_proj, action_out_proj, state_proj, action_time_mlp_in/out
                # Pi0.5 has: action_in_proj, action_out_proj, time_mlp_in/out (no state_proj)
                self.logger.info(
                    "[FREEZE_VLM] DSRL mode: freezing projection layers (used in rollout/eval but not optimized)"
                )
                if self.pi05:
                    projection_names = [
                        "action_in_proj",
                        "action_out_proj",
                        "time_mlp_in",
                        "time_mlp_out",
                    ]
                else:
                    projection_names = [
                        "action_in_proj",
                        "action_out_proj",
                        "state_proj",
                        "action_time_mlp",
                    ]
                frozen_count = 0
                for name, param in self.named_parameters():
                    if any(proj_name in name for proj_name in projection_names):
                        param.requires_grad = False
                        frozen_count += 1
                        if frozen_count <= 10:  # Print first 10 for brevity
                            self.logger.info(f"  Froze: {name}")
                if frozen_count > 10:
                    self.logger.info(
                        f"  ... and {frozen_count - 10} more projection layer parameters"
                    )

                # Freeze reinflow_explore_noise_net (only used in reinflow diffuser sampling)
                if hasattr(self, "reinflow_explore_noise_net"):
                    self.logger.info(
                        "[FREEZE_VLM] DSRL mode: freezing reinflow_explore_noise_net (used in non-DSRL rollout but not optimized)"
                    )
                    self.reinflow_explore_noise_net.eval()
                    noise_net_params = 0
                    for params in self.reinflow_explore_noise_net.parameters():
                        params.requires_grad = False
                        noise_net_params += params.numel()
                    self.logger.info(
                        f"  Froze {noise_net_params:,} parameters in reinflow_explore_noise_net"
                    )

    # ===== DSRL-specific methods =====

    def sac_forward(
        self, obs=None, data=None, train=False, return_dist_params=False, **kwargs
    ):
        """SAC forward pass for DSRL.

        Args:
            obs: Observation dict (preferred, matches sac_dsrl).
                 Supports two formats:
                   1. {"images": list of tensors, "states": tensor} - internal format
                   2. {"main_images": tensor, "wrist_images": tensor, "states": tensor} - env format
            data: Dictionary containing observations (legacy, for backward compatibility).
            train: Whether to use data augmentation.
            return_dist_params: Whether to return distribution parameters for logging.

        Returns:
            actions: [B, action_horizon, output_dim] - noise or actual actions
            logprobs: [B] - log probabilities
            dist_params: (mean, std) or None - distribution parameters for logging
        """
        if not self.config.use_dsrl:
            raise ValueError("sac_forward called but use_dsrl=False")

        # Support both call styles: obs (new, from sac_dsrl) or data (legacy)
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})

        # Handle two obs formats:
        # Format 1 (internal): {"images": [...], "states": ...}
        # Format 2 (env): {"main_images": ..., "wrist_images": ..., "states": ...}
        if "images" not in obs:
            # Convert env format to internal format
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(
                    f"Invalid obs format: {obs.keys()}. Expected 'images' or 'main_images' key."
                )

        # Preprocess images: resize to 64x64, use only agentview camera
        # Returns [B, 1, C, 64, 64] in [-1, 1] range (float32)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])

        # Move to the same device as actor encoders, convert to bfloat16
        device = next(self.actor_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)

        # Extract features (using actor's independent encoder)
        image_features = self.actor_image_encoder(images)  # [B, 64]
        state_features = self.actor_state_encoder(states)  # [B, 64]
        features = torch.cat([state_features, image_features], dim=-1)  # [B, 128]

        # Sample from GaussianPolicy
        mode = kwargs.get("mode", "train")
        deterministic = mode == "eval"

        action_noise, logprobs = self.dsrl_action_noise_net.sample(
            features, deterministic=deterministic
        )

        # Optional: return distribution parameters for logging
        dist_params = None
        if return_dist_params:
            dist = self.dsrl_action_noise_net.forward(features)
            dist_params = (dist.mean, dist.stddev)

        return action_noise, logprobs, dist_params

    def sac_q_forward(
        self,
        obs=None,
        data=None,
        actions=None,
        detach_encoder=False,
        train=False,
        **kwargs,
    ):
        """Q-value forward pass for DSRL.

        Args:
            obs: Observation dict (preferred, matches sac_dsrl).
                 Supports two formats:
                   1. {"images": list of tensors, "states": tensor} - internal format
                   2. {"main_images": tensor, "wrist_images": tensor, "states": tensor} - env format
            data: Dictionary containing observations (legacy, for backward compatibility).
            actions: [B, action_dim] or [B, action_horizon, action_dim]
            detach_encoder: Whether to detach encoder gradients.
            train: Whether to use data augmentation.

        Returns:
            q_values: [B, num_q_heads] - Q-values from all Q-networks.
        """
        if not self.config.use_dsrl:
            raise ValueError("sac_q_forward called but use_dsrl=False")

        # Support both call styles: obs (new, from sac_dsrl) or data (legacy)
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        if actions is None:
            actions = kwargs.get("actions")

        # Handle two obs formats:
        # Format 1 (internal): {"images": [...], "states": ...}
        # Format 2 (env): {"main_images": ..., "wrist_images": ..., "states": ...}
        if "images" not in obs:
            # Convert env format to internal format
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(
                    f"Invalid obs format: {obs.keys()}. Expected 'images' or 'main_images' key."
                )

        # Preprocess images: resize to 64x64, use only agentview camera
        # Returns [B, 1, C, 64, 64] in [-1, 1] range (float32)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])

        # Move to the same device as critic encoders, convert to bfloat16
        device = next(self.critic_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        actions = actions.to(device=device, dtype=torch.bfloat16)

        # Extract features (using critic's independent encoder)
        image_features = self.critic_image_encoder(images)
        state_features = self.critic_state_encoder(states)

        # Optionally detach encoder
        if detach_encoder:
            image_features = image_features.detach()
            state_features = state_features.detach()

        # Process actions (DSRL: should be noise, already flattened)
        if actions.dim() == 3:
            actions = actions[:, 0, :]  # [B, action_horizon, dim] -> [B, dim]

        # Compute Q values
        q_values = self.q_head(state_features, image_features, actions)

        return q_values

    def _preprocess_dsrl_images(self, images, train=False):
        """Preprocess images for DSRL: resize to 64x64, use only agentview camera.

        Args:
            images: List of tensors.
                Can be [B, H, W, C] (NHWC) from environment or
                [B, C, H, W] (NCHW) from processed data.
                For Libero: images[0] is agentview, images[1] is wrist.
            train: Whether to use data augmentation (placeholder for now).

        Returns:
            Tensor of shape [B, 1, C, 64, 64] - only agentview, resized, in [-1, 1].
        """
        import torch.nn.functional as F

        # Extract only agentview camera (first image in the list)
        if isinstance(images, list):
            agentview_img = images[0]
        else:
            # Assume it's already a tensor
            agentview_img = images

        # Detect and convert NHWC -> NCHW (environment outputs NHWC)
        if agentview_img.shape[-1] == 3:
            # NHWC format: [B, H, W, C] -> [B, C, H, W]
            agentview_img = agentview_img.permute(0, 3, 1, 2)

        B, C, H, W = agentview_img.shape
        target_size = 64

        # ===== UNIFIED VALUE RANGE HANDLING =====
        # Convert to float32 and normalize to [0, 1] for PyTorch resize
        if agentview_img.dtype == torch.uint8:
            # [0, 255] -> [0, 1]
            agentview_img = agentview_img.float() / 255.0
        else:
            # Check if in [-1, 1] range
            if agentview_img.min() < 0:
                # [-1, 1] -> [0, 1]
                agentview_img = (agentview_img + 1.0) / 2.0
            # else: already in [0, 1] range, assume correctly normalized
        # ===========================================

        # Clamp to ensure valid range
        agentview_img = agentview_img.clamp(0.0, 1.0)

        # ===== GPU-ACCELERATED RESIZE (aligned with PIL behavior) =====
        # PyTorch bilinear with align_corners=False approximates PIL's behavior
        resized_img = F.interpolate(
            agentview_img,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
        # =============================================================

        # Convert back to [-1, 1] range (to match PIL-based pipeline)
        resized_img = resized_img * 2.0 - 1.0  # [0, 1] -> [-1, 1]

        # Add num_images dimension: [B, C, 64, 64] -> [B, 1, C, 64, 64]
        resized_img = resized_img.unsqueeze(1)

        return resized_img

    def _preprocess_states(self, states):
        """
        Preprocess states: flatten to 2D and convert to bfloat16.

        Args:
            states: [B, ...] any shape

        Returns:
            states: [B, state_dim] flattened states as bfloat16
        """
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)
        # Convert to bfloat16 to match encoder's dtype
        if states.dtype != torch.bfloat16:
            states = states.to(torch.bfloat16)
        return states
