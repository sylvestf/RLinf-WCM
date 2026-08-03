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

import os
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from prismatic.extern.hf.configuration_prismatic import (
    OpenVLAConfig as OpenVLAOFTConfig,
)
from prismatic.extern.hf.modeling_prismatic import (
    OpenVLAForActionPrediction as OpenVLAOFTForActionPrediction,
)
from prismatic.vla.constants import (
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    STOP_INDEX,
    NormalizationType,
)
from transformers.generation import TopKLogitsWarper

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.wcm import (
    WCMValueDynamics,
    require_finite_tensor,
    wcm_prediction_loss,
)
from rlinf.utils.utils import (
    compute_entropy_from_logits,
    compute_logprobs_from_logits,
)


class OpenVLAOFTForRLActionPrediction(OpenVLAOFTForActionPrediction, BasePolicy):
    def __init__(
        self,
        config: OpenVLAOFTConfig,
        action_dim,
        num_action_chunks,
        add_value_head,
        max_prompt_length,
    ) -> None:
        super().__init__(config)

        self.action_dim = action_dim
        self.num_action_chunks = num_action_chunks

        self.unnorm_key = config.unnorm_key
        if (
            self.unnorm_key not in self.norm_stats
            and f"{self.unnorm_key}_no_noops" in self.norm_stats
        ):
            self.unnorm_key = f"{self.unnorm_key}_no_noops"
        assert self.unnorm_key in self.norm_stats, (
            f"Action un-norm key {self.unnorm_key} not found in VLA `norm_stats`!"
        )

        # The latest WCM v2 head consumes the action-free VLM latent directly.
        # OpenVLA action chunks are rolled through WCM one environment action at
        # a time, matching the latest WCM training schema.
        self.add_value_head = bool(add_value_head)
        config_hidden_size = getattr(self.config, "hidden_size", None)
        if config_hidden_size is None:
            text_config = getattr(self.config, "text_config", None)
            config_hidden_size = getattr(text_config, "hidden_size", None)
        if config_hidden_size is None:
            raise ValueError("OpenVLA config must expose hidden_size for WCM integration.")
        self.hidden_size = int(config_hidden_size)
        self.value_type = getattr(self.config, "value_type", None) or "chunk_level"
        self.wcm_history = None
        self.wcm_history_mask = None
        self.predict_state = None
        self.predict_loss = []
        if self.add_value_head:
            # WCM v2 is released with a compact 384-wide head.  Keep the
            # projection from the VLM latent explicit so OpenVLA's 4096-wide
            # backbone does not instantiate an impractical 4096-wide trunk.
            configured_latent_dim = getattr(self.config, "wcm_latent_dim", None)
            wcm_latent_dim = (
                384 if configured_latent_dim is None else int(configured_latent_dim)
            )
            configured_history = getattr(self.config, "wcm_max_history", None)
            wcm_max_history = 3 if configured_history is None else int(configured_history)
            self.wcm_action_dim = int(
                getattr(self.config, "wcm_action_dim", None)
                or self.action_dim
            )
            if self.wcm_action_dim != self.action_dim:
                raise ValueError(
                    "WCM v2 action_dim must match one environment action width; "
                    f"got wcm_action_dim={self.wcm_action_dim}, "
                    f"action_dim={self.action_dim}."
                )
            self.value_head = WCMValueDynamics(
                input_dim=self.hidden_size,
                action_dim=self.wcm_action_dim,
                latent_dim=wcm_latent_dim,
                max_history=wcm_max_history,
                trunk_depth=int(getattr(self.config, "wcm_trunk_depth", None) or 6),
                trunk_heads=int(getattr(self.config, "wcm_trunk_heads", None) or 8),
                trunk_mlp_ratio=float(
                    getattr(self.config, "wcm_trunk_mlp_ratio", None) or 4.0
                ),
                dropout=float(getattr(self.config, "wcm_dropout", None) or 0.1),
                value_hidden_dim=getattr(self.config, "wcm_value_hidden_dim", None),
                dynamics_depth=int(getattr(self.config, "wcm_dynamics_depth", None) or 3),
                action_hidden_dim=getattr(self.config, "wcm_action_hidden_dim", None),
                checkpoint_path=(
                    getattr(self.config, "wcm_checkpoint_path", None)
                    or os.environ.get("WCM_CHECKPOINT_PATH")
                    or None
                ),
                # WCM v2 is trained with FP32 master parameters under BF16
                # autocast.  Constructing the head itself in BF16 makes its
                # attention, value, and latent-MSE paths much easier to
                # overflow than the released training setup.
                dtype=torch.float32,
                fsdp_force_full_precision=True,
            )
        self.max_prompt_length = max_prompt_length

    def clear_predict_loss(self):
        self.predict_loss = []

    def clear_predict_state(self):
        self.predict_state = None
        self.wcm_history = None
        self.wcm_history_mask = None
        self.clear_predict_loss()

    def _extract_action_free_latent(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Extract the prefix token immediately before the action placeholders.

        OpenVLA masks the placeholder action embeddings before the language model
        forward pass.  The token at ``-(N_ACTION_TOKENS + 1)`` is therefore an
        observation/language-only representation and does not depend on sampled
        action ids or diffusion/action noise.
        """

        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected VLM hidden states [B,L,D], got {tuple(hidden_states.shape)}"
            )
        n_action_tokens = self.action_dim * self.num_action_chunks
        if hidden_states.shape[1] <= n_action_tokens:
            raise ValueError(
                "The VLM sequence is shorter than the action suffix: "
                f"sequence={hidden_states.shape[1]}, action_tokens={n_action_tokens}."
            )
        return hidden_states[:, -n_action_tokens - 1]

    def _decode_normalized_action_tokens(self, action_tokens: torch.Tensor) -> torch.Tensor:
        """Map OpenVLA discrete action ids to normalized continuous actions."""

        if action_tokens.ndim == 3:
            action_tokens = action_tokens.reshape(action_tokens.shape[0], -1)
        if action_tokens.ndim != 2:
            raise ValueError(
                f"Expected action tokens [B,N] or [B,C,A], got {tuple(action_tokens.shape)}"
            )
        discretized = self.vocab_size - action_tokens.to(torch.long)
        discretized = (discretized - 1).clamp(0, self.bin_centers.shape[0] - 1)
        centers = torch.as_tensor(
            self.bin_centers,
            device=action_tokens.device,
            dtype=torch.float32,
        )
        return centers[discretized]

    def _prepare_wcm_actions(self, action: torch.Tensor) -> torch.Tensor:
        """Return an OpenVLA chunk as ``[B,K,environment_action_dim]``."""

        if action.ndim == 2:
            if action.shape[-1] % self.wcm_action_dim != 0:
                raise ValueError(
                    "Flattened action width is not divisible by the environment "
                    f"action width {self.wcm_action_dim}: {tuple(action.shape)}"
                )
            action = action.reshape(action.shape[0], -1, self.wcm_action_dim)
        elif action.ndim != 3 or action.shape[-1] != self.wcm_action_dim:
            raise ValueError(
                "Expected action chunk [B,K,A] with the environment action width; "
                f"got {tuple(action.shape)}."
            )
        return action

    def _wcm_action_input(
        self,
        normalized_action: torch.Tensor,
        raw_action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map policy actions to the numerical scale used by WCM v2.

        OpenVLA emits actions in ``[-1, 1]`` and keeps the environment-space
        action in ``raw_action`` during rollout.  Released WCM v2 checkpoints
        store the action statistics in their config, so use that raw action
        whenever metadata is available; otherwise preserve the historical
        policy-normalized behavior for randomly initialized adapters.
        """

        policy_actions = self._prepare_wcm_actions(normalized_action)
        if not self.value_head.requires_raw_actions:
            return policy_actions
        if raw_action is None:
            raw_np = self._unnormalize_actions(
                policy_actions.detach().float().cpu().numpy(), self.unnorm_key
            )
            raw_action = torch.as_tensor(
                raw_np, device=policy_actions.device, dtype=policy_actions.dtype
            )
        else:
            raw_action = raw_action.to(
                device=policy_actions.device, dtype=policy_actions.dtype
            )
        return self.value_head.prepare_action(
            self._prepare_wcm_actions(raw_action)
        )

    def _wcm_step(
        self,
        latent: torch.Tensor,
        normalized_action: torch.Tensor,
        prior_history: Optional[torch.Tensor] = None,
        prior_history_mask: Optional[torch.Tensor] = None,
        raw_action: Optional[torch.Tensor] = None,
        *,
        track_rollout_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate WCM v2 value, then predict the next latent with the chunk.

        The context/value branch is intentionally completed before the action is
        passed to ``ActionConditionedDynamics``.  History entries are detached
        between calls so a rollout cannot retain an ever-growing autograd graph.
        The action chunk is rolled through WCM one environment action at a time,
        matching the released WCM training schema and RLinf's ``chunk_step``.
        """

        if not self.add_value_head:
            zeros = latent.new_zeros((latent.shape[0], 1), dtype=torch.float32)
            return zeros, zeros
        if latent.ndim != 2 or latent.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected action-free VLM latent [B,{self.hidden_size}], got {tuple(latent.shape)}"
            )
        if normalized_action.ndim == 3:
            normalized_action = normalized_action.reshape(normalized_action.shape[0], -1)
        if (
            normalized_action.ndim != 2
            or normalized_action.shape[-1] % self.wcm_action_dim != 0
        ):
            raise ValueError(
                f"Expected normalized action chunk [B,N], got "
                f"{tuple(normalized_action.shape)}"
            )

        require_finite_tensor("OpenVLA-OFT action-free VLM latent", latent)
        parameter = next(self.value_head.parameters())
        current = latent.to(device=parameter.device, dtype=parameter.dtype)
        if prior_history is None:
            # Training receives an explicit rollout history in
            # ``forward_inputs``.  Only inference is allowed to fall back to
            # the mutable recurrent state; this prevents stale rollout state
            # from affecting an ad-hoc differentiable forward call.
            if track_rollout_state:
                prior_history = self.wcm_history
                prior_history_mask = self.wcm_history_mask
        if (
            prior_history is None
            or prior_history.shape[0] != current.shape[0]
            or prior_history.shape[-1] != self.hidden_size
            or prior_history.device != current.device
        ):
            history = current.unsqueeze(1)
            history_mask = torch.ones(
                (current.shape[0], 1), dtype=torch.bool, device=current.device
            )
        else:
            prior_history = prior_history.to(device=current.device, dtype=current.dtype)
            if prior_history_mask is None:
                prior_history_mask = torch.ones(
                    prior_history.shape[:2], dtype=torch.bool, device=current.device
                )
            else:
                prior_history_mask = prior_history_mask.to(
                    device=current.device, dtype=torch.bool
                )
                if prior_history_mask.shape != prior_history.shape[:2]:
                    raise ValueError(
                        "WCM history mask must match history dimensions: "
                        f"{tuple(prior_history_mask.shape)} != {tuple(prior_history.shape[:2])}"
                    )
            history = torch.cat([prior_history, current.unsqueeze(1)], dim=1)
            history_mask = torch.cat(
                [prior_history_mask, torch.ones_like(prior_history_mask[:, :1])], dim=1
            )
            history = history[:, -self.value_head.max_history :]
            history_mask = history_mask[:, -self.value_head.max_history :]

        wcm_action = self._wcm_action_input(
            normalized_action, raw_action=raw_action
        )
        require_finite_tensor("OpenVLA-OFT WCM action", wcm_action)
        # Use the standard Module forward entry so a nested full-precision FSDP
        # wrapper gathers WCM parameters before attention reads them. Inside
        # WCM, value is still evaluated before actions enter the dynamics path.
        values, next_state, target = self.value_head(
            history,
            wcm_action,
            valid_mask=history_mask,
        )
        target = target.detach()
        require_finite_tensor("OpenVLA-OFT projected WCM target", target)
        require_finite_tensor("OpenVLA-OFT WCM value", values)
        require_finite_tensor("OpenVLA-OFT WCM next-state prediction", next_state)

        previous_prediction = self.predict_state if track_rollout_state else None
        if (
            previous_prediction is None
            or previous_prediction.shape != target.shape
            or previous_prediction.device != target.device
        ):
            prediction_loss = target.new_zeros((target.shape[0], 1))
        else:
            prediction_loss = wcm_prediction_loss(previous_prediction, target)
        require_finite_tensor("OpenVLA-OFT WCM prediction loss", prediction_loss)

        # Keep raw VLM latents in the bounded history.  ``value_from_history``
        # performs the optional input projection exactly once per timestep;
        # storing already-projected tokens would apply that projection twice
        # when ``wcm_latent_dim != hidden_size``.
        if track_rollout_state:
            self.wcm_history = history.detach()[:, -self.value_head.max_history :]
            self.wcm_history_mask = history_mask.detach()[:, -self.value_head.max_history :]
            self.predict_state = next_state.detach()
        if self.value_type == "action_level":
            values = values.expand(-1, self.num_action_chunks)
        elif self.value_type != "chunk_level":
            raise ValueError(
                f"Unsupported OpenVLA value_type={self.value_type!r}; expected "
                "'chunk_level' or 'action_level'."
            )
        return values.float(), prediction_loss.float()

    def _build_embedding(self, input_ids, attention_mask, pixel_values):
        assert torch.all(input_ids[:, -1] == STOP_INDEX)
        assert input_ids.shape[0] == attention_mask.shape[0]
        assert input_ids.shape[1] == attention_mask.shape[1]

        input_ids = input_ids[:, :-1]
        attention_mask = attention_mask[:, :-1]

        n_patch_tokens = (
            self.vision_backbone.get_num_patches()
            * self.vision_backbone.get_num_images_in_input()
        )

        # llm label & mask & embedding
        all_actions_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        all_actions_mask[:, -self.action_dim * self.num_action_chunks :] = (
            True  # [B, L + act + 1], [many x 0; act x 1; 0]
        )

        input_embeddings = self.get_input_embeddings()(input_ids)  # [B, L + act + 1, D]
        input_embeddings = input_embeddings * (~all_actions_mask.unsqueeze(-1))

        # vision
        projected_patch_embeddings = self._process_vision_features(
            pixel_values, None, use_film=False
        )
        # [B, 256 * num_images, D]
        assert projected_patch_embeddings.shape[1] == n_patch_tokens

        # multimodal embeddings
        projected_patch_embeddings = projected_patch_embeddings.reshape(
            input_embeddings.shape[0], -1, *projected_patch_embeddings.shape[2:]
        )
        multimodal_embeddings, multimodal_attention_mask = (
            self._build_multimodal_attention(
                input_embeddings, projected_patch_embeddings, attention_mask
            )
        )
        assert (
            multimodal_embeddings.shape[1]
            == input_embeddings.shape[1] + projected_patch_embeddings.shape[1]
        )
        assert (
            multimodal_attention_mask.shape[1]
            == attention_mask.shape[1] + projected_patch_embeddings.shape[1]
        )

        return multimodal_embeddings, multimodal_attention_mask

    def _get_action_stats(self) -> dict[str, Any]:
        """Get all the logged statistics for the given dataset."""
        unnorm_key = self._check_unnorm_key(self.norm_stats, self.unnorm_key)
        return self.norm_stats[unnorm_key]["action"]

    def _prepare_input_for_action_prediction(self, input_ids, attention_mask):
        """Prepares input for action prediction by adding necessary tokens"""
        # Add action placeholder tokens to simulate the action suffix.
        placeholder_action_token_ids = (
            torch.ones((input_ids.shape[0], self.action_dim * self.num_action_chunks))
            .to(input_ids.device)
            .to(input_ids.dtype)
        )
        input_ids = torch.cat([input_ids, placeholder_action_token_ids], dim=-1)

        # Add the stop token used by the training-time bidirectional attention.
        stop_token_id = (
            torch.ones((input_ids.shape[0], 1)).to(input_ids.device).to(input_ids.dtype)
            * STOP_INDEX
        )
        input_ids = torch.cat([input_ids, stop_token_id], dim=-1)

        # Extend the attention mask to fit the new shape of input
        # Note: Only batch size == 1 supported right now
        mask_extension = (
            torch.ones(
                (
                    attention_mask.shape[0],
                    input_ids.shape[-1] - attention_mask.shape[-1],
                )
            )
            .to(attention_mask.device)
            .to(attention_mask.dtype)
        )
        attention_mask = torch.cat([attention_mask, mask_extension], dim=-1)

        return input_ids, attention_mask

    def _unnormalize_actions(self, normalized_actions, unnorm_key=None):
        """Unnormalize actions using dataset statistics"""
        action_norm_stats = self.get_action_stats(unnorm_key)

        if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
            mask = action_norm_stats.get(
                "mask", np.ones_like(action_norm_stats["min"], dtype=bool)
            )
            action_high, action_low = (
                np.array(action_norm_stats["max"]),
                np.array(action_norm_stats["min"]),
            )
        elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
            mask = action_norm_stats.get(
                "mask", np.ones_like(action_norm_stats["q01"], dtype=bool)
            )
            action_high, action_low = (
                np.array(action_norm_stats["q99"]),
                np.array(action_norm_stats["q01"]),
            )
        else:
            raise ValueError("Unsupported action/proprio normalization type detected!")

        action_dim = normalized_actions.shape[-1]
        repeat_factor = action_dim // action_high.shape[0]
        action_high = action_high.repeat(repeat_factor)
        action_low = action_low.repeat(repeat_factor)
        mask = mask * repeat_factor

        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low + 1e-8)
            + action_low,
            normalized_actions,
        )

        return actions

    @torch.no_grad()
    def predict_action_batch(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        pixel_values: torch.FloatTensor = None,
        env_obs=None,
        calculate_logprobs=True,
        calculate_values=True,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        do_sample = kwargs.pop("do_sample")

        if env_obs is not None:
            task_descriptions = [
                f"In: What action should the robot take to {t.lower()}?\nOut: "
                for t in env_obs["task_descriptions"]
            ]
            if env_obs["main_images"].ndim == 4:
                env_obs["main_images"] = env_obs["main_images"].unsqueeze(1)
            assert env_obs["main_images"].ndim == 5

            all_images = [
                env_obs["main_images"].permute(0, 1, 4, 2, 3)
            ]  # [B, 1, H, W, C] -> [B, 1, C, H, W]
            if self.vision_backbone.get_num_images_in_input() > 1:
                if env_obs["wrist_images"].ndim == 4:
                    env_obs["wrist_images"] = env_obs["wrist_images"].unsqueeze(1)
                assert env_obs["wrist_images"].ndim == 5
                wrist_imgs = env_obs["wrist_images"].permute(
                    0, 1, 4, 2, 3
                )  # [B, N_IMG, H, W, C] -> [B, N_IMG, C, H, W]
                all_images.extend(
                    [wrist_imgs[:, i] for i in range(wrist_imgs.shape[1])]
                )

            max_length = self.max_prompt_length
            device = next(self.parameters()).device
            precision = next(self.parameters()).dtype

            primary_image = all_images.pop(0)
            images = {"images": primary_image}
            inputs = self.input_processor(
                text=task_descriptions,
                images=images,
                proprio_states=env_obs["states"],
                padding="max_length",
                max_length=max_length,
            )

            if all_images:
                all_wrist_inputs = [
                    self.input_processor(
                        text=task_descriptions,
                        images={"images": wrist_image.unsqueeze(1)},
                        proprio_states=env_obs["states"],
                        padding="max_length",
                        max_length=max_length,
                    )
                    for wrist_image in all_images
                ]

                # Concatenate all images
                primary_pixel_values = inputs["pixel_values"]
                all_wrist_pixel_values = [
                    wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs
                ]
                inputs["pixel_values"] = torch.cat(
                    [primary_pixel_values] + all_wrist_pixel_values, dim=1
                )

            input_ids = inputs["input_ids"].to(device=device, dtype=torch.long)
            attention_mask = inputs["attention_mask"].to(
                device=device, dtype=torch.bool
            )
            pixel_values = inputs["pixel_values"].to(device=device, dtype=precision)

            B, N, C, H, W = pixel_values.shape
            pixel_values = pixel_values.reshape(B, N * C, H, W)

        forward_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
        }

        # assert first token is 1
        assert torch.all(input_ids[:, 0] == 1)
        assert torch.all(attention_mask[:, 0] == 1)
        # last token is space ` `
        assert torch.all(input_ids[:, -1] == 29871)
        assert torch.all(attention_mask[:, -1] == 1)

        n_prompt_tokens = input_ids.shape[-1] - 1
        # Calculate the number of multimodal image patch tokens.
        n_patches = (
            self.vision_backbone.get_num_patches()
            * self.vision_backbone.get_num_images_in_input()
        )

        # llm inputs
        input_ids, attention_mask = self._prepare_input_for_action_prediction(
            input_ids, attention_mask
        )
        assert torch.all(input_ids[:, -1] == STOP_INDEX)  # [B, L + act + 1, D]
        assert torch.all(
            attention_mask[:, -1 - self.action_dim * self.num_action_chunks :] == 1
        )  # [B, L + act + 1]

        # multimodal
        mm_embeddings, mm_attention_mask = self._build_embedding(
            input_ids, attention_mask, pixel_values
        )
        multimodal_position_ids = mm_attention_mask.cumsum(dim=1) - 1

        # Forward pass through language model
        outputs = self.language_model(
            input_ids=None,
            attention_mask=mm_attention_mask,
            position_ids=multimodal_position_ids,
            past_key_values=None,
            inputs_embeds=mm_embeddings,
            labels=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        # Extract hidden states for action tokens
        last_hidden_states = outputs.hidden_states[-1]  # (B, seq_len, D)
        assert last_hidden_states.shape[1] == mm_embeddings.shape[1]
        action_free_latent = self._extract_action_free_latent(last_hidden_states)

        logits_tensor = outputs.logits[
            :,
            n_patches + n_prompt_tokens : n_patches
            + n_prompt_tokens
            + self.action_dim * self.num_action_chunks,
            :,
        ]  # [B, act, vocab_size + 64]

        last_hidden_states = last_hidden_states[
            :, -self.action_dim * self.num_action_chunks - 1 : -1
        ]

        logits_tensor[..., : self.vocab_size - self.config.n_action_bins] = -torch.inf
        logits_tensor[..., self.vocab_size :] = -torch.inf

        if do_sample:
            processed_logits_tensor = logits_tensor / kwargs["temperature"]
            top_k = min(
                kwargs["top_k"], processed_logits_tensor.size(-1)
            )  # Safety check
            if top_k > 0:
                logits_warper = TopKLogitsWarper(
                    top_k
                )  # since here is logprob instead of logits, we use 0 instead of -inf
                processed_logits_tensor = logits_warper(None, processed_logits_tensor)
            processed_logprob_tensor = F.log_softmax(
                processed_logits_tensor, dim=-1
            )  # [B, act, vocab_size + 64]

            probs_tensor = torch.exp(
                processed_logprob_tensor
            )  # [B, act, vocab_size + 64]
            probs_flat = probs_tensor.view(
                -1, processed_logprob_tensor.shape[-1]
            )  # [B * act, vocab_size + 64]

            sample_flat = torch.multinomial(
                probs_flat, num_samples=1, replacement=True
            )  # [B * act, 1]
            idxs = sample_flat.view(
                processed_logprob_tensor.shape[0], processed_logprob_tensor.shape[1]
            )  # [B, act]
        else:
            processed_logits_tensor = logits_tensor
            idxs = processed_logits_tensor.argmax(dim=-1)  # [B, act]

        # assert torch.all(idxs >= 0) and torch.all(idxs < self.config.n_action_bins)
        # generated_ids = idxs + (self.vocab_size - self.config.n_action_bins)
        assert torch.all(
            idxs >= self.vocab_size - self.config.n_action_bins
        ) and torch.all(idxs < self.vocab_size)

        chunk_action_tokens = idxs.reshape(-1, self.action_dim)
        predicted_action_token_ids = chunk_action_tokens.cpu().numpy()
        discretized_actions = self.vocab_size - predicted_action_token_ids
        discretized_actions = np.clip(
            discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1
        )
        # normalized_actions = self.bin_centers[discretized_actions]
        normalized_actions = np.asarray(
            [self.bin_centers[da] for da in discretized_actions]
        )  # [B, dim]
        normalized_actions = normalized_actions.reshape(-1, self.action_dim)

        normalized_actions_for_predictor = normalized_actions.reshape(
            -1, self.num_action_chunks * self.action_dim
        )  # [batch_size, action_chunk * action_dim]

        # Unnormalize predicted actions
        actions = self._unnormalize_actions(normalized_actions, self.unnorm_key)
        actions = actions.reshape(idxs.shape)
        chunk_actions = torch.as_tensor(
            actions.reshape(-1, self.num_action_chunks, self.action_dim),
            device=action_free_latent.device,
            dtype=action_free_latent.dtype,
        )

        action_logits = processed_logits_tensor
        action_logits[..., : self.vocab_size - self.config.n_action_bins] = -torch.inf
        action_logits[..., self.vocab_size :] = -torch.inf

        chunk_logprobs = compute_logprobs_from_logits(logits=action_logits, target=idxs)

        prior_wcm_history = None
        prior_wcm_history_mask = None
        if self.add_value_head and calculate_values:
            if self.wcm_history is not None:
                prior_wcm_history = self.wcm_history.detach().clone()
                prior_wcm_history_mask = (
                    self.wcm_history_mask.detach().clone()
                    if self.wcm_history_mask is not None
                    else None
                )
            normalized_action_tensor = torch.from_numpy(
                normalized_actions_for_predictor
            ).to(device=action_free_latent.device, dtype=torch.float32)
            chunk_values, prediction_loss = self._wcm_step(
                action_free_latent,
                normalized_action_tensor,
                prior_history=prior_wcm_history,
                prior_history_mask=prior_wcm_history_mask,
                raw_action=chunk_actions,
                track_rollout_state=True,
            )
        else:
            chunk_values = torch.zeros_like(chunk_logprobs[..., :1])
            prediction_loss = torch.zeros_like(chunk_values[..., :1], dtype=torch.float32)

        chunk_action_tokens = idxs.reshape(-1, self.num_action_chunks, self.action_dim)

        forward_inputs["action_tokens"] = chunk_action_tokens
        if self.add_value_head and calculate_values:
            forward_inputs["wcm_action"] = chunk_actions.detach()
            # Keep the causal context used during rollout so actor training is
            # independent of mutable model state and minibatch ordering.
            forward_inputs["wcm_latent"] = action_free_latent.detach()
            if prior_wcm_history is None:
                history_dim = action_free_latent.shape[-1]
                prior_wcm_history = action_free_latent.new_zeros(
                    action_free_latent.shape[0], self.value_head.max_history, history_dim
                )
                prior_wcm_history_mask = torch.zeros(
                    action_free_latent.shape[0], self.value_head.max_history,
                    dtype=torch.bool, device=action_free_latent.device
                )
            else:
                # Rollout history grows from one to max_history; pad on the
                # left so stacked trajectory dictionaries have fixed shapes.
                history_dim = prior_wcm_history.shape[-1]
                history_len = min(prior_wcm_history.shape[1], self.value_head.max_history)
                padded_history = action_free_latent.new_zeros(
                    action_free_latent.shape[0], self.value_head.max_history, history_dim
                )
                padded_mask = torch.zeros(
                    action_free_latent.shape[0], self.value_head.max_history,
                    dtype=torch.bool, device=action_free_latent.device
                )
                padded_history[:, -history_len:] = prior_wcm_history[:, -history_len:]
                if prior_wcm_history_mask is None:
                    padded_mask[:, -history_len:] = True
                else:
                    padded_mask[:, -history_len:] = prior_wcm_history_mask[:, -history_len:]
                prior_wcm_history = padded_history
                prior_wcm_history_mask = padded_mask
            forward_inputs["wcm_history"] = prior_wcm_history.detach()
            forward_inputs["wcm_history_mask"] = prior_wcm_history_mask.detach()

        predict_loss = prediction_loss
        
        # # 绾喕绻氶幍鈧張澶庮洣鏉╂柨娲栭惃鍕炊闁插繘鍏橀弰顖濈箾缂侇厾娈?        # chunk_actions = chunk_actions.contiguous()
        # chunk_logprobs = chunk_logprobs.contiguous()
        # chunk_values = chunk_values.contiguous()

        # # 绾喕绻?forward_inputs 娑擃厾娈戝鐘诲櫤鏉╃偟鐢?        # if "action_tokens" in forward_inputs:
        #     forward_inputs["action_tokens"] = forward_inputs["action_tokens"].contiguous()
        # if "input_ids" in forward_inputs:
        #     forward_inputs["input_ids"] = forward_inputs["input_ids"].contiguous()
        # if "attention_mask" in forward_inputs:
        #     forward_inputs["attention_mask"] = forward_inputs["attention_mask"].contiguous()
        # if "pixel_values" in forward_inputs:
        #     forward_inputs["pixel_values"] = forward_inputs["pixel_values"].contiguous()

        result = {
            "prev_logprobs": chunk_logprobs,
            "prev_values": chunk_values,
            "forward_inputs": forward_inputs,
            "predict_loss": predict_loss,
        }

        return chunk_actions, result

    def preprocess_for_train(self, data):
        # action-token: [bsz, chunk-step, action-dim] -> [bsz, chunk-step x action-dim]
        for key in ["action_tokens"]:
            value = data[key]
            data[key] = value.reshape(
                value.shape[0],
                self.action_dim * self.num_action_chunks,
                *value.shape[3:],
            )
        return data

    def setup_config_and_processor(self, model_config, input_processor):
        self.vocab_size = (
            model_config.text_config.vocab_size - model_config.pad_to_multiple_of
        )
        self.bins = np.linspace(-1, 1, model_config.n_action_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0
        action_norm_stats = self._get_action_stats()
        self.min_action = np.array(action_norm_stats["q01"])
        self.max_action = np.array(action_norm_stats["q99"])
        self.action_scale = 1.0

        self.input_processor = input_processor

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        else:
            raise NotImplementedError

    def default_forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        pixel_values: torch.FloatTensor = None,
        output_hidden_states: bool = False,
        forward_inputs: Optional[dict[str, torch.Tensor]] = None,
        compute_logprobs: bool = False,
        compute_entropy: bool = False,
        compute_values: bool = False,
        use_cache: Optional[bool] = None,
        **kwargs,
    ):
        prior_wcm_history = None
        prior_wcm_history_mask = None
        action_tokens = None
        if forward_inputs is not None:
            forward_inputs = self.preprocess_for_train(forward_inputs)
            input_ids = forward_inputs["input_ids"]
            attention_mask = forward_inputs["attention_mask"]
            pixel_values = forward_inputs["pixel_values"]

            action_tokens = forward_inputs["action_tokens"]
            if self.add_value_head:
                prior_wcm_history = forward_inputs.get("wcm_history")
                prior_wcm_history_mask = forward_inputs.get("wcm_history_mask")

        if (compute_logprobs or compute_values) and action_tokens is None:
            raise ValueError(
                "OpenVLA RL training/evaluation with log-probabilities or values "
                "requires forward_inputs['action_tokens']."
            )

        assert torch.all(input_ids[:, 0] == 1)
        assert torch.all(attention_mask[:, 0] == 1)
        # last token is space ` `
        assert torch.all(input_ids[:, -1] == 29871)
        assert torch.all(attention_mask[:, -1] == 1)

        attention_mask = attention_mask.to(torch.long)
        # llm inputs
        input_ids, attention_mask = self._prepare_input_for_action_prediction(
            input_ids, attention_mask
        )
        assert torch.all(input_ids[:, -1] == STOP_INDEX)  # [B, L + act + 1, D]
        assert torch.all(
            input_ids[:, -self.action_dim * self.num_action_chunks - 2] == 29871
        )
        assert torch.all(
            attention_mask[:, -2 - self.action_dim * self.num_action_chunks :] == 1
        )  # [B, L + act + 1]

        # multimodal
        mm_embeddings, mm_attention_mask = self._build_embedding(
            input_ids, attention_mask, pixel_values
        )
        multimodal_position_ids = mm_attention_mask.cumsum(dim=1) - 1

        if compute_values:
            output_hidden_states = True

        # Forward pass through language model
        outputs = self.language_model(
            input_ids=None,
            attention_mask=mm_attention_mask,
            position_ids=multimodal_position_ids,
            past_key_values=None,
            inputs_embeds=mm_embeddings,
            labels=None,
            use_cache=use_cache,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        if not compute_logprobs and not compute_values:
            # if hasattr(outputs, 'logits') and outputs.logits is not None:
            #     outputs.logits = outputs.logits.contiguous()
            # if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            #     outputs.hidden_states = tuple(h.contiguous() for h in outputs.hidden_states)
            return outputs

        logprobs = None
        entropy = None
        if compute_logprobs:
            logits = outputs.logits[
                :, -self.action_dim * self.num_action_chunks - 1 : -1
            ]  # [B, action-dim, vocab-size]

            processed_logits_tensor = logits / kwargs["temperature"]
            top_k = min(
                kwargs["top_k"], processed_logits_tensor.size(-1)
            )  # Safety check
            if top_k > 0:
                logits_warper = TopKLogitsWarper(
                    top_k
                )  # since here is logprob instead of logits, we use 0 instead of -inf
                processed_logits_tensor = logits_warper(None, processed_logits_tensor)

            action_logits = processed_logits_tensor
            action_logits[
                ..., : self.vocab_size - self.config.n_action_bins
            ] = -torch.inf
            action_logits[..., self.vocab_size :] = -torch.inf

            logprobs = compute_logprobs_from_logits(
                logits=action_logits, target=action_tokens
            ) #.contiguous()

            if compute_entropy:
                entropy = compute_entropy_from_logits(logits=action_logits) #.contiguous()

        if self.add_value_head and compute_values:
            hidden_features = self._extract_action_free_latent(outputs.hidden_states[-1])
            normalized_action = self._decode_normalized_action_tokens(action_tokens)
            raw_action = forward_inputs.get("wcm_action") if forward_inputs is not None else None
            values, predict_loss = self._wcm_step(
                hidden_features,
                normalized_action,
                prior_history=prior_wcm_history,
                prior_history_mask=prior_wcm_history_mask,
                raw_action=raw_action,
                track_rollout_state=False,
            )
        else:
            values = None
            predict_loss = input_ids.new_zeros(
                (input_ids.shape[0], 1), dtype=torch.float32
            )


        result = {
            "logprobs": logprobs,
            "entropy": entropy,
            "values": values,
            "predict_loss": predict_loss, # [bs,1]
        }

        return result
