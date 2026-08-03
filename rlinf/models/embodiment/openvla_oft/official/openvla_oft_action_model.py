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
from PIL import Image
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import (
    OpenVLAForActionPrediction as OpenVLAOFTForActionPrediction,
)
from prismatic.models.projectors import ProprioProjector
from prismatic.vla.constants import (
    IGNORE_INDEX,
)
from torch.nn.utils.rnn import pad_sequence
from transformers.generation import TopKLogitsWarper

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.wcm import (
    WCMValueDynamics,
    require_finite_tensor,
    wcm_prediction_loss,
)
from rlinf.models.embodiment.openvla_oft.openvla_utils import (
    find_checkpoint_file,
    load_component_state_dict,
    normalize_proprio,
)
from rlinf.utils.torch_functionals import pad_tensor_to_length
from rlinf.utils.utils import (
    compute_entropy_from_logits,
    compute_logprobs_from_logits,
)


class OpenVLAOFTRLConfig(OpenVLAConfig):
    def __init__(
        self,
        action_dim: int = 7,
        num_action_chunks: int = 8,
        add_value_head: bool = False,
        value_type: str = "chunk_level",
        proprio_dim: int = 7,
        use_proprio: bool = False,
        use_film: bool = False,
        max_prompt_length: int = 128,
        # Encoder-free WCM v2 adapter.  The default 384 matches the released
        # WCM checkpoint; the input is still the VLM hidden state, not a WCM
        # vision/language encoder output.
        wcm_latent_dim: int = 384,
        wcm_max_history: int = 3,
        wcm_trunk_depth: int = 6,
        wcm_trunk_heads: int = 8,
        wcm_trunk_mlp_ratio: float = 4.0,
        wcm_dropout: float = 0.1,
        wcm_value_hidden_dim: Optional[int] = None,
        wcm_dynamics_depth: int = 3,
        wcm_action_hidden_dim: Optional[int] = None,
        wcm_action_dim: Optional[int] = None,
        wcm_checkpoint_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        self.action_dim = action_dim
        self.num_action_chunks = num_action_chunks
        self.add_value_head = add_value_head
        self.value_type = value_type
        self.proprio_dim = proprio_dim
        self.use_proprio = use_proprio
        self.use_film = use_film
        self.max_prompt_length = max_prompt_length
        self.wcm_latent_dim = wcm_latent_dim
        self.wcm_max_history = wcm_max_history
        self.wcm_trunk_depth = wcm_trunk_depth
        self.wcm_trunk_heads = wcm_trunk_heads
        self.wcm_trunk_mlp_ratio = wcm_trunk_mlp_ratio
        self.wcm_dropout = wcm_dropout
        self.wcm_value_hidden_dim = wcm_value_hidden_dim
        self.wcm_dynamics_depth = wcm_dynamics_depth
        self.wcm_action_hidden_dim = wcm_action_hidden_dim
        self.wcm_action_dim = wcm_action_dim
        self.wcm_checkpoint_path = wcm_checkpoint_path

        super().__init__(**kwargs)


class OpenVLAOFTForRLActionPrediction(OpenVLAOFTForActionPrediction, BasePolicy):
    config_class = OpenVLAOFTRLConfig

    def __init__(
        self,
        config: OpenVLAOFTRLConfig,
    ) -> None:
        super().__init__(config)

        self.action_dim = config.action_dim
        self.num_action_chunks = config.num_action_chunks
        self.use_proprio = config.use_proprio
        self.proprio_projector = None
        if self.use_proprio:
            self.proprio_projector = ProprioProjector(
                llm_dim=config.text_config.hidden_size, proprio_dim=config.proprio_dim
            )
        self.use_film = config.use_film

        self.unnorm_key = config.unnorm_key

        self.hidden_size = self.config.text_config.hidden_size
        self.add_value_head = bool(config.add_value_head)
        self.wcm_history = None
        self.wcm_history_mask = None
        self.predict_state = None
        self.predict_loss = []
        if self.add_value_head:
            wcm_latent_dim = (
                384 if config.wcm_latent_dim is None else int(config.wcm_latent_dim)
            )
            wcm_max_history = (
                3 if config.wcm_max_history is None else int(config.wcm_max_history)
            )
            self.wcm_action_dim = int(config.wcm_action_dim or self.action_dim)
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
                trunk_depth=int(config.wcm_trunk_depth or 6),
                trunk_heads=int(config.wcm_trunk_heads or 8),
                trunk_mlp_ratio=float(config.wcm_trunk_mlp_ratio or 4.0),
                dropout=float(config.wcm_dropout or 0.1),
                value_hidden_dim=config.wcm_value_hidden_dim,
                dynamics_depth=int(config.wcm_dynamics_depth or 3),
                action_hidden_dim=config.wcm_action_hidden_dim,
                checkpoint_path=(
                    config.wcm_checkpoint_path
                    or os.environ.get("WCM_CHECKPOINT_PATH")
                    or None
                ),
                dtype=torch.float32,
                fsdp_force_full_precision=True,
            )

        self.max_prompt_length = config.max_prompt_length

    def clear_predict_state(self):
        """Reset recurrent WCM rollout state at an episode boundary."""

        self.wcm_history = None
        self.wcm_history_mask = None
        self.predict_state = None
        self.predict_loss = []

    def set_processor(self, processor):
        self.processor = processor

    def load_proprio_projector_weights(self, checkpoint_path_or_repo_id: str):
        """
        Load pre-trained weights for the proprio projector.

        Args:
            checkpoint_path_or_repo_id: Either a local path to checkpoint file or HF Hub repo ID
        """
        if self.proprio_projector is None:
            raise ValueError("Model was not initialized with use_proprio=True")

        checkpoint_path = find_checkpoint_file(
            checkpoint_path_or_repo_id, "proprio_projector"
        )
        state_dict = load_component_state_dict(checkpoint_path)
        self.proprio_projector.load_state_dict(state_dict)

    def prepare_inputs(self, env_obs):
        task_descriptions = [
            f"In: What action should the robot take to {t.lower()}?\nOut: "
            for t in env_obs["task_descriptions"]
        ]

        batchdata = {"input_ids": [], "attention_mask": [], "pixel_values": []}
        if self.config.use_proprio:
            batchdata["proprio"] = []

        for i in range(len(task_descriptions)):
            image = np.array(env_obs["main_images"][i])
            image = Image.fromarray(image).convert("RGB")
            prompt = task_descriptions[i]
            batch_feature = self.processor(prompt, image)

            pixel_values_list = [batch_feature["pixel_values"]]
            if self.vision_backbone.get_num_images_in_input() > 1:
                wrist_images = np.array(env_obs["wrist_images"][i])
                for idx in range(wrist_images.shape[0]):
                    wrist_image = Image.fromarray(wrist_images[idx]).convert("RGB")
                    wrist_batch_feature = self.processor(prompt, wrist_image)
                    pixel_values_list.append(wrist_batch_feature["pixel_values"])

            batch_feature["pixel_values"] = torch.cat(pixel_values_list, dim=1)

            input_ids = batch_feature["input_ids"]
            attention_mask = batch_feature["attention_mask"]
            pixel_values = batch_feature["pixel_values"]

            if not torch.all(input_ids[:, -1] == 29871):
                input_ids = torch.cat(
                    (
                        input_ids,
                        torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(
                            input_ids.device
                        ),
                    ),
                    dim=1,
                )
                attention_mask = torch.cat(
                    (
                        attention_mask,
                        torch.unsqueeze(torch.Tensor([True]).bool(), dim=0).to(
                            attention_mask.device
                        ),
                    ),
                    dim=1,
                )

            batchdata["input_ids"].append(input_ids)
            batchdata["attention_mask"].append(attention_mask)
            batchdata["pixel_values"].append(pixel_values)

            # Process proprioception
            if self.use_proprio:
                state = env_obs["states"][i]
                proprio_norm_stats = self.norm_stats[self.unnorm_key]["proprio"]
                norm_proprio = normalize_proprio(state, proprio_norm_stats)
                batchdata["proprio"].append(torch.from_numpy(norm_proprio))

        device = next(self.parameters()).device
        precision = next(self.parameters()).dtype

        batchdata["input_ids"] = [x.transpose(0, 1) for x in batchdata["input_ids"]]
        batchdata["attention_mask"] = [
            x.transpose(0, 1) for x in batchdata["attention_mask"]
        ]
        batchdata["input_ids"] = (
            pad_sequence(
                batchdata["input_ids"],
                batch_first=True,
                padding_value=self.processor.tokenizer.pad_token_id,
            )
            .squeeze(-1)
            .to(device)
        )
        batchdata["attention_mask"] = (
            pad_sequence(batchdata["attention_mask"], batch_first=True, padding_value=0)
            .squeeze(-1)
            .to(device)
        )

        padding_mask = batchdata["input_ids"].ne(self.processor.tokenizer.pad_token_id)
        assert torch.all(padding_mask == batchdata["attention_mask"].ne(0))
        padding_mask = ~padding_mask
        padding_mask = padding_mask.int()
        sorted_indices = torch.argsort(
            padding_mask, dim=1, descending=True, stable=True
        )
        batchdata["input_ids"] = torch.gather(batchdata["input_ids"], 1, sorted_indices)
        batchdata["attention_mask"] = torch.gather(
            batchdata["attention_mask"], 1, sorted_indices
        )

        batchdata["pixel_values"] = (
            torch.cat(batchdata["pixel_values"], dim=0).to(device).to(precision)
        )

        if self.use_proprio:
            batchdata["proprio"] = torch.stack(batchdata["proprio"], dim=0).to(device)

        assert torch.all(
            batchdata["attention_mask"].ne(0)
            == batchdata["input_ids"].ne(self.processor.tokenizer.pad_token_id)
        )

        input_ids = batchdata["input_ids"]
        attention_mask = batchdata["attention_mask"]
        pixel_values = batchdata["pixel_values"]
        proprio = batchdata.get("proprio", None)

        input_ids = pad_tensor_to_length(
            input_ids,
            max_seq_len=self.max_prompt_length,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            left_pad=True,
        )
        attention_mask = pad_tensor_to_length(
            attention_mask,
            max_seq_len=self.max_prompt_length,
            pad_token_id=0,
            left_pad=True,
        )
        assert torch.all(
            attention_mask.ne(0) == input_ids.ne(self.processor.tokenizer.pad_token_id)
        ), (
            "Invalid padding alignment after argsort/gather reordering: "
            "attention_mask and input_ids are no longer consistent."
        )

        return input_ids, attention_mask, pixel_values, proprio

    def _compute_logprobs_and_entropy(
        self,
        action_logits: torch.Tensor,
        action_tokens,
        compute_entropy: bool = False,
    ):
        """
        Compute logprobs and entropy from action logits and action tokens.

        Args:
            action_logits: Action logits, shape [B, action_dim * num_action_chunks, 256]
            action_tokens: Action token indices, relative indices [0, 256)
            compute_entropy: Whether to compute entropy

        Returns:
            logprobs: Computed logprobs, shape [B, action_dim * num_action_chunks]
            entropy: Computed entropy (optional), shape [B, action_dim * num_action_chunks]
        """

        logprobs = compute_logprobs_from_logits(
            logits=action_logits, target=action_tokens
        )

        result = {"logprobs": logprobs}

        if compute_entropy:
            entropy = compute_entropy_from_logits(logits=action_logits)
            result["entropy"] = entropy

        return result

    def _extract_action_free_latent(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the VLM token immediately before the action placeholders."""

        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected hidden states [B,L,D], got {tuple(hidden_states.shape)}"
            )
        action_tokens = self.action_dim * self.num_action_chunks
        if hidden_states.size(1) <= action_tokens:
            raise ValueError(
                "VLM sequence is shorter than its action suffix: "
                f"sequence={hidden_states.size(1)}, action_tokens={action_tokens}."
            )
        return hidden_states[:, -action_tokens - 1]

    def _decode_normalized_action_tokens(self, action_tokens: torch.Tensor) -> torch.Tensor:
        """Convert relative OpenVLA bins to a flat normalized macro-action."""

        if action_tokens.ndim == 3:
            action_tokens = action_tokens.reshape(action_tokens.shape[0], -1)
        if action_tokens.ndim != 2:
            raise ValueError(
                f"Expected action tokens [B,N] or [B,C,A], got {tuple(action_tokens.shape)}"
            )
        centers = torch.as_tensor(
            self.bin_centers,
            device=action_tokens.device,
            dtype=torch.float32,
        )
        return centers[action_tokens.to(torch.long)]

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
        """Map OpenVLA actions to the scale used by the WCM recipe."""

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
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        raw_action: Optional[torch.Tensor] = None,
        *,
        track_rollout_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute one WCM step from a VLM latent.

        ``history`` is the *prior* observation history and intentionally does
        not include ``latent``.  The current latent is appended here before
        running the action-free context/value branch.  Keeping this contract
        explicit is important for RLlib/RLinf replay: rollout metadata can be
        copied into a training minibatch without depending on mutable model
        state.  ``track_rollout_state`` is enabled only by environment
        inference; training calls use the supplied history and never leak state
        across unrelated minibatches.
        """

        if not self.add_value_head:
            zeros = latent.new_zeros((latent.shape[0], 1), dtype=torch.float32)
            empty = latent.new_zeros((latent.shape[0], 0, self.hidden_size))
            empty_mask = torch.zeros(
                (latent.shape[0], 0), dtype=torch.bool, device=latent.device
            )
            return zeros, zeros, empty, empty_mask
        if latent.ndim != 2 or latent.size(-1) != self.hidden_size:
            raise ValueError(
                f"Expected VLM latent [B,{self.hidden_size}], got {tuple(latent.shape)}"
            )
        if normalized_action.ndim == 3:
            normalized_action = normalized_action.reshape(normalized_action.shape[0], -1)
        if (
            normalized_action.ndim != 2
            or normalized_action.size(-1) % self.wcm_action_dim != 0
        ):
            raise ValueError(
                "Expected normalized action chunk [B,N], got "
                f"{tuple(normalized_action.shape)}"
            )

        require_finite_tensor("OpenVLA-OFT action-free VLM latent", latent)
        parameter = next(self.value_head.parameters())
        current = latent.to(device=parameter.device, dtype=parameter.dtype)
        prior_history = history
        prior_mask = history_mask
        if prior_history is None and track_rollout_state:
            if self.wcm_history is not None and self.wcm_history.shape[0] == current.shape[0]:
                prior_history = self.wcm_history
                prior_mask = self.wcm_history_mask

        if prior_history is None:
            prior_history = current.new_zeros((current.shape[0], 0, current.shape[-1]))
            prior_mask = torch.zeros(
                (current.shape[0], 0), dtype=torch.bool, device=current.device
            )
        else:
            if prior_history.ndim != 3 or prior_history.shape[0] != current.shape[0]:
                raise ValueError(
                    "WCM history must have shape [B,T,H] with the current batch size; "
                    f"got {tuple(prior_history.shape)} for batch {current.shape[0]}"
                )
            if prior_history.shape[-1] != self.hidden_size:
                raise ValueError(
                    "WCM history must contain raw VLM latents with width "
                    f"{self.hidden_size}, got {prior_history.shape[-1]}."
                )
            prior_history = prior_history.to(device=current.device, dtype=current.dtype)
            if prior_mask is None:
                prior_mask = torch.ones(
                    prior_history.shape[:2], dtype=torch.bool, device=current.device
                )
            else:
                if prior_mask.shape != prior_history.shape[:2]:
                    raise ValueError(
                        "WCM history mask must match history dimensions: "
                        f"{tuple(prior_mask.shape)} != {tuple(prior_history.shape[:2])}"
                    )
                prior_mask = prior_mask.to(device=current.device, dtype=torch.bool)
            if prior_history.shape[1] > self.value_head.max_history:
                prior_history = prior_history[:, -self.value_head.max_history :]
                prior_mask = prior_mask[:, -self.value_head.max_history :]

        history = torch.cat([prior_history, current.unsqueeze(1)], dim=1)
        history_mask = torch.cat(
            [prior_mask, torch.ones((current.shape[0], 1), dtype=torch.bool, device=current.device)],
            dim=1,
        )
        history = history[:, -self.value_head.max_history :]
        history_mask = history_mask[:, -self.value_head.max_history :]

        wcm_action = self._wcm_action_input(
            normalized_action, raw_action=raw_action
        )
        require_finite_tensor("OpenVLA-OFT WCM action", wcm_action)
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
        updated_history = history.detach()[:, -self.value_head.max_history :]
        updated_history_mask = history_mask.detach()[:, -self.value_head.max_history :]
        if track_rollout_state:
            self.wcm_history = updated_history
            self.wcm_history_mask = updated_history_mask
            self.predict_state = next_state.detach()

        if self.config.value_type == "action_level":
            values = values.expand(-1, self.num_action_chunks)
        elif self.config.value_type != "chunk_level":
            raise ValueError(
                f"Unsupported value_type={self.config.value_type!r}; expected "
                "'chunk_level' or 'action_level'."
            )
        return values.float(), prediction_loss.float(), updated_history, updated_history_mask

    def _discrete_prediction(
        self,
        multimodal_embeddings,
        multimodal_attention_mask,
        multimodal_position_ids,
        num_patches,
        num_prompt_tokens,
        do_sample=True,
        temperature=1,
        top_k=-1,
    ):
        """Run discrete action tokens prediction."""

        # Forward pass through language model
        language_model_output = self.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            position_ids=multimodal_position_ids,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=None,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )

        # Extract hidden states for action tokens
        last_hidden_states = language_model_output.hidden_states[
            -1
        ]  # (B, seq_len, hidden_size)

        # Prepare seq_indices for extracting action tokens (both logits and hidden states)
        batch_size = language_model_output.logits.shape[0]
        device = language_model_output.logits.device
        num_prompt_tokens_total = num_patches + num_prompt_tokens
        start_indices = num_prompt_tokens_total.unsqueeze(1)
        position_offsets = torch.arange(
            self.action_dim * self.num_action_chunks, device=device
        ).unsqueeze(0)
        seq_indices = (
            start_indices + position_offsets
        )  # Shape: [batch_size, action_dim * num_action_chunks]

        # Extract logits using seq_indices
        reponse_ids_logits = language_model_output.logits[
            torch.arange(batch_size, device=device).unsqueeze(-1), seq_indices, :
        ]  # Shape: [batch_size, action_dim * num_action_chunks, vocab_size]
        action_logits = reponse_ids_logits[
            ...,
            -self.config.n_action_bins
            - self.config.pad_to_multiple_of : -self.config.pad_to_multiple_of,
        ]  # Shape: [batch_size, action_dim * num_action_chunks, 256]

        if not do_sample:
            reponse_ids = action_logits.argmax(dim=-1)
            action_tokens = reponse_ids
        else:
            assert temperature > 0

            action_logits = action_logits / temperature
            top_k = min(top_k, action_logits.size(-1))  # Safety check
            if top_k > 0:
                logits_warper = TopKLogitsWarper(
                    top_k
                )  # since here is logprob instead of logits, we use 0 instead of -inf
                action_logits = logits_warper(None, action_logits)

            probs = torch.softmax(action_logits, dim=-1)

            probs_flat = probs.reshape(-1, probs.shape[-1])
            reponse_ids = torch.multinomial(probs_flat, num_samples=1, replacement=True)

            reponse_ids = reponse_ids.view(
                action_logits.shape[0], action_logits.shape[1]
            )
            action_tokens = reponse_ids

        final_reponse_ids = reponse_ids + (self.vocab_size - self.config.n_action_bins)

        assert torch.all(
            final_reponse_ids >= self.vocab_size - self.config.n_action_bins
        ) and torch.all(final_reponse_ids < self.vocab_size)

        predicted_action_token_ids = final_reponse_ids.cpu().numpy()
        discretized_actions = self.vocab_size - predicted_action_token_ids
        discretized_actions = np.clip(
            discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1
        )
        normalized_actions = self.bin_centers[discretized_actions]  # [B, chunks * action_dim]

        return (
            normalized_actions,
            action_logits,
            action_tokens,
            last_hidden_states,
        )

    @torch.no_grad()
    def predict_action_batch(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        pixel_values: torch.FloatTensor = None,
        proprio=None,
        env_obs=None,
        calculate_logprobs: Optional[bool] = None,
        calculate_values: Optional[bool] = None,
        # Backward-compatible aliases retained for older RLinf callers.
        calulate_logprobs: Optional[bool] = None,
        calulate_values: Optional[bool] = None,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if calculate_logprobs is None:
            calculate_logprobs = (
                True if calulate_logprobs is None else bool(calulate_logprobs)
            )
        if calculate_values is None:
            calculate_values = (
                True if calulate_values is None else bool(calulate_values)
            )
        # Log-probabilities are part of this policy's rollout contract and are
        # computed below even when the compatibility flag is false.  Keep the
        # argument accepted so generic RLinf callers can share one API.
        del calculate_logprobs
        do_sample = kwargs.pop("do_sample")

        if env_obs is not None:
            input_ids, attention_mask, pixel_values, proprio = self.prepare_inputs(
                env_obs
            )

        forward_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "proprio": proprio,
        }

        # last token is space ` `
        assert torch.all(input_ids[:, -1] == 29871)
        assert torch.all(attention_mask[:, -1] == 1)

        # Create fake labels tensor (needed for action mask)
        labels = input_ids.clone()
        labels[:] = IGNORE_INDEX

        # Get number of tokens in prompt (excluding the start token)
        num_prompt_tokens = (
            input_ids.ne(self.processor.tokenizer.pad_token_id).sum(dim=1) - 1
        )

        multimodal_embeddings, multimodal_attention_mask, multimodal_position_ids = (
            self._build_embedding(
                input_ids, attention_mask, pixel_values, labels, proprio
            )
        )

        # Calculate number of patches (including proprio token and/or diffusion timestep embedding if present)
        num_patches = (
            self.vision_backbone.get_num_patches()
            * self.vision_backbone.get_num_images_in_input()
        )
        use_proprio = self.proprio_projector is not None and proprio is not None
        if use_proprio:
            num_patches += 1

        normalized_actions, action_logits, action_tokens, last_hidden_states = (
            self._discrete_prediction(
                multimodal_embeddings,
                multimodal_attention_mask,
                multimodal_position_ids,
                num_patches,
                num_prompt_tokens,
                do_sample=do_sample,
                temperature=kwargs["temperature"],
                top_k=kwargs["top_k"],
            )
        )

        # Unnormalize predicted actions
        actions = self._unnormalize_actions(normalized_actions, self.unnorm_key)
        actions = actions.reshape(-1, self.num_action_chunks, self.action_dim)

        # Compute chunk logprobs (and critic values)
        logprobs_result = self._compute_logprobs_and_entropy(
            action_logits=action_logits,
            action_tokens=action_tokens,
            compute_entropy=False,
        )
        chunk_logprobs = logprobs_result["logprobs"]

        chunk_actions = torch.as_tensor(
            actions.reshape(-1, self.num_action_chunks, self.action_dim),
            device=last_hidden_states.device,
            dtype=last_hidden_states.dtype,
        )

        chunk_values = None
        prediction_loss = torch.zeros(
            (action_tokens.shape[0], 1),
            device=action_tokens.device,
            dtype=torch.float32,
        )
        action_free_latent = self._extract_action_free_latent(last_hidden_states)
        prior_wcm_history = None
        prior_wcm_history_mask = None
        if calculate_values and self.add_value_head:
            if self.wcm_history is not None:
                prior_wcm_history = self.wcm_history.detach().clone()
                prior_wcm_history_mask = (
                    self.wcm_history_mask.detach().clone()
                    if self.wcm_history_mask is not None
                    else None
                )
            normalized_action = torch.as_tensor(
                normalized_actions,
                device=action_free_latent.device,
                dtype=torch.float32,
            )
            chunk_values, prediction_loss, _, _ = self._wcm_step(
                action_free_latent,
                normalized_action,
                history=prior_wcm_history,
                history_mask=prior_wcm_history_mask,
                raw_action=chunk_actions,
                track_rollout_state=True,
            )
            forward_inputs["wcm_latent"] = action_free_latent.detach()
            if prior_wcm_history is None:
                prior_wcm_history = action_free_latent.new_zeros(
                    action_free_latent.shape[0], self.value_head.max_history,
                    action_free_latent.shape[-1]
                )
                prior_wcm_history_mask = torch.zeros(
                    action_free_latent.shape[0], self.value_head.max_history,
                    dtype=torch.bool, device=action_free_latent.device
                )
            else:
                history_len = min(
                    prior_wcm_history.shape[1], self.value_head.max_history
                )
                padded_history = action_free_latent.new_zeros(
                    action_free_latent.shape[0], self.value_head.max_history,
                    prior_wcm_history.shape[-1]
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
                prior_wcm_history, prior_wcm_history_mask = padded_history, padded_mask
            forward_inputs["wcm_history"] = prior_wcm_history.detach()
            forward_inputs["wcm_history_mask"] = prior_wcm_history_mask.detach()
        if chunk_values is None:
            chunk_values = torch.zeros_like(chunk_logprobs[..., :1])

        forward_inputs["action_tokens"] = action_tokens
        if self.add_value_head and calculate_values:
            forward_inputs["wcm_action"] = chunk_actions.detach()

        result = {
            "prev_logprobs": chunk_logprobs,
            "prev_values": chunk_values,
            "forward_inputs": forward_inputs,
            "predict_loss": prediction_loss,
        }

        return chunk_actions, result

    def _build_embedding(
        self, input_ids, attention_mask, pixel_values, labels, proprio=None
    ):
        # Prepare inputs by adding necessary tokens
        input_ids, attention_mask = self._prepare_input_for_action_prediction(
            input_ids, attention_mask
        )

        # Update labels tensor for action mask computation later
        labels = self._prepare_labels_for_action_prediction(labels, input_ids)

        padding_mask = input_ids.ne(self.processor.tokenizer.pad_token_id)

        assert torch.all(padding_mask == attention_mask.ne(0))
        padding_mask = padding_mask.int()
        sorted_indices = torch.argsort(
            padding_mask, dim=1, descending=True, stable=True
        )
        input_ids = torch.gather(input_ids, 1, sorted_indices)
        attention_mask = torch.gather(attention_mask, 1, sorted_indices)
        labels = torch.gather(labels, 1, sorted_indices)

        # Get input embeddings and action masks
        input_embeddings = self.get_input_embeddings()(input_ids)
        all_actions_mask = self._process_action_masks(labels)

        # Extract language embeddings
        language_embeddings = input_embeddings[~all_actions_mask].reshape(
            input_embeddings.shape[0], -1, input_embeddings.shape[2]
        )

        # Process vision features
        projected_patch_embeddings = self._process_vision_features(
            pixel_values, language_embeddings, self.use_film
        )

        # Add proprioceptive features if provided
        use_proprio = self.proprio_projector is not None and proprio is not None
        if use_proprio:
            proprio = torch.Tensor(proprio).to(
                projected_patch_embeddings.device,
                dtype=projected_patch_embeddings.dtype,
            )
            projected_patch_embeddings = self._process_proprio_features(
                projected_patch_embeddings, proprio, self.proprio_projector
            )

        # Zero out action token embeddings
        all_actions_mask = all_actions_mask.unsqueeze(-1)  # (B, seq_len, 1)
        input_embeddings = input_embeddings * ~all_actions_mask

        # Build multimodal embeddings and attention mask
        multimodal_embeddings, multimodal_attention_mask = (
            self._build_multimodal_attention(
                input_embeddings, projected_patch_embeddings, attention_mask
            )
        )
        multimodal_position_ids = (
            multimodal_attention_mask.long().cumsum(-1) - 1
        ).masked_fill(multimodal_attention_mask == 0, 1)
        return multimodal_embeddings, multimodal_attention_mask, multimodal_position_ids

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
        proprio: torch.FloatTensor = None,
        output_hidden_states: bool = False,
        forward_inputs: Optional[dict[str, torch.Tensor]] = None,
        compute_logprobs: bool = False,
        compute_entropy: bool = False,
        compute_values: bool = False,
        use_cache: Optional[bool] = None,
        **kwargs,
    ):
        action_tokens = None
        wcm_history = None
        wcm_history_mask = None
        wcm_action = None
        if forward_inputs is not None:
            input_ids = forward_inputs["input_ids"]
            attention_mask = forward_inputs["attention_mask"]
            pixel_values = forward_inputs["pixel_values"]
            proprio = forward_inputs["proprio"]
            action_tokens = forward_inputs["action_tokens"]
            wcm_history = forward_inputs.get("wcm_history")
            wcm_history_mask = forward_inputs.get("wcm_history_mask")
            wcm_action = forward_inputs.get("wcm_action")
        else:
            action_tokens = kwargs.get("action_tokens")

        if (compute_logprobs or compute_values) and action_tokens is None:
            raise ValueError(
                "OpenVLA-OFT RL training/evaluation with log-probabilities or "
                "values requires action_tokens."
            )

        # Create fake labels tensor (needed for action mask)
        labels = input_ids.clone()
        labels[:] = IGNORE_INDEX

        # num_prompt_tokens = input_ids.shape[-1] - 1
        num_prompt_tokens = (
            input_ids.ne(self.processor.tokenizer.pad_token_id).sum(dim=1) - 1
        )

        # last token is space ` `
        assert torch.all(input_ids[:, -1] == 29871)
        assert torch.all(attention_mask[:, -1] == 1)

        attention_mask = attention_mask.to(torch.long)

        multimodal_embeddings, multimodal_attention_mask, multimodal_position_ids = (
            self._build_embedding(
                input_ids, attention_mask, pixel_values, labels, proprio
            )
        )

        # Calculate number of patches (including proprio token and/or diffusion timestep embedding if present)
        num_patches = (
            self.vision_backbone.get_num_patches()
            * self.vision_backbone.get_num_images_in_input()
        )
        use_proprio = self.proprio_projector is not None and proprio is not None
        if use_proprio:
            num_patches += 1

        if compute_values:
            output_hidden_states = True

        # Forward pass through language model
        outputs = self.language_model(
            input_ids=None,
            attention_mask=multimodal_attention_mask,
            position_ids=multimodal_position_ids,
            past_key_values=None,
            inputs_embeds=multimodal_embeddings,
            labels=None,
            use_cache=use_cache,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        if not compute_logprobs and not compute_values:
            return outputs

        # Prepare seq_indices for extracting action tokens (both logits and hidden states)
        batch_size = outputs.logits.shape[0]
        device = outputs.logits.device
        num_prompt_tokens_total = num_patches + num_prompt_tokens
        start_indices = num_prompt_tokens_total.unsqueeze(1)
        position_offsets = torch.arange(
            self.action_dim * self.num_action_chunks, device=device
        ).unsqueeze(0)
        seq_indices = (
            start_indices + position_offsets
        )  # Shape: [batch_size, action_dim * num_action_chunks]

        logprobs = None
        entropy = None
        if compute_logprobs:
            # Extract logits using seq_indices
            reponse_ids_logits = outputs.logits[
                torch.arange(batch_size, device=device).unsqueeze(-1), seq_indices, :
            ]  # Shape: [batch_size, action_dim * num_action_chunks, vocab_size]
            action_logits = reponse_ids_logits[
                ...,
                -self.config.n_action_bins
                - self.config.pad_to_multiple_of : -self.config.pad_to_multiple_of,
            ]  # Shape: [batch_size, action_dim * num_action_chunks, 256]

            action_logits = action_logits / kwargs["temperature"]
            top_k = min(kwargs["top_k"], action_logits.size(-1))  # Safety check
            if top_k > 0:
                logits_warper = TopKLogitsWarper(
                    top_k
                )  # since here is logprob instead of logits, we use 0 instead of -inf
                action_logits = logits_warper(None, action_logits)

            logprobs_result = self._compute_logprobs_and_entropy(
                action_logits=action_logits,
                action_tokens=action_tokens,
                compute_entropy=compute_entropy,
            )
            logprobs = logprobs_result["logprobs"]
            entropy = logprobs_result.get("entropy")

        if compute_values and self.add_value_head:
            last_hidden_states = outputs.hidden_states[-1]
            hidden_features = self._extract_action_free_latent(last_hidden_states)
            if action_tokens is None:
                raise ValueError("action_tokens are required to compute WCM values.")
            normalized_action = self._decode_normalized_action_tokens(action_tokens)
            values, predict_loss, _, _ = self._wcm_step(
                hidden_features,
                normalized_action,
                history=wcm_history,
                history_mask=wcm_history_mask,
                raw_action=wcm_action,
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
            "predict_loss": predict_loss,
        }

        return result
