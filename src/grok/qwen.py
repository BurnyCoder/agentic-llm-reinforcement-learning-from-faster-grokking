"""Local text policy for the pilot in reports/preregistration.md.

Store the exact conditioning tokens and sampled scores of each call. Qwen's
cached recurrent decoder and full-sequence replay can differ numerically.
The update gate in training.loss_part checks this before any optimizer step.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# Pin the weights and tokenizer together. TRL supplies the training template.
REVISIONS = {
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
}
CONTEXT = 8192
OUTPUT = 512
TEMPERATURE = 0.8


def _log_probs(logits, labels):
    """Negative cross-entropy gives each chosen token's full-softmax log probability."""
    return -F.cross_entropy(logits.float() / TEMPERATURE, labels, reduction="none")


class Qwen:
    """One independent BF16 base with trainable attention adapters on one CUDA GPU."""

    def __init__(self, size: str, log):
        if size not in REVISIONS:
            raise ValueError(f"Unknown Qwen3.5 policy size {size!r}")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The policy requires a local CUDA GPU with BF16 support")
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM
        from trl.chat_template_utils import qwen3_5_nothink_training_chat_template

        self.log = log
        self.device = torch.device("cuda", torch.cuda.current_device())
        name, revision = f"Qwen/Qwen3.5-{size}", REVISIONS[size]
        log("qwen_loading", model=name, revision=revision, device=str(self.device))
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        # Preserve the assistant prefix across tool results and follow-up requests.
        # https://github.com/huggingface/trl/blob/v1.21.0/trl/chat_templates/qwen3_5_nothink_training.jinja
        self.tokenizer.chat_template = qwen3_5_nothink_training_chat_template
        # This class ignores the checkpoint's unused vision and MTP weights.
        # https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1736-L1809
        base, info = Qwen3_5ForCausalLM.from_pretrained(
            name, revision=revision, dtype=torch.bfloat16, device_map={"": self.device},
            attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info.values()):
            raise RuntimeError(f"Incomplete text checkpoint {info!r}")
        if any(p.device != self.device for p in base.parameters()) or base.dtype != torch.bfloat16:
            raise RuntimeError("Policy placement or base dtype differs from the pilot")
        # Qwen chat turns end at im_end, base documents at endoftext.
        # https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer_config.json
        self.stop_ids = self.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        if self.stop_ids != [self.tokenizer.eos_token_id,base.config.eos_token_id]:
            raise RuntimeError("Unexpected Qwen turn and document delimiters")

        # Only full-attention layers have separate q_proj and v_proj modules.
        # https://huggingface.co/docs/peft/en/package_reference/lora
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, target_modules=["q_proj", "v_proj"],
            r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        )
        self.model = get_peft_model(base, config)
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        trainable = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        # Two matrices (A and B) per projection. Reject any accidentally unfrozen base.
        if (len(trainable) != 4 * base.config.layer_types.count("full_attention")
                or any(".lora_" not in n for n in trainable)):
            raise RuntimeError(f"Unexpected adapter parameters {list(trainable)}")
        self.optimizer = torch.optim.AdamW(trainable.values(), lr=2e-5, weight_decay=0.)
        log("qwen_ready", model=name, trainable=sum(p.numel() for p in trainable.values()),
            allocated_mib=torch.cuda.memory_allocated(self.device) / 2**20)

    @torch.no_grad()
    def generate(self, messages, tools):
        """Sample one assistant turn and retain the stop token for policy learning."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, enable_thinking=False, add_generation_prompt=True,
            tokenize=True, return_tensors="pt", return_dict=False, truncation=False,
        )[0].cpu()
        # Record the rendered context including tool definitions and injected headers.
        self.log("prompt", content=self.tokenizer.decode(
            prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        ))
        limit = min(OUTPUT, CONTEXT - prompt.numel())
        if limit <= 0:
            raise ValueError("No generation space left in the policy context")
        ids = prompt.unsqueeze(0).to(self.device)
        self.model.eval()
        # Transformers returns processed scores *after* temperature scaling.
        # https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/utils.py#L3246-L3277
        out = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=limit,
            do_sample=True, temperature=TEMPERATURE, top_k=0, top_p=1.0,
            eos_token_id=self.stop_ids, pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            return_dict_in_generate=True, output_scores=True, disable_compile=True,
        )
        chosen = out.sequences[0, prompt.numel():]
        # Reduce individual score rows to avoid a second full [tokens, vocabulary] allocation.
        sampled = torch.cat([
            row.float().log_softmax(-1).gather(1, token.view(1, 1)).view(1)
            for row, token in zip(out.scores, chosen, strict=True)
        ]).cpu()
        actions = chosen.cpu()
        visible = actions[:-1] if actions[-1].item() in self.stop_ids else actions
        text = self.tokenizer.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return text, (prompt, actions), sampled

    def replay(self, call):
        """Differentiate the sampled tokens only, conditioned on their original prefix."""
        prompt, actions = call
        if not prompt.numel() or not actions.numel() or prompt.numel() + actions.numel() > CONTEXT:
            raise ValueError("Invalid token lengths for replay")
        # The last prompt position predicts the first action. Exclude the final input
        # token so that the last returned logit predicts the final sampled token.
        ids = torch.cat((prompt, actions))[:-1].unsqueeze(0).to(self.device)
        self.model.train()
        logits = self.model(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            use_cache=False, logits_to_keep=actions.numel(),
        ).logits[0]
        # Recompute short FP32 softmax blocks in backward instead of retaining all of them.
        # https://docs.pytorch.org/docs/stable/checkpoint.html
        return torch.cat([
            checkpoint(_log_probs, block, labels, use_reentrant=False, preserve_rng_state=False)
            for block, labels in zip(logits.split(32), actions.to(self.device).split(32), strict=True)
        ])
