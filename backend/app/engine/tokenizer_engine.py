"""
Tokenizer Engine for formatting chat prompts, extracting token IDs,
and tracking exact user-prompt token spans for attribution.
"""

from typing import List, Dict, Any, Tuple, Optional
import torch


def prepare_chat_inputs(
    tokenizer: Any,
    prompt: str,
    history: List[Dict[str, str]],
    device: str = "cpu",
    system_instruction: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Format conversation history + prompt with the model's chat template,
    tokenize it, and identify the token span corresponding to the user's prompt.
    """
    prefix_msgs = [{"role": "system", "content": system_instruction}] if system_instruction else []
    messages = prefix_msgs + list(history) + [{"role": "user", "content": prompt}]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        # Measure prefix up to user content to isolate user prompt tokens
        prefix_only = tokenizer.apply_chat_template(
            prefix_msgs + list(history) + [{"role": "user", "content": ""}],
            tokenize=False,
            add_generation_prompt=False,
        )
        # Fallback estimation using raw prompt token length
        prefix_ids = tokenizer(prefix_only, add_special_tokens=False)["input_ids"]
        prompt_only_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    else:
        full_text = prompt
        prefix_ids = []
        prompt_only_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    encoded = tokenizer(full_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    all_ids = [int(x) for x in input_ids[0].tolist()]
    tokens = [tokenizer.decode([tid]) for tid in all_ids]

    # Best-effort match for user prompt token span inside full sequence
    user_start = max(0, len(prefix_ids) - 2) if prefix_ids else 0
    user_end = min(len(all_ids), user_start + len(prompt_only_ids) + 2)
    if prompt_only_ids:
        for i in range(max(0, len(all_ids) - len(prompt_only_ids) + 1)):
            if all_ids[i : i + len(prompt_only_ids)] == prompt_only_ids:
                user_start = i
                user_end = i + len(prompt_only_ids)
                break

    token_info = {
        "formatted_prompt": full_text,
        "input_ids": all_ids,
        "tokens": tokens,
        "user_token_start": user_start,
        "user_token_end": user_end,
    }
    return {"input_ids": input_ids, "attention_mask": attention_mask}, token_info
