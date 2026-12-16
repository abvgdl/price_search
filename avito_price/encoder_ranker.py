import random
from contextlib import nullcontext

from .data import NONE

ROLES = {True: "[SELLER]", False: "[BUYER]"}
START = "[PRICE]"
END = "[/PRICE]"


def load_tokenizer(model_path, revision):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, revision=revision, use_fast=True, trust_remote_code=False
    )
    tokenizer.add_special_tokens({"additional_special_tokens": [*ROLES.values(), START, END]})
    return tokenizer


def encode_dialogue_candidates(dialogue, candidates, tokenizer, max_length):
    if not candidates:
        return []

    def token_ids(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    roles = [tokenizer.convert_tokens_to_ids(ROLES[message.side]) for message in dialogue.messages]
    messages = [token_ids(message.text) for message in dialogue.messages]
    prefix = [tokenizer.cls_token_id, *token_ids(dialogue.vertical)]
    start, end = tokenizer.convert_tokens_to_ids([START, END])
    sequences = []
    for candidate in candidates:
        index = candidate.message_index
        message = dialogue.messages[index]
        if message.side or message.text[candidate.start : candidate.end] != candidate.text:
            raise ValueError(f"Candidate is not a literal buyer span in row {dialogue.row_id}")
        span = [roles[index], start, *token_ids(candidate.text), end]
        prefix_limit = max_length - len(prefix) - len(span) - 1
        if prefix_limit < 0:
            raise ValueError(
                f"max_length is too small for the entire candidate in row {dialogue.row_id}"
            )

        before = []
        for role, message_ids in zip(roles[:index], messages[:index]):
            before.extend((role, *message_ids))
        before.extend((roles[index], *token_ids(message.text[: candidate.start])))
        after = token_ids(message.text[candidate.end :])
        for role, message_ids in zip(roles[index + 1 :], messages[index + 1 :]):
            after.extend((role, *message_ids))
        left = min(len(before), prefix_limit // 2)
        right = min(len(after), prefix_limit - left)
        left = min(len(before), prefix_limit - right)
        sequences.append(
            [
                *prefix,
                *(before[-left:] if left else []),
                *span,
                *after[:right],
                tokenizer.sep_token_id,
            ]
        )
    return sequences


def competitive_examples(dialogues, groups):
    for dialogue, candidates in zip(dialogues, groups):
        if dialogue.target in (None, NONE):
            continue
        labels = [int(candidate.text == dialogue.target) for candidate in candidates]
        if any(labels) and not all(labels):
            yield dialogue, candidates, labels


def select_device(config):
    import torch

    torch.set_num_threads(config["threads"])
    if config["device"] != "auto":
        device = torch.device(config["device"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable in this Python environment. Check the JupyterLab kernel and PyTorch installation."
            )
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(config, device):
    import torch

    if config["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def fit_ranker(tokenizer, examples, config, seed, device, on_epoch=None):
    import torch
    from transformers import AutoModelForSequenceClassification

    if not examples:
        raise ValueError(
            "Training needs dialogues with a correct candidate and a competing candidate"
        )
    torch.manual_seed(seed)
    ranker = AutoModelForSequenceClassification.from_pretrained(
        config["model"],
        revision=config["revision"],
        trust_remote_code=False,
        use_safetensors=True,
        num_labels=2,
    )
    ranker.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    ranker.to(device)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=config["learning_rate"])
    rng = random.Random(seed)
    indices = list(range(len(examples)))
    history = []
    for epoch in range(config["epochs"]):
        ranker.train()
        rng.shuffle(indices)
        epoch_loss = 0.0
        size = config["batch_size"]
        for offset in range(0, len(indices), size):
            batch = [examples[i] for i in indices[offset : offset + size]]
            inputs = tokenizer.pad(
                {"input_ids": [seq for seq, _ in batch]}, return_tensors="pt"
            ).to(device)
            inputs["labels"] = torch.tensor([label for _, label in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(config, device):
                result = ranker(**inputs)
            result.loss.backward()
            optimizer.step()
            epoch_loss += float(result.loss.detach()) * len(batch)
        history.append(epoch_loss / len(examples))
        print(f"Epoch {epoch + 1}: loss {history[-1]:.5f}", flush=True)
        if on_epoch is not None:
            on_epoch(epoch + 1, ranker, history[-1])
    return ranker, history


def score_ranker(ranker, tokenizer, dialogues, groups, config, device):
    sequence_groups = [
        encode_dialogue_candidates(d, g, tokenizer, config["max_length"])
        for d, g in zip(dialogues, groups)
    ]
    return score_encoded_groups(ranker, tokenizer, sequence_groups, config, device)


def score_encoded_groups(ranker, tokenizer, sequence_groups, config, device):
    import torch

    sequences = [sequence for group in sequence_groups for sequence in group]
    scores = []
    ranker.eval()
    with torch.inference_mode():
        size = config["batch_size"]
        for offset in range(0, len(sequences), size):
            batch = tokenizer.pad(
                {"input_ids": sequences[offset : offset + size]}, return_tensors="pt"
            ).to(device)
            with autocast_context(config, device):
                logits = ranker(**batch).logits
            scores.extend(logits.float().softmax(dim=-1)[:, 1].cpu().tolist())
    grouped = []
    offset = 0
    for group in sequence_groups:
        grouped.append(scores[offset : offset + len(group)])
        offset += len(group)
    return grouped
