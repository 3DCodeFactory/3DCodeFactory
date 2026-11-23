"""Trajectory compaction segmentation, multimodal preservation, and turn-level loss masking."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import zlib
from .storage import read, save


PROTOCOL_TAG_RE = re.compile(
    r"</?(?:invoke|parameter|function_calls|tool_call|tool_response|tool_result|antml\b)\b"
    r"|<\s*\|\s*DSML\s*\|"
    r"|｜\s*DSML\s*｜"
    r"|<\|(?:im_end|endoftext|tool_calls?)\|>",
    re.IGNORECASE,
)
THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
PSEUDO_CALL_RE = re.compile(
    r'(?:^|\n)\s*(?:::|```(?:json)?\s*)?\{\s*"(?:command|file_path|tool_calls|function)"\s*:',
    re.MULTILINE,
)
RUNTIME_EXCEPTION_RE = re.compile(
    r"Traceback \(most recent call last\):|"
    r"\b(?:SyntaxError|ReferenceError|TypeError|NameError|IndentationError|InputValidationError):|"
    r"\[error\] tool reported failure|"
    r"\bunknown tool\b",
    re.IGNORECASE,
)
ACTION_INTENT_RE = re.compile(
    r"^(?:let me|i will|i'll|now let's|going to|let's|ok\.?|go\.?|now\.?|here\.?|wait\.?)\b",
    re.IGNORECASE,
)


def _estimate_tokens(message):
    text = json.dumps(message, ensure_ascii=False)
    return max(1, len(text) // 4)


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return ""


def _extract_thinking(content):
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "thinking":
                parts.append(str(item.get("thinking", "")))
        return "\n".join(parts)
    return ""


def _extract_images(content):
    images = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image_url":
                obj = item.get("image_url")
                url = obj.get("url", "") if isinstance(obj, dict) else str(obj or "")
                if url.startswith("data:image/") and ";base64," in url:
                    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                    images.append(hashlib.sha256(raw).hexdigest())
            elif item.get("type") == "image":
                src = item.get("source")
                if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
                    raw = base64.b64decode(str(src["data"]), validate=True)
                    images.append(hashlib.sha256(raw).hexdigest())
            elif item.get("type") == "tool_result" and isinstance(item.get("content"), list):
                images.extend(_extract_images(item["content"]))
    return images


def _is_compaction_boundary(item):
    if not isinstance(item, dict):
        return False
    return (
        item.get("type") in {"compact_boundary", "compaction", "summary"}
        or item.get("subtype") == "compact_boundary"
        or item.get("compacted") is True
    )


def normalize_trajectory_messages(records):
    """Normalize raw trajectory records (OpenAI messages or stream events) into chat messages."""
    messages = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if _is_compaction_boundary(item):
            messages.append({"role": "system", "content": item.get("summary", "[compaction_boundary]"), "compaction_boundary": True})
            continue
        if "role" in item:
            messages.append(deepcopy(item))
            continue
        if item.get("tool") and "observation" in item:
            continue
        msg = item.get("message")
        if isinstance(msg, dict) and "role" in msg:
            messages.append(deepcopy(msg))
    return messages


def segment_at_compaction(records, compact_window_tokens=393216):
    """Segment a multi-turn trajectory at compaction boundaries or token window limits."""
    messages = normalize_trajectory_messages(records)
    if not messages:
        return []
    prefix = [m for m in messages[:2] if m.get("role") in {"system", "user"} and not m.get("compaction_boundary")]
    segments = []
    current = []
    tokens = 0
    for msg in messages:
        if msg.get("compaction_boundary"):
            if any(m.get("role") == "assistant" for m in current):
                segments.append(current)
            summary_msg = {"role": "user", "content": msg.get("content", "[compacted_context]"), "loss_mask": True}
            current = [deepcopy(m) for m in prefix[:1]] + [summary_msg]
            tokens = sum(_estimate_tokens(m) for m in current)
            continue
        est = _estimate_tokens(msg)
        if (
            msg.get("role") == "assistant"
            and tokens + est > compact_window_tokens
            and any(m.get("role") == "assistant" for m in current)
        ):
            segments.append(current)
            current = [deepcopy(m) for m in prefix]
            tokens = sum(_estimate_tokens(m) for m in current)
        current.append(deepcopy(msg))
        tokens += est
    if current and any(m.get("role") == "assistant" for m in current):
        segments.append(current)
    return segments


def _has_repetitive_loop(text):
    if not text:
        return False
    raw_bytes = text.encode("utf-8")
    if len(raw_bytes) >= 4000 and len(zlib.compress(raw_bytes)) / len(raw_bytes) < 0.10:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    counts = {}
    for line in lines:
        if len(line) >= 4:
            counts[line] = counts.get(line, 0) + 1
            if counts[line] >= 8 and counts[line] * len(line) >= 120:
                return True
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
    if len(sentences) >= 8:
        for i in range(len(sentences) - 7):
            window = sentences[i : i + 8]
            if sum(1 for s in window if len(s) <= 40 and ACTION_INTENT_RE.match(s)) >= 6:
                return True
    return False


def _tool_observation_failed(observation_content):
    text = _extract_text(observation_content)
    if not text:
        return False
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        if parsed.get("is_error") is True:
            return True
        if isinstance(parsed.get("exit_code"), int) and parsed["exit_code"] != 0:
            return True
        stderr = str(parsed.get("stderr") or "")
        stdout = str(parsed.get("stdout") or "")
        if RUNTIME_EXCEPTION_RE.search(stderr) or RUNTIME_EXCEPTION_RE.search(stdout):
            return True
    return bool(RUNTIME_EXCEPTION_RE.search(text))


def apply_turn_loss_masks(messages, trained_call_ids=None):
    """Apply paper loss-masking rules to a trajectory segment.

    Non-assistant turns receive loss_mask=True. Assistant turns default to
    loss_mask=False (trainable), except turns exhibiting tool execution errors,
    protocol format leakage, repetitive reasoning loops, or abnormal truncation,
    which receive loss_mask=True while preserving subsequent self-correction turns.
    """
    if trained_call_ids is None:
        trained_call_ids = set()
    result = deepcopy(messages)
    for idx, msg in enumerate(result):
        if "loss_mask" in msg and not isinstance(msg["loss_mask"], bool):
            raise ValueError(f"messages[{idx}].loss_mask must be boolean")

    tool_failures = set()
    for msg in result:
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            if _tool_observation_failed(msg.get("content")):
                tool_failures.add(msg["tool_call_id"])
        elif isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id"):
                    if block.get("is_error") is True or _tool_observation_failed(block.get("content")):
                        tool_failures.add(block["tool_use_id"])

    image_hashes = []
    for idx, msg in enumerate(result):
        image_hashes.extend(_extract_images(msg.get("content")))
        role = msg.get("role")
        if role != "assistant":
            msg["loss_mask"] = True
            continue
        upstream_masked = msg.get("loss_mask") is True
        reasons = list(msg.get("_turn_mask_rules", []))
        raw_content = msg.get("content")
        content_text = _extract_text(raw_content)
        thinking_blocks = _extract_thinking(raw_content)
        reasoning_text = "\n".join(x for x in (str(msg.get("reasoning_content") or ""), thinking_blocks) if x)
        combined_text = content_text + "\n" + reasoning_text
        calls = list(msg.get("tool_calls") or [])
        anthropic_uses = [b for b in raw_content if isinstance(b, dict) and b.get("type") == "tool_use"] if isinstance(raw_content, list) else []
        call_ids = [c.get("id") for c in calls if isinstance(c, dict) and c.get("id")] + [
            u.get("id") for u in anthropic_uses if u.get("id")
        ]
        call_args_parts = [str(c.get("function", {}).get("arguments", "")) for c in calls if isinstance(c, dict)] + [
            json.dumps(u.get("input", ""), ensure_ascii=False) for u in anthropic_uses
        ]
        call_args_text = "\n".join(call_args_parts)
        has_calls = bool(calls or anthropic_uses)

        if PROTOCOL_TAG_RE.search(combined_text) or PROTOCOL_TAG_RE.search(call_args_text) or THINK_TAG_RE.search(content_text):
            reasons.append("protocol_leakage")
        if not has_calls and PSEUDO_CALL_RE.search(combined_text):
            reasons.append("protocol_leakage")
        if _has_repetitive_loop(content_text) or _has_repetitive_loop(reasoning_text):
            reasons.append("repetitive_reasoning_loop")
        if any(cid in tool_failures for cid in call_ids):
            reasons.append("tool_execution_error")
        if any(cid in trained_call_ids for cid in call_ids):
            reasons.append("duplicate_tool_target")
        if msg.get("finish_reason") == "length" or msg.get("stop_reason") == "max_tokens" or (
            not content_text.strip() and not reasoning_text.strip() and not has_calls
        ):
            reasons.append("abnormal_ending")

        dedup_reasons = []
        for r in reasons:
            if r not in dedup_reasons:
                dedup_reasons.append(r)
        if dedup_reasons:
            msg["_turn_mask_rules"] = dedup_reasons
        msg["loss_mask"] = bool(upstream_masked or dedup_reasons)
        if not msg["loss_mask"]:
            for cid in call_ids:
                trained_call_ids.add(cid)

    trainable_turns = sum(1 for m in result if m.get("role") == "assistant" and m.get("loss_mask") is False)
    masked_turns = sum(1 for m in result if m.get("role") == "assistant" and m.get("loss_mask") is True)
    return {
        "messages": result,
        "quarantined": trainable_turns == 0,
        "trainable_assistant_turns": trainable_turns,
        "masked_assistant_turns": masked_turns,
        "image_sha256": image_hashes,
    }


def export_sft_trajectory(trajectory_path, output_path=None, compact_window_tokens=393216, task_id=None, backend=None):
    """Segment a trajectory at compaction boundaries, apply turn-level loss masks, and save SFT export."""
    records = read(trajectory_path)
    if not isinstance(records, list):
        records = [records]
    raw_segments = segment_at_compaction(records, compact_window_tokens=compact_window_tokens)
    trained_call_ids = set()
    segments = []
    quarantined = 0
    total_trainable = 0
    total_masked = 0
    all_images = []
    for idx, seg in enumerate(raw_segments):
        processed = apply_turn_loss_masks(seg, trained_call_ids=trained_call_ids)
        entry = {
            "segment_index": idx,
            "task_id": task_id,
            "backend": backend,
            **processed,
        }
        segments.append(entry)
        if processed["quarantined"]:
            quarantined += 1
        total_trainable += processed["trainable_assistant_turns"]
        total_masked += processed["masked_assistant_turns"]
        all_images.extend(processed["image_sha256"])
    report = {
        "task_id": task_id,
        "backend": backend,
        "compact_window_tokens": compact_window_tokens,
        "segment_count": len(segments),
        "trainable_segment_count": len(segments) - quarantined,
        "quarantined_segment_count": quarantined,
        "trainable_assistant_turns": total_trainable,
        "masked_assistant_turns": total_masked,
        "image_sha256": all_images,
        "segments": segments,
    }
    if output_path is not None:
        save(output_path, report)
    return report
