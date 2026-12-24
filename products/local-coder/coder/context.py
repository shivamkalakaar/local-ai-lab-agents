"""Append-only native chat messages between explicit compactions."""

import html
import json

from .harness_config import REMINDER, SUMMARY, SYSTEM, HarnessConfig
from .llm import wire_size

__all__ = ["SYSTEM", "REMINDER", "SUMMARY", "Context", "ContextFull", "cap_result", "result_message"]


class ContextFull(ValueError):
    pass


def result_message(call_id, status, text, reminder=REMINDER):
    # Keep source code verbatim when wrapping results (comparisons, JSX, shell redirects).
    text = text.replace("</tool_result", "&lt;/tool_result").replace("<tool_result", "&lt;tool_result")
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": f'<tool_result status="{html.escape(status, quote=True)}">\n{text}'
        f"\n</tool_result>\n{reminder}",
    }


def cap_result(text, budget):
    raw = text.encode()
    if len(raw) <= budget:
        return text
    keep = max(0, budget - 80)
    head = keep // 3
    return (
        raw[:head].decode(errors="ignore")
        + "\n[Result clipped to fit. Request a smaller window.]\n"
        + raw[len(raw) - (keep - head) :].decode(errors="ignore")
    )


class Context:
    def __init__(self, system=SYSTEM, harness=None):
        self.messages = [{"role": "system", "content": system}]
        self.anchor = None
        harness = harness if harness is not None else HarnessConfig()
        self.prompts, self.compaction = harness.prompts, harness.compaction

    def record_usage(self, tools, effort, usage):
        if usage.get("prompt_tokens"):
            self.anchor = (tuple(self.messages), tools, effort, usage["prompt_tokens"])

    def fit(self, model, tools, effort, max_tokens, summarize, emit):
        budget = model.n_ctx - max_tokens
        if budget <= 0:
            raise ContextFull("The runtime context must exceed the reserved output.")

        def size(messages):
            if model.hosted and self.anchor:
                prior, schemas, last_effort, tokens = self.anchor
                if schemas == tools and effort == last_effort and tuple(messages[: len(prior)]) == prior:
                    tail = messages[len(prior) :]
                    return tokens + sum(wire_size(m) + 16 for m in tail)
            return model.count(messages, tools, effort)

        knobs, prompts = self.compaction, self.prompts
        before = size(self.messages)
        if before <= budget * knobs.trigger:
            return before
        work = self.messages.copy()
        # A group begins at the assistant call and includes all its tool results.
        groups = []
        for i, message in enumerate(work[1:], 1):
            if message["role"] == "tool":
                groups[-1].append(i)
            else:
                groups.append([i])
        old = [g for g in groups[:-1] if work[g[0]]["role"] != "user"]
        target = int(budget * knobs.target)
        current = before
        masked = 0
        for group in old if knobs.mask_old_results else []:
            if current <= target:
                break
            changed = False
            for i in group[1:]:
                m = work[i]
                stub = result_message(m["tool_call_id"], "cleared", prompts.cleared, prompts.reminder)
                if len(stub["content"]) < len(m["content"]):
                    work[i] = stub
                    changed = True
            if changed:
                masked += 1
                current = size(work)
        summarized = False
        summary = None
        if current > target and old and knobs.summarize:
            drop = {i for g in old for i in g}
            retained = [m for i, m in enumerate(work) if i not in drop]
            if size(retained) > budget:
                raise ContextFull("User messages and the latest exchange exceed the available context.")
            history = json.dumps(work[1 : max(drop) + 1], ensure_ascii=False)
            # The auxiliary request also needs room for its own template and output.
            history = cap_result(history, max(128, budget - knobs.history_reserve))
            summary = summarize(prompts.summary, history)
            if summary:
                first = min(drop)
                work = [
                    m if i != first else {"role": "assistant", "content": prompts.summary_prefix + summary}
                    for i, m in enumerate(work)
                    if i == first or i not in drop
                ]
                summarized = True
                current = size(work)
        if current > budget:
            raise ContextFull("User messages and the latest exchange exceed the available context.")
        if masked or summarized:
            self.messages = work
            self.anchor = None
            event = {
                "type": "compaction",
                "tokens_before": before,
                "tokens_after": current,
                "masked_groups": masked,
                "summarized": summarized,
            }
            if summarized:
                event["summary"] = summary  # logged so traces show what the model kept
            emit(event)
        return current
