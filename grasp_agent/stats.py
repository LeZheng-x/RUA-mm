"""Account for all model calls, including invalid actions and their retries."""

import json
import math
import os
from time import monotonic


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def usage(response):
    """Only pass accounting fields across the local relay."""
    data = response.get("usage") or {}
    if not isinstance(data, dict):
        data = {}
    tokens = {}
    for key, alias in (
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        value = number(data.get(key, data.get(alias)))
        if value is not None and value.is_integer():
            tokens[key] = int(value)
    if "input_tokens" in tokens and "output_tokens" in tokens:
        tokens.setdefault(
            "total_tokens", tokens["input_tokens"] + tokens["output_tokens"]
        )
    cost = number(data.get("cost", response.get("cost")))
    if cost is not None:
        tokens["cost"] = cost
        currency = data.get("currency", response.get("currency"))
        if isinstance(currency, str) and currency.isalpha() and len(currency) == 3:
            tokens["currency"] = currency.upper()
    return tokens


def summarize(calls):
    result = {"requests": len(calls)}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        values = [c[key] for c in calls if key in c]
        result[key] = sum(values) if values else None
        result[key + "_reported"] = len(values)

    prices = [
        number(os.getenv("GEOPT_" + kind + "_PER_MILLION"))
        for kind in ("INPUT", "OUTPUT")
    ]
    currency = os.getenv("GEOPT_CURRENCY", "USD").upper()
    amounts = []
    sources = set()
    currencies = set()
    for call in calls:
        if "cost" in call:
            amounts.append(call["cost"])
            currencies.add(call.get("currency"))
            sources.add("reported")
        elif None not in prices and "input_tokens" in call and "output_tokens" in call:
            amounts.append(
                (prices[0] * call["input_tokens"] + prices[1] * call["output_tokens"])
                / 1e6
            )
            currencies.add(currency)
            sources.add("estimated")
    same_currency = len(currencies) == 1
    result.update(
        cost=round(math.fsum(amounts), 12) if same_currency else None,
        cost_currency=next(iter(currencies)) if same_currency else None,
        cost_source="+".join(sorted(sources)) if same_currency else None,
        cost_requests=len(amounts) if same_currency else 0,
    )
    return result


class RunStats:
    def __init__(self):
        self.start = monotonic()
        self.inference = 0.0
        self.calls = []
        self.steps = 0
        self.scene_id = None
        self.status = "Stopped"

    def save(self, directory, model):
        elapsed = round(monotonic() - self.start, 3)
        data = {
            "model": model,
            "scene_id": self.scene_id,
            "status": self.status,
            "elapsed_seconds": elapsed,
            "inference_seconds": round(self.inference, 3),
            "steps": self.steps,
            **summarize(self.calls),
        }
        # Coverage is useful only when some, but not all, requests reported a value.
        summary = {k: v for k, v in data.items() if v is not None}
        for key in ("input_tokens_reported", "output_tokens_reported", "total_tokens_reported", "cost_requests"):
            if data[key] in (0, data["requests"]):
                del summary[key]
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        def show(key, count):
            if data[key] is None:
                return "未知"
            coverage = (
                ""
                if count == data["requests"]
                else f"（仅 {count}/{data['requests']} 次）"
            )
            return f"{data[key]}{coverage}"

        tokens = [
            show(k, data[k + "_reported"])
            for k in ("input_tokens", "output_tokens", "total_tokens")
        ]
        cost = show("cost", data["cost_requests"])
        if data["cost"] is not None:
            cost += " " + (data["cost_currency"] or "（币种未提供）")
            if "estimated" in data["cost_source"]:
                cost += "（含估算）"
        print(
            f"总耗时 {elapsed:.2f} 秒 · 模型等待 {self.inference:.2f} 秒 · {self.steps} 步 · {len(self.calls)} 次模型请求\n"
            f"Token 输入 {tokens[0]} · 输出 {tokens[1]} · 合计 {tokens[2]} · 费用 {cost}",
            flush=True,
        )
