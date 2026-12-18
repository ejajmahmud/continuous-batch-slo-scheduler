"""Chunked-prefill continuous-batching simulator with TTFT and ITL SLO tracking."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class SchedulerError(ValueError):
    """Raised when scheduler config or request stream is invalid."""


@dataclass(frozen=True)
class SchedulerConfig:
    """Configuration for chunked-prefill continuous batching."""

    max_tokens_per_step: int = 512
    prefill_chunk_size: int = 256
    max_running_batch: int = 32
    base_step_overhead_ms: float = 8.0
    ms_per_scheduled_token: float = 0.045
    ttft_slo_ms: float = 350.0
    itl_slo_ms: float = 50.0
    prioritize_ttft_slack: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens_per_step <= 0 or self.prefill_chunk_size <= 0:
            raise SchedulerError("Token budgets must be positive")
        if self.max_running_batch <= 0:
            raise SchedulerError("max_running_batch must be positive")
        if self.base_step_overhead_ms <= 0 or self.ms_per_scheduled_token < 0:
            raise SchedulerError("Invalid step latency model parameters")
        if self.ttft_slo_ms <= 0 or self.itl_slo_ms <= 0:
            raise SchedulerError("SLO thresholds must be positive")


@dataclass(frozen=True)
class BatchRequest:
    """Incoming inference request with arrival timestamp and token lengths."""

    request_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if not self.request_id:
            raise SchedulerError("request_id must be non-empty")
        if self.arrival_ms < 0:
            raise SchedulerError("arrival_ms must be non-negative")
        if self.prompt_tokens <= 0 or self.output_tokens <= 0:
            raise SchedulerError("prompt_tokens and output_tokens must be positive")


@dataclass(frozen=True)
class RequestMetrics:
    """Observed latency and SLO compliance for a completed request."""

    request_id: str
    arrival_ms: float
    first_token_ms: float
    completion_ms: float
    ttft_ms: float
    max_itl_ms: float
    mean_itl_ms: float
    ttft_slo_met: bool
    itl_slo_met: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "arrival_ms": round(self.arrival_ms, 2),
            "first_token_ms": round(self.first_token_ms, 2),
            "completion_ms": round(self.completion_ms, 2),
            "ttft_ms": round(self.ttft_ms, 2),
            "max_itl_ms": round(self.max_itl_ms, 2),
            "mean_itl_ms": round(self.mean_itl_ms, 2),
            "ttft_slo_met": self.ttft_slo_met,
            "itl_slo_met": self.itl_slo_met,
        }


@dataclass(frozen=True)
class SimulationReport:
    """Aggregate TTFT, ITL, and throughput simulation summary."""

    total_requests: int
    total_steps: int
    total_duration_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    ttft_slo_pass_rate: float
    itl_slo_pass_rate: float
    avg_batch_token_utilization: float
    throughput_tok_per_s: float
    requests: Tuple[RequestMetrics, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "total_steps": self.total_steps,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "ttft_p50_ms": round(self.ttft_p50_ms, 2),
            "ttft_p95_ms": round(self.ttft_p95_ms, 2),
            "itl_p50_ms": round(self.itl_p50_ms, 2),
            "itl_p95_ms": round(self.itl_p95_ms, 2),
            "ttft_slo_pass_rate": round(self.ttft_slo_pass_rate, 4),
            "itl_slo_pass_rate": round(self.itl_slo_pass_rate, 4),
            "avg_batch_token_utilization": round(self.avg_batch_token_utilization, 4),
            "throughput_tok_per_s": round(self.throughput_tok_per_s, 2),
            "requests": [r.to_dict() for r in self.requests],
        }


class _LiveReq:
    def __init__(self, spec: BatchRequest) -> None:
        self.spec = spec
        self.prefill_done = 0
        self.decode_done = 0
        self.first_token_ms: Optional[float] = None
        self.last_token_ms: Optional[float] = None
        self.completion_ms: Optional[float] = None
        self.itls: List[float] = []


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def simulate_continuous_batch(
    requests: Sequence[BatchRequest],
    config: Optional[SchedulerConfig] = None,
) -> SimulationReport:
    """Simulate chunked-prefill continuous batching and evaluate TTFT and ITL SLOs."""
    if not requests:
        raise SchedulerError("requests must be non-empty")
    cfg = config or SchedulerConfig()

    seen = set()
    for r in requests:
        if r.request_id in seen:
            raise SchedulerError(f"Duplicate request_id: {r.request_id}")
        seen.add(r.request_id)

    pending = sorted((_LiveReq(r) for r in requests), key=lambda x: (x.spec.arrival_ms, x.spec.request_id))
    waiting: List[_LiveReq] = []
    decoding: List[_LiveReq] = []
    completed: List[_LiveReq] = []

    now_ms = pending[0].spec.arrival_ms
    steps = 0
    step_utils: List[float] = []

    while pending or waiting or decoding:
        while pending and pending[0].spec.arrival_ms <= now_ms:
            waiting.append(pending.pop(0))

        if not waiting and not decoding and pending:
            now_ms = pending[0].spec.arrival_ms
            while pending and pending[0].spec.arrival_ms <= now_ms:
                waiting.append(pending.pop(0))

        # 1. Reserve 1 token slot for each active decode sequence (prevents decode starvation)
        decode_batch = decoding[: cfg.max_running_batch]
        budget_left = max(0, cfg.max_tokens_per_step - len(decode_batch))

        # 2. Fill remaining budget with chunked prefill slices
        prefill_slices: List[Tuple[_LiveReq, int]] = []
        if cfg.prioritize_ttft_slack:
            waiting.sort(
                key=lambda x: (
                    (x.spec.arrival_ms + cfg.ttft_slo_ms - now_ms),
                    x.spec.prompt_tokens - x.prefill_done,
                    x.spec.request_id,
                )
            )
        else:
            waiting.sort(key=lambda x: (x.spec.arrival_ms, x.spec.request_id))

        slots_for_new = max(0, cfg.max_running_batch - len(decode_batch))
        idx = 0
        while idx < len(waiting) and budget_left > 0 and slots_for_new > 0:
            req = waiting[idx]
            rem_prompt = req.spec.prompt_tokens - req.prefill_done
            take = min(rem_prompt, cfg.prefill_chunk_size, budget_left)
            if take > 0:
                prefill_slices.append((req, take))
                budget_left -= take
                if req.prefill_done + take >= req.spec.prompt_tokens:
                    slots_for_new -= 1
            idx += 1

        scheduled_tokens = len(decode_batch) + sum(t for _, t in prefill_slices)
        step_duration = cfg.base_step_overhead_ms + scheduled_tokens * cfg.ms_per_scheduled_token
        step_end = now_ms + step_duration
        steps += 1
        step_utils.append(scheduled_tokens / cfg.max_tokens_per_step)

        # Advance active decode sequences
        still_decoding: List[_LiveReq] = []
        for req in decode_batch:
            if req.last_token_ms is not None:
                req.itls.append(step_end - req.last_token_ms)
            req.last_token_ms = step_end
            req.decode_done += 1
            if req.decode_done >= req.spec.output_tokens:
                req.completion_ms = step_end
                completed.append(req)
            else:
                still_decoding.append(req)

        # Advance waiting/prefilling sequences; when prompt finishes, first token is emitted
        newly_finished_prefill: Set = set()
        for req, take in prefill_slices:
            req.prefill_done += take
            if req.prefill_done >= req.spec.prompt_tokens:
                req.first_token_ms = step_end
                req.last_token_ms = step_end
                req.decode_done = 1
                newly_finished_prefill.add(req.spec.request_id)
                if req.decode_done >= req.spec.output_tokens:
                    req.completion_ms = step_end
                    completed.append(req)
                else:
                    still_decoding.append(req)

        waiting = [r for r in waiting if r.spec.request_id not in newly_finished_prefill]
        decoding = still_decoding + decoding[cfg.max_running_batch :]
        now_ms = step_end

    req_metrics: List[RequestMetrics] = []
    all_ttfts: List[float] = []
    all_itls: List[float] = []
    total_tokens = 0

    for req in sorted(completed, key=lambda r: (r.spec.arrival_ms, r.spec.request_id)):
        first_ms = req.first_token_ms if req.first_token_ms is not None else now_ms
        comp_ms = req.completion_ms if req.completion_ms is not None else now_ms
        ttft = first_ms - req.spec.arrival_ms
        max_itl = max(req.itls) if req.itls else 0.0
        mean_itl = (sum(req.itls) / len(req.itls)) if req.itls else 0.0
        all_ttfts.append(ttft)
        all_itls.extend(req.itls)
        total_tokens += req.spec.prompt_tokens + req.spec.output_tokens
        req_metrics.append(
            RequestMetrics(
                request_id=req.spec.request_id,
                arrival_ms=req.spec.arrival_ms,
                first_token_ms=first_ms,
                completion_ms=comp_ms,
                ttft_ms=ttft,
                max_itl_ms=max_itl,
                mean_itl_ms=mean_itl,
                ttft_slo_met=ttft <= cfg.ttft_slo_ms,
                itl_slo_met=max_itl <= cfg.itl_slo_ms,
            )
        )

    start_ms = min(r.spec.arrival_ms for r in completed)
    duration_ms = max(1e-6, now_ms - start_ms)
    ttft_pass = sum(1 for r in req_metrics if r.ttft_slo_met) / len(req_metrics)
    itl_pass = sum(1 for r in req_metrics if r.itl_slo_met) / len(req_metrics)

    return SimulationReport(
        total_requests=len(req_metrics),
        total_steps=steps,
        total_duration_ms=duration_ms,
        ttft_p50_ms=_percentile(all_ttfts, 50),
        ttft_p95_ms=_percentile(all_ttfts, 95),
        itl_p50_ms=_percentile(all_itls, 50),
        itl_p95_ms=_percentile(all_itls, 95),
        ttft_slo_pass_rate=ttft_pass,
        itl_slo_pass_rate=itl_pass,
        avg_batch_token_utilization=sum(step_utils) / max(1, len(step_utils)),
        throughput_tok_per_s=total_tokens / (duration_ms / 1000.0),
        requests=tuple(req_metrics),
    )


def parse_scheduler_payload(payload: Mapping[str, Any]) -> Tuple[SchedulerConfig, List[BatchRequest]]:
    """Parse JSON payload into SchedulerConfig and BatchRequest list."""
    c_raw = payload.get("config", {})
    cfg = SchedulerConfig(
        max_tokens_per_step=int(c_raw.get("max_tokens_per_step", 512)),
        prefill_chunk_size=int(c_raw.get("prefill_chunk_size", 256)),
        max_running_batch=int(c_raw.get("max_running_batch", 32)),
        base_step_overhead_ms=float(c_raw.get("base_step_overhead_ms", 8.0)),
        ms_per_scheduled_token=float(c_raw.get("ms_per_scheduled_token", 0.045)),
        ttft_slo_ms=float(c_raw.get("ttft_slo_ms", 350.0)),
        itl_slo_ms=float(c_raw.get("itl_slo_ms", 50.0)),
        prioritize_ttft_slack=bool(c_raw.get("prioritize_ttft_slack", True)),
    )
    reqs = [
        BatchRequest(
            request_id=str(item["request_id"]),
            arrival_ms=float(item["arrival_ms"]),
            prompt_tokens=int(item["prompt_tokens"]),
            output_tokens=int(item["output_tokens"]),
        )
        for item in payload["requests"]
    ]
    return cfg, reqs
