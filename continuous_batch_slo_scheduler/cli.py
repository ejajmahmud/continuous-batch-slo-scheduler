"""CLI entrypoint for continuous-batch-slo-scheduler."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import SchedulerError, parse_scheduler_payload, simulate_continuous_batch


def _demo_payload() -> Dict[str, Any]:
    return {
        "config": {"max_tokens_per_step": 512, "prefill_chunk_size": 256, "ttft_slo_ms": 300.0, "itl_slo_ms": 40.0},
        "requests": [
            {"request_id": "decode-heavy", "arrival_ms": 0.0, "prompt_tokens": 128, "output_tokens": 10},
            {"request_id": "long-rag", "arrival_ms": 10.0, "prompt_tokens": 1536, "output_tokens": 6},
            {"request_id": "quick-chat", "arrival_ms": 25.0, "prompt_tokens": 96, "output_tokens": 8},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="continuous-batch-slo-scheduler",
        description="Simulate chunked-prefill continuous-batching request scheduling and SLO compliance.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in continuous batching demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with {config?, requests}")
    args = parser.parse_args(argv)

    if args.demo:
        cfg, reqs = parse_scheduler_payload(_demo_payload())
        rep = simulate_continuous_batch(reqs, cfg)
        print(json.dumps({"demo": True, "report": rep.to_dict()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        cfg, reqs = parse_scheduler_payload(raw)
        rep = simulate_continuous_batch(reqs, cfg)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, SchedulerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
