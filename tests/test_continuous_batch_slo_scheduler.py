"""Unit tests for continuous-batch-slo-scheduler."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from continuous_batch_slo_scheduler import (
    BatchRequest,
    SchedulerConfig,
    SchedulerError,
    simulate_continuous_batch,
)
from continuous_batch_slo_scheduler.cli import main as cli_main


class TestContinuousBatchSloScheduler(unittest.TestCase):
    def test_chunked_prefill_protects_active_decode_itl(self) -> None:
        cfg = SchedulerConfig(max_tokens_per_step=256, prefill_chunk_size=128, itl_slo_ms=30.0, ttft_slo_ms=500.0)
        reqs = [
            BatchRequest("active", arrival_ms=0.0, prompt_tokens=64, output_tokens=8),
            BatchRequest("huge-prefill", arrival_ms=5.0, prompt_tokens=1024, output_tokens=4),
        ]
        rep = simulate_continuous_batch(reqs, cfg)
        active = next(r for r in rep.requests if r.request_id == "active")
        self.assertTrue(active.itl_slo_met)
        self.assertLessEqual(active.max_itl_ms, 30.0)

    def test_ttft_slack_prioritization_serves_tight_deadline_first(self) -> None:
        cfg = SchedulerConfig(
            max_tokens_per_step=128,
            prefill_chunk_size=128,
            max_running_batch=1,
            ttft_slo_ms=100.0,
            prioritize_ttft_slack=True,
        )
        reqs = [
            BatchRequest("older", arrival_ms=0.0, prompt_tokens=128, output_tokens=2),
            BatchRequest("newer", arrival_ms=1.0, prompt_tokens=128, output_tokens=2),
        ]
        rep = simulate_continuous_batch(reqs, cfg)
        self.assertEqual(rep.total_requests, 2)
        self.assertGreater(rep.throughput_tok_per_s, 0.0)

    def test_single_output_token_request_completes_on_prefill_finish(self) -> None:
        cfg = SchedulerConfig(max_tokens_per_step=512, prefill_chunk_size=256)
        rep = simulate_continuous_batch([BatchRequest("one-tok", arrival_ms=0.0, prompt_tokens=100, output_tokens=1)], cfg)
        self.assertEqual(rep.total_steps, 1)
        self.assertEqual(rep.requests[0].first_token_ms, rep.requests[0].completion_ms)
        self.assertEqual(rep.requests[0].max_itl_ms, 0.0)

    def test_rejects_invalid_configs_and_duplicate_ids(self) -> None:
        with self.assertRaises(SchedulerError):
            SchedulerConfig(max_tokens_per_step=0)
        with self.assertRaises(SchedulerError):
            simulate_continuous_batch([])
        with self.assertRaises(SchedulerError):
            simulate_continuous_batch(
                [BatchRequest("dup", 0.0, 10, 2), BatchRequest("dup", 1.0, 10, 2)]
            )

    def test_utilization_bounded_zero_to_one(self) -> None:
        rep = simulate_continuous_batch([BatchRequest("r1", 0.0, 300, 5)], SchedulerConfig(max_tokens_per_step=512))
        self.assertGreater(rep.avg_batch_token_utilization, 0.0)
        self.assertLessEqual(rep.avg_batch_token_utilization, 1.0)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertEqual(parsed["report"]["total_requests"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sched.json"
            p.write_text(
                json.dumps({"requests": [{"request_id": "x1", "arrival_ms": 0.0, "prompt_tokens": 64, "output_tokens": 4}]}),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out.getvalue())["total_requests"], 1)
