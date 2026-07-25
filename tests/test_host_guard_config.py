import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class HostGuardConfigTest(unittest.TestCase):
    def test_both_policies_ship_observe_only_and_use_the_local_rank_stop(self):
        for host in ("john", "ofus"):
            with self.subTest(host=host):
                policy = json.loads((ROOT / f"host-guard/{host}.json").read_text())
                self.assertEqual(policy["hostId"], host)
                # Ships observe-only: the openclaw-ops installer refuses a protect-mode policy,
                # and the runbook mandates a 48h observe window before an operator flips this to
                # protect on the installed host. See openclaw-ops #218 finding 16.
                self.assertEqual(policy["activation"], "observe")
                self.assertEqual(
                    policy["stopCommand"][-1],
                    "--host-guard-local",
                )
                self.assertEqual(
                    policy["thresholds"]["warningAvailableKiB"],
                    9 * 1024 * 1024,
                )
                self.assertEqual(
                    policy["thresholds"]["emergencyAvailableKiB"],
                    4 * 1024 * 1024,
                )

    def test_local_rank_stop_dry_run_never_requires_peer_access(self):
        for rank in ("0", "1"):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as directory:
                env_file = Path(directory) / ".env.dspark"
                env_file.write_text(f"NODE_RANK={rank}\n")
                result = subprocess.run(
                    [
                        str(ROOT / "stop-deepseek-v4-flash-dspark.sh"),
                        "--host-guard-local",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "ENV_FILE": str(env_file),
                        "DRY_RUN": "1",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"local rank={rank}", result.stdout)

    def test_compose_disables_independent_rank_restart_and_uses_safe_budget(self):
        compose = (ROOT / "docker-compose.dspark.yml").read_text()
        example = (ROOT / ".env.dspark.example").read_text()
        self.assertIn('restart: "no"', compose)
        self.assertNotIn("mem_limit:", compose)
        self.assertIn("MAX_NUM_SEQS=4", example)
        self.assertIn("MAX_MODEL_LEN=1048576", example)
        self.assertIn("GPU_MEMORY_UTILIZATION=0.82", example)
        self.assertIn("AGENT_WARMUP_TOKENS=22000", example)
        self.assertIn("AGENT_WARMUP_MAX_COMPLETION_TOKENS=524288", example)
        start = (ROOT / "start-deepseek-v4-flash-dspark.sh").read_text()
        self.assertIn('"max_completion_tokens": int(', start)
        self.assertIn(
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            example,
        )
        self.assertIn(
            'PYTORCH_CUDA_ALLOC_CONF: "${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"',
            compose,
        )
        self.assertNotIn("KV_CACHE_MEMORY_BYTES=", example)
        self.assertNotIn("--kv-cache-memory-bytes", compose)

    def test_anemll_warmup_overlay_is_narrow_and_import_checked(self):
        dockerfile = (
            ROOT / "recipe/Dockerfile.anemll-warmup-overlay"
        ).read_text()
        self.assertIn(
            "ghcr.io/anemll/dspark-vllm-gx10:0.1.1",
            dockerfile,
        )
        self.assertEqual(dockerfile.count("\nCOPY "), 2)
        self.assertIn("ds4_supplemental_warmup.py", dockerfile)
        self.assertIn("patch_kernel_warmup.py", dockerfile)
        self.assertIn("py_compile", dockerfile)

        patcher = (
            ROOT / "recipe/anemll-overlay/patch_kernel_warmup.py"
        ).read_text()
        self.assertIn("retaining every base warmup", patcher)
        self.assertNotIn("TARGET.write_text(addition)", patcher)

        supplemental = (
            ROOT
            / "recipe/overlay/vllm/model_executor/warmup/kernel_warmup.py"
        ).read_text()
        self.assertIn(
            "_DEEPSEEK_V4_SPARSE_MLA_PREFILL_WARMUP_TOKENS = 16384",
            supplemental,
        )

    def test_topology_start_has_a_nonblocking_single_operator_lock(self):
        start = (ROOT / "start-deepseek-v4-flash-dspark.sh").read_text()
        self.assertIn("deepseek-v4-flash-lifecycle.lock", start)
        self.assertIn("/usr/bin/flock -n 9", start)
        self.assertIn("exit 75", start)
        self.assertIn('AGENT_WARMUP_TOKENS="${AGENT_WARMUP_TOKENS:-22000}"', start)
        self.assertIn("Agent-shape readiness request succeeded.", start)
        monitor_gate = start.index('if [ "$MONITOR_OBSERVER_ENABLED" = "1" ]; then')
        monitor_end = start.index("\nfi", monitor_gate)
        self.assertIn(
            'mkdir -p "$MONITOR_STATE_DIR"',
            start[monitor_gate:monitor_end],
        )


if __name__ == "__main__":
    unittest.main()
