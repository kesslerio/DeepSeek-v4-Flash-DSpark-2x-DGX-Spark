import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class HostGuardConfigTest(unittest.TestCase):
    def test_both_policies_are_protect_mode_and_use_the_local_rank_stop(self):
        for host in ("john", "ofus"):
            with self.subTest(host=host):
                policy = json.loads((ROOT / f"host-guard/{host}.json").read_text())
                self.assertEqual(policy["hostId"], host)
                self.assertEqual(policy["activation"], "protect")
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
        self.assertIn("MAX_NUM_SEQS=6", example)
        self.assertIn("MAX_MODEL_LEN=1048576", example)
        self.assertIn("GPU_MEMORY_UTILIZATION=0.82", example)
        self.assertNotIn("KV_CACHE_MEMORY_BYTES=", example)
        self.assertNotIn("--kv-cache-memory-bytes", compose)

    def test_topology_start_has_a_nonblocking_single_operator_lock(self):
        start = (ROOT / "start-deepseek-v4-flash-dspark.sh").read_text()
        self.assertIn("deepseek-v4-flash-lifecycle.lock", start)
        self.assertIn("/usr/bin/flock -n 9", start)
        self.assertIn("exit 75", start)


if __name__ == "__main__":
    unittest.main()
