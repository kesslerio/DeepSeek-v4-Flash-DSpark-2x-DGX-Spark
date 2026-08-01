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
        self.assertNotIn("mem_limit:", compose)
        self.assertIn("MAX_NUM_SEQS=4", example)
        self.assertIn("MAX_MODEL_LEN=1048576", example)
        self.assertIn("MAX_NUM_BATCHED_TOKENS=8192", example)
        self.assertIn("GPU_MEMORY_UTILIZATION=0.80", example)
        self.assertIn("MTP_NUM_TOKENS=5", example)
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

    def test_ga_checkpoint_revision_and_stable_alias_are_explicit(self):
        example = (ROOT / ".env.dspark.example").read_text()
        compose = (ROOT / "docker-compose.dspark.yml").read_text()
        start = (ROOT / "start-deepseek-v4-flash-dspark.sh").read_text()
        prepare = (ROOT / "prepare-dspark-model-cache.sh").read_text()
        benchmark = (ROOT / "scripts/benchmark-0731.py").read_text()
        self.assertIn("DSPARK_MODEL=deepseek-ai/DeepSeek-V4-Flash-0731", example)
        self.assertIn(
            "DSPARK_MODEL_REVISION=9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
            example,
        )
        self.assertIn("SERVED_MODEL_NAME=deepseek-v4-flash-0731", example)
        self.assertIn("SERVED_MODEL_COMPAT_ALIAS=deepseek-v4-flash-dspark", example)
        self.assertIn("--revision ${DSPARK_MODEL_REVISION:-9e165c30e2704aec5d9d593cce3eebd58bbef1cb}", compose)
        self.assertIn("--served-model-name ${SERVED_MODEL_NAME:-deepseek-v4-flash-0731} ${SERVED_MODEL_COMPAT_ALIAS:-deepseek-v4-flash-dspark}", compose)
        self.assertIn("VLLM_USE_BREAKABLE_CUDAGRAPH", compose)
        self.assertIn("encoding/encoding_dsv4.py", compose)
        self.assertIn("snapshots/$${DSPARK_MODEL_REVISION}/encoding/encoding_dsv4.py", compose)
        self.assertIn("sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8", benchmark)
        self.assertIn("Refusing to start with an unapproved runtime image", start)
        self.assertIn("RepoDigests", start)
        self.assertIn("Refusing to use an unapproved runtime image", prepare)
        self.assertIn("RepoDigests", prepare)
        self.assertIn("Refusing to start a non-GA checkpoint", start)
        self.assertIn("Refusing to start an unpinned or untested GA revision", start)
        self.assertIn('joined = ", ".join(missing)', start)
        self.assertNotIn("{', '.join(missing)}", start)

    def test_start_dry_run_rejects_non_ga_model_revision_and_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {
                "DSPARK_MODEL": "deepseek-ai/DeepSeek-V4-Flash-0731",
                "DSPARK_MODEL_REVISION": "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
                "SERVED_MODEL_NAME": "deepseek-v4-flash-0731",
                "SERVED_MODEL_COMPAT_ALIAS": "deepseek-v4-flash-dspark",
                "DSPARK_VLLM_IMAGE": "ghcr.io/anemll/dspark-vllm-gx10@sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8",
            }
            for key, expected in (
                ("DSPARK_MODEL", "Refusing to start a non-GA checkpoint"),
                ("DSPARK_MODEL_REVISION", "Refusing to start an unpinned or untested GA revision"),
                ("SERVED_MODEL_NAME", "Refusing to start with unexpected GA model names"),
                ("SERVED_MODEL_COMPAT_ALIAS", "Refusing to start with unexpected GA model names"),
                ("DSPARK_VLLM_IMAGE", "Refusing to start with an unapproved runtime image"),
            ):
                with self.subTest(key=key):
                    values = dict(base)
                    values[key] = "invalid"
                    env_file = root / f"{key}.env"
                    env_file.write_text("".join(f"{name}={value}\n" for name, value in values.items()))
                    result = subprocess.run(
                        [str(ROOT / "start-deepseek-v4-flash-dspark.sh"), "--recovery-rank", "head"],
                        check=False,
                        capture_output=True,
                        text=True,
                        env={
                            **os.environ,
                            "ENV_FILE": str(env_file),
                            "DRY_RUN": "1",
                            "LIFECYCLE_LOCK_FILE": str(root / f"{key}.lock"),
                        },
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected, result.stderr)

    def test_stage_c_switches_are_not_injected_into_default_compose(self):
        compose = (ROOT / "docker-compose.dspark.yml").read_text()
        override = (ROOT / "docker-compose.stage-c.override.yml").read_text()
        self.assertNotIn("VLLM_USE_B12X_WO_PROJECTION:", compose)
        self.assertNotIn("VLLM_DSPARK_CONFIDENCE_THRESHOLD:", compose)
        self.assertIn("VLLM_USE_B12X_WO_PROJECTION:", override)
        self.assertIn("VLLM_DSPARK_CONFIDENCE_THRESHOLD:", override)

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
