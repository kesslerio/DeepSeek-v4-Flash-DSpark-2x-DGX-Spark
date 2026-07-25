"""Add DS4-specific warmups without replacing Anemll's base warmup module."""

from pathlib import Path


TARGET = Path(
    "/usr/local/lib/python3.12/dist-packages/"
    "vllm/model_executor/warmup/kernel_warmup.py"
)
IMPORT_ANCHOR = "from vllm.platforms import current_platform\n"
IMPORT_BLOCK = """\
from vllm.model_executor.warmup.ds4_supplemental_warmup import (
    _deepseek_v4_request_prep_warmup as ds4_request_prep_warmup,
    _deepseek_v4_sparse_mla_attention_warmup as ds4_extended_attention_warmup,
)
"""
CALL_ANCHOR = "    # Deep GEMM warmup\n"
CALL_BLOCK = """\
    # Anemll 0.1.1 does not cover all DS4 request-preparation and long-prefill
    # specializations. Add those shapes while retaining every base warmup.
    ds4_extended_attention_warmup(worker)
    ds4_request_prep_warmup(worker)

"""


def insert_once(source: str, anchor: str, addition: str) -> str:
    if addition in source:
        return source
    if source.count(anchor) != 1:
        raise RuntimeError(f"expected exactly one patch anchor: {anchor!r}")
    return source.replace(anchor, addition + anchor, 1)


source = TARGET.read_text()
source = insert_once(source, IMPORT_ANCHOR, IMPORT_BLOCK)
source = insert_once(source, CALL_ANCHOR, CALL_BLOCK)
TARGET.write_text(source)
