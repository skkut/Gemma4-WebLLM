"""Run `mlc_llm gen_config` without the tokenizer C++ FFI.

The source-only v0_2_87 toolchain used here builds TVM and the mlc-llm Python
packages but not libmlc_llm, so `Tokenizer.detect_tokenizer_info` is missing.
Gemma 4's tokenizer uses the same settings as the official MLC Gemma 4 package
(byte-fallback BPE, no prepended space).
"""

import sys

from mlc_llm.tokenizers import Tokenizer
from mlc_llm.tokenizers.tokenizers import TokenizerInfo

Tokenizer.detect_tokenizer_info = staticmethod(
    lambda path: TokenizerInfo("byte_fallback", False, False)
)

from mlc_llm.cli.gen_config import main  # noqa: E402

main(sys.argv[1:])
