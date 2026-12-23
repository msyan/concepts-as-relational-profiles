"""Yoneda x LLM project code.

Package init sets network defaults for this machine before any submodule
imports huggingface_hub: huggingface.co is unreachable directly, so route
through the mirror, and disable xet (its CAS endpoint returns 401 through the
mirror). Explicitly set env vars always win (setdefault).
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
