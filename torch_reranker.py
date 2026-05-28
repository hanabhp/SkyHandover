"""
llm_reranker/torch_reranker.py

Optional HuggingFace + PEFT (LoRA) backend for the LLM reranker.

This module is imported only when torch, transformers, and peft are
installed (the .[llm] extra). It loads a 1B-parameter Llama-3.2 model
with an 8-bit quantization and a LoRA adapter trained on serialized
16-invariant sequences, and produces a refined probability in the same
[0,1] range as the rule-based reranker.

The training script is at scripts/train_reranker.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class TorchLLMReranker:                         # pragma: no cover
    """
    HuggingFace-backed LLM reranker.

    Constructor downloads a base model and applies a LoRA adapter from
    `adapter_path`. Inference returns a refined probability in [0,1].
    """

    def __init__(
        self,
        base_model: str = "meta-llama/Llama-3.2-1B",
        adapter_path: Optional[str | Path] = None,
        load_in_8bit: bool = True,
        device: str = "auto",
    ):
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
            from peft import PeftModel
        except ImportError as e:
            raise ImportError(
                "TorchLLMReranker requires the .[llm] extra. "
                "Install via: pip install -e .[llm]"
            ) from e

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(base_model)
        bnb_cfg = (
            BitsAndBytesConfig(load_in_8bit=True) if load_in_8bit else None
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_cfg,
            device_map=device,
        )
        if adapter_path is not None:
            self._model = PeftModel.from_pretrained(self._model, str(adapter_path))
        self._model.eval()

    def rerank_one(self, p: float, feat16: np.ndarray) -> float:
        """Refine one probability given a 16-dim invariant vector."""
        if feat16.shape != (16,):
            raise ValueError(f"feat16 must be (16,), got {feat16.shape}")
        prompt = self._serialize_prompt(p, feat16)
        with self._torch.no_grad():
            inputs = self._tokenizer(prompt, return_tensors="pt").to(
                self._model.device
            )
            out = self._model.generate(
                **inputs, max_new_tokens=8, do_sample=False
            )
        text = self._tokenizer.decode(out[0], skip_special_tokens=True)
        return float(np.clip(self._parse_prob(text, fallback=p), 0.0, 1.0))

    @staticmethod
    def _serialize_prompt(p: float, feat16: np.ndarray) -> str:
        """
        Render the GBM probability and the 16-invariant vector as a
        compact prompt the LoRA adapter has been trained on.
        """
        names = [
            "dl_ul_ratio", "harq_ratio", "rlc_ratio", "tput_ratio",
            "dl_grad", "ul_grad", "mcs_grad", "retx_grad",
            "rach_rrc_cooc", "mr_density", "rrc_rate", "drx_ratio",
            "pdcch_agg", "rsrp_drop", "ul_power_trend", "cqi_drop",
        ]
        body = " ".join(f"{n}={v:.3f}" for n, v in zip(names, feat16))
        return (
            f"GBM_PROB={p:.3f} INVAR16: {body}\n"
            f"REFINED_PROB="
        )

    @staticmethod
    def _parse_prob(text: str, fallback: float) -> float:
        """Extract a float from the generated continuation."""
        try:
            tail = text.split("REFINED_PROB=")[-1].strip().split()[0]
            return float(tail)
        except Exception:
            return float(fallback)
