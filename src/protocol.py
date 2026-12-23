"""Shared centering scopes for v1 reproduction and v2 inductive evaluation."""

from __future__ import annotations

import numpy as np

CENTER_SCOPES = ("all_concepts", "split_A")


def concept_mean(H_all: np.ndarray, idx_A: list[int], center_scope: str = "all_concepts") -> np.ndarray:
    if center_scope == "all_concepts":
        return H_all.mean(axis=0)
    if center_scope == "split_A":
        return H_all[idx_A].mean(axis=0)
    raise ValueError(f"unknown center_scope: {center_scope!r}; expected one of {CENTER_SCOPES}")


def center_with_mean(*arrays: np.ndarray, mu: np.ndarray) -> list[np.ndarray]:
    return [a - mu[None] for a in arrays]


def greedy_rows(Phi_pool: np.ndarray, idx_A: list[int], center_scope: str) -> np.ndarray:
    if center_scope == "all_concepts":
        return Phi_pool
    if center_scope == "split_A":
        return Phi_pool[idx_A]
    raise ValueError(f"unknown center_scope: {center_scope!r}")
