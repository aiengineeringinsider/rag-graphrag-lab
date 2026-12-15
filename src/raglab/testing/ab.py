"""Stable A/B assignment and sample ratio mismatch checks (Chapter 17)."""

from __future__ import annotations

import hashlib
import math


# region book: ch17-stable-assignment-sample-ratio
def assign(user_id: str, experiment: str, treatment_share: float = 0.5) -> str:
    """Deterministic per-user assignment that is independent across experiments."""
    h = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    return "B" if int(h[:8], 16) / 0xFFFFFFFF < treatment_share else "A"


def srm_p_value(n_a: int, n_b: int, expected_share_b: float = 0.5) -> float:
    """Chi-square test (1 df) that group sizes match the planned split."""
    total = n_a + n_b
    exp_b = total * expected_share_b
    exp_a = total - exp_b
    chi2 = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    return math.erfc(math.sqrt(chi2 / 2))  # survival function of chi2 with 1 df


# endregion
