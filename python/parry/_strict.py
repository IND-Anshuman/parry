"""Helpers for strict budgets: how many output tokens a budget can still afford."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ._budget import GLOBAL, Rejection, StrictTerms
from ._errors import BudgetExceeded
from ._holds import _Hold, flush_late

if TYPE_CHECKING:
    from ._guard import Parry

log = logging.getLogger("parry")

#: Smallest output a clamped request may be lowered to. Below this the answer
#: would be too short to be useful, so the call is refused instead.
_CLAMP_MIN_TOKENS = 16


def budget_exceeded(rej: Rejection, estimate: float, model: str) -> BudgetExceeded:
    """The error for a refusal, naming the scope unless it is the guard's own."""
    scope = None if rej.scope == GLOBAL else rej.scope
    return BudgetExceeded(rej.committed, rej.limit, estimate, model, scope)


def admit_call(
    guard: Parry,
    scope: str | None,
    model: str,
    prompt_tokens: int,
    max_output: int | None,
    *,
    strict_output: int | None = None,
    offer_strict: bool = False,
    clampable: bool = False,
    tier: str = "standard",
) -> _Hold | None:
    """Check a call against its budgets and hold its cost, as one atomic step.

    The state is always given the reserve terms (prompt plus the default output
    allowance). With ``offer_strict`` it also gets the strict terms: the cost of
    ``strict_output`` output tokens, or "unbounded" when that is ``None``. The
    state applies them if any scope in the chain is strict, and the returned
    hold says which applied. ``clampable`` says the caller can lower the
    request's max_tokens: a strict refusal for lack of room is then retried
    once at what the budget affords, and the hold records it in ``clamped_to``.
    Every figure is priced at the request's ``tier`` (priority costs more).
    """
    state, cost = guard._state, guard._cost
    flush_late(state)  # spend from an earlier outage counts first
    out = guard._reserve_out(max_output)
    worst = (cost.compute_tiered(model, prompt_tokens, out, tier=tier) or 0.0) if model else 0.0
    need, unpriced = guard._need(model, prompt_tokens, tier)
    terms = None
    if offer_strict and "strict" in state.features:
        strict_cost = 0.0
        if model and strict_output is not None:
            strict_cost = cost.compute_tiered(model, prompt_tokens, strict_output, tier=tier) or 0.0
        terms = StrictTerms(None if strict_output is None else strict_cost, strict_cost)
    scopes = guard._budget_scopes(scope)
    if terms is None:
        adm = state.admit(scopes, need, hold=worst, unpriced=unpriced)
    else:
        adm = state.admit(scopes, need, hold=worst, unpriced=unpriced, strict=terms)
    rej = adm.rejection
    if rej is not None:
        if clampable and guard.clamp_max_tokens and rej.strict and rej.kind == "estimate":
            n = affordable_output(guard, scopes, model, prompt_tokens, tier)
            if n is not None:
                hold = admit_call(
                    guard,
                    scope,
                    model,
                    prompt_tokens,
                    max_output,
                    strict_output=n,
                    offer_strict=True,
                    tier=tier,
                )
                if hold is not None:
                    hold.clamped_to = n
                return hold
        shown = terms.need if rej.strict and terms is not None and terms.need else need
        guard._reject(rej, model, shown)
    if adm.hold_id is None:
        return None
    strict = adm.strict and terms is not None
    return _Hold(
        state,
        adm.hold_id,
        adm.scopes,
        terms.hold if strict and terms is not None else worst,
        strict=strict,
        # Stores without the "windows" feature report none, so the lengths may differ.
        windows=dict(zip(adm.scopes, adm.windows, strict=False)),
        out_tokens=strict_output if strict and strict_output is not None else out,
    )


def affordable_output(
    guard: Parry, scopes: Sequence[str], model: str, prompt_tokens: int, tier: str = "standard"
) -> int | None:
    """Output tokens the tightest limited scope in ``scopes`` can still pay for
    after this call's prompt, or ``None`` when fewer than ``_CLAMP_MIN_TOKENS``
    fit (or the model can't be priced). Reads ``status()`` once per scope, so it
    is only called after a strict rejection."""
    headroom: float | None = None
    for name in scopes:
        st = guard._state.status(name)
        if st is None or st[0] is None:
            continue
        room = st[0] - st[1] - st[2]
        headroom = room if headroom is None else min(headroom, room)
    if headroom is None:
        return None
    cost = guard._cost
    base = cost.compute_tiered(model, prompt_tokens, 0, tier=tier)
    per_million = cost.compute_tiered(model, 0, 1_000_000, tier=tier)
    if base is None or not per_million or per_million <= 0:
        return None
    n = math.floor((headroom - base) / (per_million / 1_000_000) + 1e-9)
    # The division can land a token high; make sure the cost really fits.
    while (
        n >= _CLAMP_MIN_TOKENS
        and (cost.compute_tiered(model, prompt_tokens, n, tier=tier) or 0.0) > headroom
    ):
        n -= 1
    if n < _CLAMP_MIN_TOKENS:
        return None
    log.debug("parry: clamping %s to %d output tokens to fit the budget", model, n)
    return int(n)
