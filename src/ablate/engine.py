"""Attribution engine — the core ablation loop."""

from __future__ import annotations

from typing import Callable

from ablate.cache import ResponseCache
from ablate.client import LLMClient
from ablate.models import AblationResult, Attribution, Case
from ablate.operators import mask, remove
from ablate.targets import TargetFn, persistence_target


class AttributionEngine:
    """Run leave-one-out ablation to attribute failures to context segments."""

    def __init__(
        self,
        client: LLMClient,
        operator: str = "mask",
        samples_per_rerun: int = 1,
        cache: ResponseCache | None = None,
        budget_usd: float | None = None,
    ):
        self.client = client
        self.operator = operator
        self.samples = samples_per_rerun
        self.cache = cache
        self.budget_usd = budget_usd
        self._total_cost = 0.0
        self._total_calls = 0

    def _budget_remaining(self) -> float | None:
        if self.budget_usd is None:
            return None
        return self.budget_usd - self._total_cost

    def _can_afford(self, estimated_cost: float = 0.01) -> bool:
        remaining = self._budget_remaining()
        if remaining is None:
            return True
        return remaining >= estimated_cost

    def _rerun(
        self,
        messages: list[dict[str, str]],
        case: Case,
    ) -> tuple[str, float]:
        """Run (or cache-hit) a single LLM call."""
        params = {
            "model": case.model,
            "temperature": case.temperature,
            "max_tokens": case.max_tokens,
        }

        if self.cache:
            cached = self.cache.get(messages, params)
            if cached:
                return cached

        response, cost = self.client.complete(
            messages=messages,
            model=case.model,
            temperature=case.temperature,
            max_tokens=case.max_tokens,
        )
        self._total_cost += cost
        self._total_calls += 1

        if self.cache:
            self.cache.put(messages, params, response, cost)

        return response, cost

    def _get_operator(self) -> Callable[[Case, set[str]], list[dict[str, str]]]:
        if self.operator == "remove":
            return remove
        return mask

    def run_baseline(self, case: Case, target_fn: TargetFn) -> float:
        """Run the full context to get the baseline behavior score."""
        messages = case.to_messages()
        response, _ = self._rerun(messages, case)
        return target_fn(response, case.original_answer)

    def leave_one_out(
        self,
        case: Case,
        target_fn: TargetFn | None = None,
    ) -> AblationResult:
        """Leave-one-out attribution: remove each segment, measure behavior change."""
        if target_fn is None:
            target_fn = persistence_target()

        op = self._get_operator()
        budget_exhausted = False

        # Get baseline score (full context)
        baseline_score = self.run_baseline(case, target_fn)

        attributions: list[Attribution] = []

        for seg in case.segments:
            if not self._can_afford():
                budget_exhausted = True
                break

            flips = 0
            total_score = 0.0

            for _ in range(self.samples):
                if not self._can_afford():
                    budget_exhausted = True
                    break

                messages = op(case, {seg.id})
                response, _ = self._rerun(messages, case)
                score = target_fn(response, case.original_answer)
                total_score += score

                # A "flip" = behavior changed (score dropped significantly)
                if abs(score - baseline_score) > 0.3:
                    flips += 1

            avg_score = total_score / self.samples if self.samples > 0 else 0.0
            # Attribution = how much removing this segment changes the behavior
            attribution_score = max(0.0, baseline_score - avg_score)

            verdict = ""
            if attribution_score > 0.7:
                verdict = f"removing {seg.id} flips the answer in {flips}/{self.samples} reruns"
            elif attribution_score > 0.3:
                verdict = f"removing {seg.id} weakens the failure"
            elif attribution_score < 0.05:
                verdict = f"{seg.id} has no measurable effect"

            attributions.append(
                Attribution(
                    segment_id=seg.id,
                    kind=seg.kind,
                    score=attribution_score,
                    flips=flips,
                    total_runs=self.samples,
                    verdict=verdict,
                )
            )

        return AblationResult(
            attributions=attributions,
            total_cost_usd=self._total_cost,
            total_calls=self._total_calls,
            cache_hits=self.cache.hits if self.cache else 0,
            budget_exhausted=budget_exhausted,
            method="leave_one_out",
        )
