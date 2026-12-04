"""Tier 1: Lightweight TF-IDF (word + char_wb) + Calibrated Logistic Regression."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.generator.synthetic import SyntheticCallGenerator
from src.policy.compiler import CompiledPolicySet, normalize_for_matching
from src.policy.pii import redact_pii
from src.schemas import CallRecord, EventType, RuleViolation, Speaker


@dataclass
class Tier1Prediction:
    """Prediction summary for a single CallRecord."""

    class_probs: dict[str, float]
    best_evidence: dict[str, tuple[int | None, str]]
    violations: list[RuleViolation] = field(default_factory=list)
    escalate_to_tier2: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _build_text_pipeline(random_state: int = 42) -> Pipeline:
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                    max_features=8000,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                    max_features=12000,
                ),
            ),
        ]
    )
    base_lr = LogisticRegression(
        C=3.0,
        max_iter=1000,
        random_state=random_state,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_lr,
        method="sigmoid",
        cv=3,
    )
    return Pipeline([("features", features), ("clf", calibrated)])


class Tier1Classifier:
    """Multi-label calibrated Tier 1 classifier over turns and 2-turn sliding windows."""

    def __init__(self, models: dict[str, Pipeline] | None = None) -> None:
        self.models: dict[str, Pipeline] = models or {}

    @classmethod
    def train_default(cls, seed: int = 101) -> Tier1Classifier:
        """Train calibrated binary classifiers per semantic policy label."""
        texts, label_map = SyntheticCallGenerator.training_utterances(seed=seed)
        norm_texts = [normalize_for_matching(t) for t in texts]
        models: dict[str, Pipeline] = {}
        for idx, (label, y) in enumerate(label_map.items()):
            pipe = _build_text_pipeline(random_state=seed + idx)
            pipe.fit(norm_texts, np.asarray(y, dtype=np.int32))
            models[label] = pipe
        return cls(models=models)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, path)

    @classmethod
    def load(cls, path: str | Path) -> Tier1Classifier:
        models = joblib.load(path)
        return cls(models=models)

    def predict_texts(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Return calibrated probability vector P(y=1) for each semantic label."""
        if not texts:
            return {label: np.zeros(0, dtype=np.float64) for label in self.models}
        norm_texts = [normalize_for_matching(t) for t in texts]
        probs: dict[str, np.ndarray] = {}
        for label, pipe in self.models.items():
            probs[label] = pipe.predict_proba(norm_texts)[:, 1]
        return probs

    def evaluate(
        self,
        call: CallRecord,
        policy_set: CompiledPolicySet,
        already_violated_rules: set[str] | None = None,
    ) -> Tier1Prediction:
        """Score agent turns and 2-turn sliding windows; max-pool for monotonicity."""
        t0 = time.perf_counter()
        already_violated = already_violated_rules or set()

        ordered_events = sorted(call.events, key=lambda e: (e.seq, e.event_id))
        agent_events = [
            ev
            for ev in ordered_events
            if ev.event_type == EventType.UTTERANCE
            and ev.speaker == Speaker.AGENT
            and ev.text.strip()
        ]

        candidates: list[tuple[int | None, str]] = []
        for i, ev in enumerate(agent_events):
            candidates.append((ev.turn_idx, ev.text))
            if i > 0:
                joined = f"{agent_events[i - 1].text} {ev.text}"
                candidates.append((ev.turn_idx, joined))

        class_probs: dict[str, float] = {label: 0.0 for label in self.models}
        best_evidence: dict[str, tuple[int | None, str]] = {}
        violations: list[RuleViolation] = []
        escalate_to_tier2 = False
        escalation_reasons: list[str] = []

        if candidates:
            candidate_texts = [c[1] for c in candidates]
            batch_probs = self.predict_texts(candidate_texts)
            for label, prob_vec in batch_probs.items():
                best_idx = int(np.argmax(prob_vec))
                max_p = float(prob_vec[best_idx])
                class_probs[label] = max_p
                best_turn, best_txt = candidates[best_idx]
                best_evidence[label] = (best_turn, redact_pii(best_txt))

        # Map classifier outputs against declarative YAML semantic rules
        for rule in policy_set.enabled_rules():
            if rule.rule_type != "semantic_classifier":
                continue
            label = str(rule.params.get("classifier_label", rule.rule_id))
            if label not in class_probs:
                continue

            bypass_attr = rule.params.get("bypass_if_metadata_true")
            if bypass_attr and getattr(call, str(bypass_attr), False):
                class_probs[label] = 0.0
                continue

            p = class_probs[label]
            high_th = float(rule.params.get("high_threshold", 0.85))
            low_th = float(rule.params.get("gray_zone_low", 0.30))

            if rule.rule_id in already_violated:
                continue

            if p >= high_th:
                turn_idx, ev_text = best_evidence.get(label, (None, ""))
                violations.append(
                    RuleViolation(
                        rule_id=rule.rule_id,
                        rule_name=rule.name,
                        severity=rule.severity,
                        tier="tier1",
                        turn_idx=turn_idx,
                        confidence=round(p, 4),
                        evidence=ev_text,
                        detail=f"Tier 1 semantic classifier triggered (p={p:.3f} >= {high_th:.2f}).",
                    )
                )
            elif p >= low_th:
                escalate_to_tier2 = True
                escalation_reasons.append(f"{rule.rule_id}:gray_zone(p={p:.3f})")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Tier1Prediction(
            class_probs=class_probs,
            best_evidence=best_evidence,
            violations=violations,
            escalate_to_tier2=escalate_to_tier2,
            escalation_reasons=escalation_reasons,
            latency_ms=elapsed_ms,
        )
