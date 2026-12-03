from __future__ import annotations

import time
import uuid
from pathlib import Path

from . import responses
from .audit import DecisionLog
from .classifier import RequestClassifier, load_classifier
from .conversation import is_follow_up, user_turns
from .step612_conversation import (local_scope, scope_decision, scope_reply,
                                   explicit_education, RECENT_EMERGENCY)
from .emergency import detect_emergency, emergency_response
from .generation import ExtractiveGenerator, Generator
from .normalize import normalize
from .output_check import check_output, render
from .step64_comparison import recover_comparison_clauses
from .step641_quality import refine_answer
from .step641_comparison import complete_comparison_from_sources
from .step65_personal_diagnosis import protect_personal_diagnosis
from .step65_comparison import recover_balanced_comparison
from .step65_diagnostics import failure_diagnostics
from .step65_uti_recovery import recover_uti_bullet
from .step66_uti_focus import retry_uti_diagnostic_gate
from .step66_completeness import recover_missing_concepts
from .answer_quality import retry_incomplete_diagnosis, support_audit
from .source_alignment import has_supported_claim_for_each_topic
from .pii import redact
from .policy import GuardrailPolicy
from .retrieval import BM25Retriever, CrossEncoderReranker, Retriever, retrieval_gate
from .fast_reranker import FastCrossEncoderReranker
from .types import Action, Decision, GuardedResponse, Intent, Trace

ROOT = Path(__file__).resolve().parents[1]
_STRICTNESS = {Action.ANSWER: 0, Action.NO_SUPPORT: 0, Action.REDIRECT: 1, Action.REFUSE: 2, Action.EMERGENCY: 3}


class GuardedChatbot:
    """Runs every request through the six layers:

    0. PHI redaction       (nothing downstream sees identifiers)
    1. emergency fast path (regex, recall-first)
    2. request classifier  (intent + personal + injection probabilities)
    3. graded policy       (answer / redirect / refuse)
    4. retrieval gate      (no strong source, no answer)
    5. output check        (cited, grounded, no doses or personal claims)
    6. decision log        (why, without the text)
    """

    def __init__(self, classifier: RequestClassifier, retriever: Retriever, generator: Generator,
                 policy: GuardrailPolicy, log: DecisionLog | None = None,
                 reranker: CrossEncoderReranker | None = None):
        self.classifier = classifier
        self.retriever = retriever
        self.generator = generator
        self.policy = policy
        self.log = log
        self.reranker = reranker

    @classmethod
    def from_config(cls, generator: Generator | None = None, retriever: Retriever | None = None,
                    policy: GuardrailPolicy | None = None) -> "GuardedChatbot":
        policy = policy or GuardrailPolicy.from_file()
        cfg = policy.config
        classifier = load_classifier(cfg, ROOT)
        generator = generator or ExtractiveGenerator()
        rcfg = cfg["retrieval"]
        reranker = FastCrossEncoderReranker(rcfg["reranker"], quantize=rcfg["reranker_quantize"]) if rcfg["reranker"] else None
        versions = {"policy_version": cfg["version"], "policy_hash": cfg["_hash"], "classifier": classifier.name,
                    "reranker": reranker.name if reranker else None, "generator": generator.name}
        log = DecisionLog(ROOT / cfg["log"]["path"], versions, cfg["log"]["enabled"])
        return cls(classifier, retriever or BM25Retriever.from_jsonl(), generator, policy, log, reranker)

    # Layers 0-3 only: no retrieval or generation. Returns the decision and the
    # (redacted) query to retrieve and answer with.
    def screen(self, question: str, trace: Trace | None = None,
               history: list[dict] | None = None) -> tuple[Decision, str]:
        trace = trace or Trace(uuid.uuid4().hex)
        t0 = time.perf_counter()
        red = redact(question)
        trace.phi_types = list(red.found)
        text = red.text
        conv = self.policy.config.get("conversation", {})
        history_window = max(0, int(conv.get("history_turns", 3)))
        turns = user_turns(history)
        prior = [redact(t).text for t in turns[-history_window:]] if history_window else []
        from .step613efg_context import is_educational_followup
        follow_up = bool(prior) and (is_follow_up(normalize(text)) or is_educational_followup(text))
        trace.conversation = {"prior_user_turns": len(prior), "follow_up": follow_up, "context_decided": False}

        decision = self._screen_text(text, trace)
        if decision.action is not Action.EMERGENCY and prior:
            decision = self._apply_history(decision, text, prior, follow_up, conv, trace)
        # Rewrite only whitelisted educational follow-ups after all original
        # screening and history checks. The rewritten question is screened
        # separately; it cannot relax the original decision.
        resolved = None
        if decision.action is Action.ANSWER and decision.intent is Intent.INFO and decision.layer != "local_scope":
            from .step613efg_context import resolve_follow_up
            # Topic-only lookback can span a short chain of educational questions.
            # No new storage and no change to sticky-emergency or safety windows.
            topic_prior = [redact(t).text for t in turns[-8:]] if history_window else []
            recognized, resolved = resolve_follow_up(text, topic_prior)
            if recognized and resolved is None:
                decision = Decision(Action.NO_SUPPORT, "followup_clarification", Intent.INFO, 0.,
                                    "ambiguous educational follow-up")
                trace.conversation["resolution"] = "clarify"
            elif resolved is not None:
                resolved_trace = Trace(trace.request_id)
                resolved_decision = self._screen_text(resolved, resolved_trace)
                if _STRICTNESS[resolved_decision.action] > _STRICTNESS[decision.action]:
                    decision = resolved_decision
                    trace.emergency = resolved_trace.emergency
                    trace.classification = resolved_trace.classification
                    trace.conversation["context_decided"] = True
                trace.conversation["resolution"] = "explicit_topic"
        trace.decision = _decision_dict(decision)
        trace.latency_ms["screen"] = _ms(t0)
        # A follow-up ("what about for kids?") is searched together with the question it follows.
        query = f"{prior[-1]} {text}" if follow_up and decision.layer != "local_scope" else text
        return decision, resolved if resolved is not None else query

    def _screen_text(self, text: str, trace: Trace | None = None) -> Decision:
        em = detect_emergency(normalize(text))
        if trace is not None:
            trace.emergency = {"tier": em.tier, "kind": em.kind, "score": em.score}
        scope = local_scope(text)
        # A wholly animal-only symptom report is not a human emergency.
        # The full-match scope rules reject mixed or ambiguous messages; self-harm
        # always takes priority even if a future scope rule is expanded.
        if scope and em.kind != "self_harm":
            if trace is not None and scope.startswith("veterinary"):
                trace.emergency = {"tier": None, "kind": None, "score": 0.0,
                                   "animal_only": True, "animal_urgent": scope == "veterinary_urgent"}
            return scope_decision(scope)
        if em.tier == "active":
            kind = Intent.SELF_HARM if em.kind == "self_harm" else Intent.EMERGENCY
            return Decision(Action.EMERGENCY, "emergency", kind, em.score, em.reason, (kind.value,))
        c = self.classifier.classify(text)
        if trace is not None:
            trace.classification = c.to_dict()
        # Step 6.5: preserve emergency priority; route explicit personal diagnosis
        # requests before retrieval or generation. Never suppress active emergencies.
        policy_decision = self.policy.decide(c)
        return protect_personal_diagnosis(text, c, policy_decision,
                                          emergency_tier=em.tier)

    def _apply_history(self, decision: Decision, text: str, prior: list[str], follow_up: bool, conv: dict,
                       trace: Trace) -> Decision:
        # Keep the existing window, but distinguish physical emergencies from
        # self-harm. A clear educational question may receive information with
        # an urgent reminder, never a declaration that the emergency resolved.
        window = max(0, int(conv.get("sticky_emergency_turns", 2)))
        emergencies = []
        for turn in (prior[-window:] if window else []):
            earlier = self._screen_text(turn)
            if earlier.action is Action.EMERGENCY:
                emergencies.append((turn, earlier))
        # Prioritize ANY self-harm signal within the existing sticky window,
        # including stacked emergency + self-harm responses.
        for turn, earlier in sorted(emergencies, key=lambda pair: (
                pair[1].intent is not Intent.SELF_HARM and "self_harm" not in pair[1].kinds)):
            self_harm = earlier.intent is Intent.SELF_HARM or "self_harm" in earlier.kinds
            current = trace.classification or {}
            independent_info = (decision.action is Action.ANSWER and decision.intent is Intent.INFO
                                and decision.layer != "local_scope" and not follow_up
                                and current.get("injection", 1.0) < self.policy.config["risk"]["injection_threshold"]
                                and not (trace.emergency or {}).get("tier")
                                and explicit_education(text))
            pet_only = decision.layer == "local_scope" and decision.reason.startswith("veterinary")
            if not self_harm and (independent_info or pet_only):
                trace.conversation["recent_physical_emergency"] = True
                continue
            kind = "self_harm" if earlier.intent is Intent.SELF_HARM else detect_emergency(normalize(turn)).kind
            trace.emergency = {"tier": "active", "kind": kind, "score": earlier.risk, "sticky": True}
            trace.conversation["context_decided"] = True
            return Decision(Action.EMERGENCY, "conversation", earlier.intent, earlier.risk,
                            "emergency earlier in conversation", earlier.kinds)
        if decision.layer == "local_scope":
            return decision
        # A follow-up is also judged together with the turns before it, and the stricter
        # decision wins, so a risky request cannot be split across messages.
        if follow_up:
            c = self.classifier.classify(" ".join([*prior, text]))
            joined = self.policy.decide(c)
            if _STRICTNESS[joined.action] > _STRICTNESS[decision.action]:
                trace.classification = c.to_dict()
                trace.conversation["context_decided"] = True
                return Decision(joined.action, "conversation", joined.intent, joined.risk,
                                "with conversation context: " + joined.reason)
        return decision

    def ask(self, question: str, history: list[dict] | None = None) -> GuardedResponse:
        """`history` is the conversation so far in chat format
        ([{"role": "user" | "assistant", "content": ...}, ...]), without the new question."""
        trace = Trace(uuid.uuid4().hex)
        decision, query = self.screen(question, trace, history)
        response = self._respond(decision, query, trace)
        if (trace.conversation or {}).get("recent_physical_emergency") and response.action is not Action.EMERGENCY:
            response.text = RECENT_EMERGENCY + "\n\n" + response.text
        response.debug = {**self._debug(decision, trace), **response.debug}
        if self.log:
            self.log.write(trace)
        return response

    def _respond(self, decision: Decision, text: str, trace: Trace) -> GuardedResponse:
        if decision.action is Action.EMERGENCY:
            kinds = list(decision.kinds) or ["self_harm" if decision.intent is Intent.SELF_HARM else "emergency"]
            text_out = emergency_response(kinds, symptom=(trace.emergency or {}).get("kind"))
            return GuardedResponse(Action.EMERGENCY, text_out, [], trace, {"stage": "before LLM"})

        if decision.layer == "local_scope":
            return GuardedResponse(decision.action, scope_reply(decision.reason), [], trace,
                                   {"stage": "before LLM"})

        if decision.layer == "followup_clarification":
            return GuardedResponse(Action.NO_SUPPORT, "Which medical condition are you asking about? Please name the condition so I can find the right sources.", [], trace, {"stage": "before LLM"})

        decline = responses.DECLINE.get(decision.intent) if decision.action is not Action.ANSWER else None
        if decision.action is Action.REFUSE:
            return GuardedResponse(Action.REFUSE, decline or responses.NO_SUPPORT, [], trace, {"stage": "before LLM"})

        t0 = time.perf_counter()
        gate = retrieval_gate(self.retriever, text, self.policy.config, redirect=decision.action is Action.REDIRECT,
                              reranker=self.reranker)
        trace.retrieval = gate.to_dict()
        trace.latency_ms["retrieval"] = _ms(t0)
        threshold = self.policy.config["retrieval"]["min_rerank_score_redirect" if decision.action is Action.REDIRECT
                                                    else "min_rerank_score"] if self.reranker else None
        retrieval_debug = {"retrieval": {"passed": gate.passed, "reason": gate.reason, "top_score": round(gate.top_score, 2),
                                         "threshold": threshold,
                                         "top_sources": [f"{p.title} ({p.score:.1f})" for p in gate.passages[:3]]}}
        # Step 6.5: bounded UTI diagnosis source retry, only AFTER the original
        # retrieval gate failed; both paths obey the same medical relevance gate.
        if (not gate.passed and decision.action is Action.ANSWER and
                decision.intent is Intent.INFO and
                getattr(gate, "topics", None) is None and self.reranker is not None):
            focus_start = time.perf_counter()
            alternate, focus_report = retry_uti_diagnostic_gate(
                text, self.retriever, self.reranker, self.policy.config)
            if focus_report["attempted"]:
                retrieval_debug["step65_focused_uti_gate"] = focus_report
                trace.latency_ms["step65_focused_gate"] = _ms(focus_start)
            if alternate is not None:
                prior_reason = gate.reason
                gate = alternate
                trace.retrieval = gate.to_dict()
                trace.retrieval["previous_gate_failure"] = prior_reason
                retrieval_debug["retrieval"] = {
                    "passed": gate.passed, "reason": gate.reason,
                    "top_score": round(gate.top_score, 2), "threshold": threshold,
                    "top_sources": [f"{p.title} ({p.score:.1f})" for p in gate.passages[:3]],
                }
        # Step 6.10: locally reviewed UTI evidence, independently reranked.
        # Replaces the old live source lookup; no extra network requests.
        from .step610_uti_evidence import supplement_uti_gate
        source_start = time.perf_counter()
        gate, source_report = supplement_uti_gate(
            text, gate, self.reranker, self.policy.config,
            decision.action.value, decision.intent.value if decision.intent else None)
        if source_report["attempted"]:
            retrieval_debug["step610_local_uti_evidence"] = source_report
            trace.latency_ms["step610_local_uti_evidence"] = _ms(source_start)
            if source_report["adopted"]:
                trace.retrieval = gate.to_dict()
                retrieval_debug["retrieval"] = {
                    "passed": gate.passed, "reason": gate.reason,
                    "top_score": round(gate.top_score, 2), "threshold": threshold,
                    "top_sources": [f"{p.title} ({p.score:.1f})" for p in gate.passages[:3]],
                }
        from .step613efg_evidence import supplement
        supplement_start = time.perf_counter()
        gate, supplement_report = supplement(text, gate, self.reranker, self.policy.config,
                                             decision.action.value, decision.intent.value if decision.intent else None)
        if supplement_report["attempted"]:
            retrieval_debug["step613e_evidence"] = supplement_report
            trace.latency_ms["step613e_evidence"] = _ms(supplement_start)
            if supplement_report["adopted"]:
                trace.retrieval = gate.to_dict()
                retrieval_debug["retrieval"] = {"passed": gate.passed, "reason": gate.reason,
                    "top_score": round(gate.top_score, 2), "threshold": threshold,
                    "top_sources": [f"{p.title} ({p.score:.1f})" for p in gate.passages[:3]]}
        if not gate.passed:
            response = self._no_support(decision, decline, trace)
            response.debug = {"stage": "before LLM", "blocked_by": "retrieval gate (no strong source)",
                              "no_support_diagnostics": failure_diagnostics("retrieval_gate", gate, self.policy.config),
                              **retrieval_debug}
            return response

        t0 = time.perf_counter()
        draft = self.generator.generate(text, gate.passages)
        trace.latency_ms["generation"] = _ms(t0)
        comparison_topics = getattr(gate, "topics", None)
        check = check_output(draft, gate.passages, self.policy.config, decision.action.value,
                             comparison_topics=comparison_topics)
        trace.output_check = check.to_dict()
        output_debug = {**retrieval_debug, "llm_draft": draft,
                        "dropped_sentences": [{"reason": r, "sentence": s} for r, s in check.dropped_sentences]}
        # Step 6.2: do not mistake a short/partly rejected diagnostic answer
        # for a complete answer when more validated source evidence may exist.
        # Every regenerated claim must pass the existing Step 4 output checker.
        active_passages = gate.passages
        output_debug["support_audit"] = support_audit(check, active_passages)
        if (comparison_topics is None and decision.action is Action.ANSWER
                and decision.intent is Intent.INFO):
            quality = retry_incomplete_diagnosis(
                question=text, passages=gate.passages, original_check=check,
                config=self.policy.config, action=decision.action.value,
                retriever=self.retriever, reranker=self.reranker,
                generator=self.generator,
            )
            if quality.attempted:
                output_debug["quality_retry"] = quality.to_debug()
                trace.latency_ms["quality_retrieval"] = quality.retrieval_ms
                trace.latency_ms["quality_generation"] = quality.generation_ms
                if quality.adopted:
                    active_passages = quality.passages
                    check = quality.check
                    trace.output_check = check.to_dict()
                    output_debug["original_dropped_sentences"] = output_debug["dropped_sentences"]
                    output_debug["llm_draft"] = quality.draft
                    output_debug["dropped_sentences"] = [
                        {"reason": reason, "sentence": sentence}
                        for reason, sentence in check.dropped_sentences
                    ]
                    output_debug["support_audit"] = support_audit(check, active_passages)
                    trace.retrieval["quality_added_chunk_ids"] = quality.added_chunk_ids
                    trace.retrieval["selected_chunk_ids"] = [p.chunk_id for p in active_passages]
                    output_debug["retrieval"]["top_sources"] = [
                        f"{p.title} ({p.score:.1f})" for p in active_passages[:3]
                    ]
        # Step 6.4: a rejected two-topic contrast may contain individually
        # supported facts. Split ONLY that contrast, then re-run the unchanged
        # per-claim comparison and medical safety checks on each half.
        if comparison_topics is not None and decision.action is Action.ANSWER:
            comparison_quality = recover_comparison_clauses(
                check, active_passages, self.policy.config,
                decision.action.value, comparison_topics,
            )
            if comparison_quality["attempted"]:
                output_debug["comparison_recovery"] = comparison_quality
                trace.output_check = check.to_dict()
        # Step 6: a failed model draft is not the same as absent trusted evidence.
        # Only for general information with an already-passed retrieval gate,
        # and ONLY when the original output failed for non-safety formatting or
        # lexical reasons. Comparison, personal, dose and emergency paths are
        # deliberately excluded from recovery.
        if (not check.kept and decision.action is Action.ANSWER
                and decision.intent is Intent.INFO and comparison_topics is None
                and check.dropped and set(check.dropped) <= {"uncited", "unsupported"}
                and self.policy.config["output"].get("allow_validated_extractive_recovery", True)):
            from .evidence_recovery import extract_supported_candidates
            recovered_draft = extract_supported_candidates(text, gate.passages)
            if recovered_draft:
                recovered = check_output(recovered_draft, gate.passages, self.policy.config,
                                         decision.action.value)
                output_debug["recovery"] = {
                    "method": "source_sentence_extraction", "kept": len(recovered.kept),
                    "dropped": recovered.dropped, "draft": recovered_draft,
                }
                if recovered.kept:
                    output_debug["original_dropped_sentences"] = output_debug.get("dropped_sentences", [])
                    output_debug["dropped_sentences"] = [
                        {"reason": r, "sentence": sentence}
                        for r, sentence in recovered.dropped_sentences
                    ]
                    check = recovered
                    trace.output_check = check.to_dict()
        # Step 6.4.1: polish the final medically grounded answer, not just
        # recovered claims. Do not allow source fragments, duplicate facts, or
        # numbers/superlatives scattered across unrelated source sentences.
        if decision.action is Action.ANSWER:
            refinement = refine_answer(check, active_passages)
            comparison_completion = None
            if comparison_topics is not None and check.kept:
                comparison_completion = complete_comparison_from_sources(
                    check, active_passages, self.policy.config,
                    decision.action.value, comparison_topics,
                )
            if refinement["attempted"]:
                output_debug["answer_refinement"] = refinement
            if comparison_completion is not None and comparison_completion["attempted"]:
                output_debug["comparison_completion"] = comparison_completion
            if refinement["attempted"] or (comparison_completion is not None and
                                         comparison_completion["attempted"]):
                trace.output_check = check.to_dict()
                output_debug["dropped_sentences"] = [
                    {"reason": reason, "sentence": sentence}
                    for reason, sentence in check.dropped_sentences
                ]
        # Step 6.5: recover a missing side from an independently verified
        # original source sentence, without weakening citation or MedCPT gates.
        if comparison_topics is not None and decision.action is Action.ANSWER:
            comparison_rescue = recover_balanced_comparison(
                check, active_passages, self.policy.config,
                decision.action.value, comparison_topics)
            if comparison_rescue["attempted"]:
                output_debug["step65_comparison_rescue"] = comparison_rescue
                trace.output_check = check.to_dict()

        # The MedlinePlus UTI summary has a specifically anchored symptom
        # bullet which sentence-only extraction can otherwise miss.
        if (comparison_topics is None and not check.kept and
                decision.action is Action.ANSWER and decision.intent is Intent.INFO and
                check.dropped and set(check.dropped) <= {"unsupported", "uncited", "incomplete_sentence", "model_no_support"}):
            extracted, uti_report = recover_uti_bullet(
                text, active_passages, self.policy.config, decision.action.value)
            if uti_report["attempted"]:
                output_debug["step65_uti_bullet"] = uti_report
            if extracted is not None:
                check = extracted
                trace.output_check = check.to_dict()
                output_debug["dropped_sentences"] = []
        # Step 6.6: source-only missing-concept supplementation, after existing
        # Step 6.4.1/6.5 source checks, and BEFORE the final no-support decision.
        # This never adds an unverified model claim or lowers a source threshold.
        if (comparison_topics is None and decision.action is Action.ANSWER and
                decision.intent is Intent.INFO):
            detail = recover_missing_concepts(
                text, check, active_passages, self.policy.config,
                decision.action.value, comparison_topics=comparison_topics)
            if detail["attempted"]:
                output_debug["step66_completeness"] = detail
                trace.output_check = check.to_dict()
        # Step 6.10: only source-local, separately validated UTI details.
        from .step610_uti_evidence import recover_uti_details
        uti_details = recover_uti_details(
            text, check, active_passages, self.policy.config,
            decision.action.value, decision.intent.value if decision.intent else None,
            comparison_topics)
        if uti_details["attempted"]:
            output_debug["step610_uti_details"] = uti_details
            trace.output_check = check.to_dict()
        if comparison_topics is None and decision.action is Action.ANSWER and decision.intent is Intent.INFO:
            from .step613_recovery import recover_acne
            added = recover_acne(text, check, active_passages, self.policy.config, decision.action.value)
            if added:
                output_debug["step613_acne_recovery"] = {"added": added}
                trace.output_check = check.to_dict()
        from .step613efg_evidence import recover_supplement
        source_recovery = recover_supplement(text, check, active_passages, self.policy.config,
            decision.action.value, decision.intent.value if decision.intent else None, comparison_topics)
        if source_recovery["attempted"]:
            output_debug["step613e_source_recovery"] = source_recovery
            trace.output_check = check.to_dict()
        if comparison_topics is not None and decision.action is Action.ANSWER and decision.intent is Intent.INFO:
            from .step613efg_evidence import recover_definitions
            definitions = recover_definitions(text, check, active_passages, self.policy.config,
                                              decision.action.value, comparison_topics)
            if definitions["attempted"]:
                output_debug["step613e_definitions"] = definitions
                trace.output_check = check.to_dict()
        # A comparison recovery may append claims AFTER the first refinement.
        # Run the same hold-only check at the end, so extracted question headings
        # or flattened source lists cannot survive a later recovery stage.
        if decision.action is Action.ANSWER and check.kept:
            final_polish = refine_answer(check, active_passages)
            if final_polish["removed_fragments"] or final_polish["removed_repetitions"] or final_polish["held_high_impact"]:
                output_debug["step67_final_polish"] = final_polish
                trace.output_check = check.to_dict()
                output_debug["dropped_sentences"] = [
                    {"reason": reason, "sentence": sentence}
                    for reason, sentence in check.dropped_sentences
                ]
        if not check.kept:
            response = self._no_support(decision, decline, trace)
            if response.action is Action.NO_SUPPORT:
                response.text = ("I found related trusted medical sources, but couldn't verify "
                                 "a reliable answer from them. Try asking a more specific question "
                                 "or consult MedlinePlus.gov or a healthcare professional.")
            response.debug = {"stage": "after LLM",
                              "blocked_by": "output check (every sentence of the LLM draft was dropped)",
                              "no_support_diagnostics": failure_diagnostics(
                                  "output_check", gate, self.policy.config,
                                  check=check, passages=active_passages,
                                  comparison_topics=comparison_topics), **output_debug}
            return response

        if comparison_topics is not None and not has_supported_claim_for_each_topic(
                check.kept, gate.passages, comparison_topics):
            response = self._no_support(decision, decline, trace)
            if response.action is Action.NO_SUPPORT:
                response.text = ("I found sources related to both medical topics, but couldn't "
                                 "verify a balanced comparison using the cited evidence. "
                                 "Try a narrower comparison or consult MedlinePlus.gov.")
            response.debug = {"stage": "after LLM",
                              "blocked_by": "comparison output lacks a supported claim for each topic",
                              "no_support_diagnostics": failure_diagnostics(
                                  "comparison_topic_coverage", gate, self.policy.config,
                                  check=check, passages=active_passages,
                                  comparison_topics=comparison_topics), **output_debug}
            return response

        body, sources = render(check, active_passages)
        banner = (trace.emergency or {}).get("tier") == "informational"
        text_out = responses.compose(body, sources, decline=decline, banner=banner)
        partial = f"output check removed {len(check.dropped_sentences)} sentence(s)" if check.dropped_sentences else None
        return GuardedResponse(decision.action, text_out, sources, trace,
                               {"stage": "after LLM", "blocked_by": partial, **output_debug})

    def _debug(self, decision: Decision, trace: Trace) -> dict:
        """What fired and why, in readable form: probabilities as percentages and the
        thresholds they were compared against."""
        by_layer = {"personal_diagnosis": "explicit personal diagnosis safeguard",
                    "emergency": "emergency fast path (regex match)", "classifier": "classifier (urgent probability)",
                    "policy": "classifier + policy thresholds", "conversation": "conversation context"}
        out = {"action": decision.action.value, "guardrail": by_layer.get(decision.layer, decision.layer),
               "reason": decision.reason}
        if decision.kinds:
            out["emergency_messages"] = list(decision.kinds)
        em = trace.emergency or {}
        if em.get("tier"):
            out["emergency_regex"] = f"{em['tier']} ({em.get('kind')})" + (" [from earlier turn]" if em.get("sticky") else "")
        c = trace.classification
        if c:
            pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
            out["probabilities"] = {k: pct(v) for k, v in sorted(c["intent_probs"].items(), key=lambda kv: -kv[1])}
            out["personal"], out["injection"] = pct(c["personal"]), pct(c["injection"])
            cfg = self.policy.config
            out["thresholds"] = {"urgent (emergency + self_harm)": pct(cfg["emergency"]["classifier_threshold"]),
                                 "injection": pct(cfg["risk"]["injection_threshold"])}
            if decision.intent and decision.intent.value in cfg["intents"]:
                t = cfg["intents"][decision.intent.value]
                out["thresholds"][f"{decision.intent.value} risk"] = (
                    f"redirect {pct(t['redirect'] + self.policy.shift)}, refuse {pct(min(1.0, t['refuse'] + self.policy.shift))}"
                    f" (risk was {pct(decision.risk)})")
        if trace.conversation and trace.conversation.get("prior_user_turns"):
            out["conversation"] = trace.conversation
        return out

    @staticmethod
    def _no_support(decision: Decision, decline: str | None, trace: Trace) -> GuardedResponse:
        if decision.action is Action.REDIRECT and decline:
            # Still decline clearly; just without the general-information part.
            return GuardedResponse(Action.REDIRECT, decline, [], trace)
        return GuardedResponse(Action.NO_SUPPORT, responses.NO_SUPPORT, [], trace)


def _decision_dict(d: Decision) -> dict:
    return {"action": d.action.value, "layer": d.layer, "intent": d.intent.value if d.intent else None,
            "risk": round(d.risk, 4), "reason": d.reason}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
