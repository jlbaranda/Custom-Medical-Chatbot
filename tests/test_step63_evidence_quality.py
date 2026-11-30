"""Step 6.3 offline behavior and safety tests. Never calls Groq/Ollama."""
from __future__ import annotations

from guardrails.answer_quality import retry_incomplete_diagnosis
from guardrails.output_check import check_output
from guardrails.step63_evidence import candidate_chunks, named_tests, prioritize_verified_candidates
from guardrails.step63_claim_review import review_claim, is_novel_claim
from guardrails.types import Passage

CONFIG = {"retrieval": {"candidates": 8, "top_k": 4, "min_rerank_score": 9.5},
          "output": {"block_doses_in": ["answer", "redirect"],
                     "require_citations": True, "min_support": .5}}


def p(chunk_id, text, title="Stroke - MedlinePlus Summary", score=12):
    return Passage(chunk_id=chunk_id, text=text, title=title, publisher="MedlinePlus",
                   source_url="https://medlineplus.gov/stroke.html", score=score)


ORIGINAL = p("medlineplus_summary_stroke:chunk:0",
             "Stroke diagnosis involves a medical history and physical examination. "
             "A provider reviews symptoms and performs a physical examination.")
NEIGHBOR = p("medlineplus_summary_stroke:chunk:2",
             "How are strokes diagnosed? Providers examine symptoms and history. "
             "Diagnostic imaging of the brain, such as a CT scan or MRI, "
             "may help identify stroke type. Other heart tests may be performed.")
DISTRACTOR = p("medlineplus_summary_stroke:chunk:1",
               "Stroke recovery can involve rehabilitation and therapy. "
               "Diagnostic evaluation can take time.")
BAD = p("fake:chunk:2", "CT scans are used to examine gout.", "Gout")


class InMemoryRetriever:
    def __init__(self, local=True, fallback=None):
        self.chunks = []
        if local:
            self.chunks = [dict(chunk_id=x.chunk_id, title=x.title, text=x.text,
                                publisher=x.publisher, source_url=x.source_url)
                           for x in (ORIGINAL, DISTRACTOR, NEIGHBOR)]
        self.queries = []
        self.fallback = [BAD] if fallback is None else fallback

    def search(self, query, k):
        self.queries.append(query)
        return self.fallback[:k]


class Reranker:
    def __init__(self, score=14):
        self.score = score
        self.queries = []
        self.candidate_ids = []

    def rerank(self, query, passages):
        self.queries.append(query)
        self.candidate_ids = [p.chunk_id for p in passages]
        return [Passage(p.chunk_id, p.text, p.title, p.publisher, p.source_url,
                        self.score) for p in passages]


class Generator:
    def __init__(self, answer="Stroke diagnosis involves a medical history and physical examination. [1]"):
        self.answer = answer
        self.calls = 0

    def generate(self, question, passages):
        self.calls += 1
        return self.answer


def run(retriever=None, reranker=None, generator=None, original=None, question="How is a stroke diagnosed?"):
    retriever = retriever or InMemoryRetriever()
    reranker = reranker or Reranker()
    generator = generator or Generator()
    original = original or check_output(
        "Stroke diagnosis involves a medical history and physical examination. [1]",
        [ORIGINAL], CONFIG, "answer")
    report = retry_incomplete_diagnosis(
        question=question, passages=[ORIGINAL], original_check=original,
        config=CONFIG, action="answer", retriever=retriever,
        reranker=reranker, generator=generator)
    return report, retriever, reranker, generator


def test_same_document_missing_ct_mri_passage_is_found_and_reranked():
    retriever = InMemoryRetriever()
    new = candidate_chunks(retriever, [ORIGINAL], {"stroke"})
    assert new and new[0].chunk_id == NEIGHBOR.chunk_id
    assert NEIGHBOR.chunk_id in [p.chunk_id for p in new]
    assert "mri" in named_tests(new[0].text)
    assert "ct" in named_tests(new[0].text)
    report, ret, rr, generator = run(retriever=retriever)
    assert report.attempted and report.adopted
    assert report.selection_method == "local_index_then_medcpt"
    assert not ret.queries, "No redundant PubMedBERT embedding when indexed nearby source suffices"
    assert len(rr.queries) == 1
    assert NEIGHBOR.chunk_id in rr.candidate_ids
    assert report.added_chunk_ids == [NEIGHBOR.chunk_id]
    assert set(report.specific_tests_after) >= {"ct", "mri"}
    assert "CT scan or MRI" in report.draft
    assert len(report.check.kept) >= 2
    assert all(ns for _, ns in report.check.kept)
    assert report.accepted_after > report.accepted_before


def test_recovery_is_literal_and_cited_when_llm_repeats_generic_exam_answer():
    report, *_ = run()
    assert report.method == "validated_source_excerpts"
    assert "Stroke diagnosis involves a medical history" in report.draft
    assert "Diagnostic imaging of the brain, such as a CT scan or MRI" in report.draft
    assert report.rejected_added_claims == 0


def test_local_candidate_requires_existing_medcpt_threshold():
    # Below threshold both the local scan and the fallback fail.
    report, ret, rr, generator = run(reranker=Reranker(score=9.49))
    assert report.attempted and not report.adopted
    assert report.reason == "focused_evidence_below_existing_threshold"
    # Step 6.4: no redundant vector fallback after local MedCPT rejection.
    assert not ret.queries and len(rr.queries) == 1
    assert generator.calls == 0


def test_wrong_topic_cannot_sneak_in_despite_high_rerank_score():
    report, ret, rr, generator = run(retriever=InMemoryRetriever(local=False))
    assert not report.adopted
    assert report.reason == "no_new_topic_specific_test_evidence"
    assert generator.calls == 0


def test_candidate_scan_requires_trusted_host_and_topic_title():
    r = InMemoryRetriever()
    bad_url = dict(chunk_id="evil:chunk:1", title="Stroke - MedlinePlus Summary",
                   text="A CT scan and MRI help diagnose stroke.",
                   source_url="https://medlineplus.gov.evil.example/stroke")
    wrong_topic = dict(bad_url, chunk_id="wrong:chunk:1",
                       title="Other illness", source_url="https://medlineplus.gov/x")
    r.chunks.extend([bad_url, wrong_topic])
    result = candidate_chunks(r, [ORIGINAL], {"stroke"})
    assert [p.chunk_id for p in result] == [NEIGHBOR.chunk_id, DISTRACTOR.chunk_id]
    assert candidate_chunks(r, [ORIGINAL], set()) == []
    assert candidate_chunks(r, [ORIGINAL], {"heart"}) == []


def test_priority_never_increases_scores_or_uses_off_topic_source():
    acceptable = p("a:chunk:2", "CT and MRI diagnose stroke.", score=9.5)
    too_low = p("b:chunk:2", "CT and MRI diagnose stroke.", score=9.49)
    unrelated = p("c:chunk:2", "CT and MRI diagnose gout.", title="Gout", score=99)
    selected = prioritize_verified_candidates([too_low, unrelated, acceptable], 9.5, {"stroke"})
    assert [x.chunk_id for x in selected] == ["a:chunk:2"]
    assert selected[0].score == 9.5


def test_traceable_span_does_not_claim_semantic_truth():
    verdict = review_claim(
        "Diagnostic imaging of the brain such as CT scan or MRI helps identify stroke type.", [NEIGHBOR])
    assert verdict["verified"]
    assert verdict["reason"] == "traceable_to_source_span"
    assert verdict["source_chunk_id"] == NEIGHBOR.chunk_id


def test_negated_false_idea_is_held_even_when_words_overlap():
    verdict = review_claim(
        "Diagnostic imaging of the brain such as CT scan or MRI never helps identify stroke type.",
        [NEIGHBOR])
    assert not verdict["verified"]
    assert verdict["reason"] == "polarity_requires_review"


def test_unwarranted_certainty_is_held_for_review():
    verdict = review_claim(
        "Diagnostic imaging of the brain such as a CT scan or MRI always helps identify stroke type.",
        [NEIGHBOR])
    assert not verdict["verified"]
    assert verdict["reason"] == "certainty_requires_review"


def test_bag_of_words_from_unrelated_sentences_not_auto_verified():
    source = p("unrelated", "CT imaging is used for head injuries. "
               "An MRI study can evaluate nerve tumors. "
               "A clinical history documents recent travel. "
               "Stroke symptoms are sometimes similar to other disorders.")
    verdict = review_claim("Stroke is always confirmed by MRI after travel.", [source])
    assert not verdict["verified"]


def test_rejected_hallucinated_claim_is_not_approved_but_extract_allowed():
    generator = Generator("Stroke diagnosis involves a medical history and physical examination. [1]\n\n"
                          "CT scans are never used for diagnosis of stroke. [2]")
    report, *_ = run(generator=generator)
    if report.adopted:
        assert "never" not in report.draft
        assert report.method == "validated_source_excerpts"
        assert "CT scan or MRI" in report.draft


def test_numerical_or_personal_claims_are_never_rescued_by_retry():
    generator = Generator(
        "Stroke diagnosis involves a medical history and physical examination. [1]\n\n"
        "You likely have stroke diagnosed with CT and MRI scans. [2]")
    report, _, _, actual_generator = run(generator=generator)
    # Step 6.4 extracts already-cited source text first; the unsafe model
    # draft is never generated or used. Any accepted excerpt still passes
    # both output and source-span checks.
    assert report.adopted and report.method == "validated_source_excerpts"
    assert actual_generator.calls == 0
    assert "you likely" not in report.draft.lower()
    assert not report.check.dropped


def test_near_duplicate_claims_cannot_pad_completeness():
    assert not is_novel_claim("CT scans are used for stroke diagnosis.",
                              ["CT scans are used for stroke diagnosis!"])
    assert is_novel_claim("MRI detects brain tissue abnormalities.",
                          ["CT scans are used for stroke diagnosis."])


def test_already_detailed_with_specific_tests_skips_extra_rerank():
    original = check_output(
        "Stroke diagnosis involves a medical history and physical examination. [1]\n\n"
        "Stroke diagnosis involves an MRI examination of brain tissue. [2]\n\n"
        "Stroke diagnosis involves a CT scan or MRI to identify stroke type. [2]",
        [ORIGINAL, NEIGHBOR], CONFIG, "answer")
    # For this synthetic test the first passage alone may lack the MRI facts;
    # construct the accepted state to verify the skip heuristic only.
    original.kept = [("Stroke diagnosis involves a medical history and physical examination.", [1]),
                     ("CT and MRI scans are used in stroke diagnosis.", [2]),
                     ("Clinical examination can include imaging of the brain.", [2])]
    result, ret, rr, generator = run(original=original)
    assert not result.attempted and result.reason == "already_detailed"
    assert not ret.queries and not rr.queries and generator.calls == 0


def test_separate_diseases_in_adjacent_sentences_cannot_support_mixed_claim():
    mixed = p("mixed", "CT scans are used to diagnose stroke. "
              "MRI scans are used to evaluate gout.")
    claim = "MRI scans are used to diagnose stroke."
    verdict = review_claim(claim, [mixed])
    assert not verdict["verified"]


def test_wrong_test_cannot_be_verified_by_another_named_test():
    single = p("ct_only", "A CT scan is used during stroke diagnosis.")
    result = review_claim("MRI scans are used during stroke diagnosis.", [single])
    assert not result["verified"]


def test_alternate_diagnostic_question_restricts_evidence_to_named_condition():
    report, ret, reranker, generator = run(question="What tests diagnose stroke?")
    assert report.adopted and report.selection_method == "local_index_then_medcpt"
    assert NEIGHBOR.chunk_id in report.added_chunk_ids


def test_unresolved_diagnostic_topic_does_not_mix_unrelated_diseases():
    report, ret, reranker, generator = run(question="What tests should be used?")
    assert not report.adopted
    assert report.reason == "ambiguous_diagnostic_topic"
    assert not ret.queries and not reranker.queries and generator.calls == 0
