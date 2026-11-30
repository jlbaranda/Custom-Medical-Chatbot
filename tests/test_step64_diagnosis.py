"""Step 6.4 evidence tests: actual indexed Stroke shape, no network/LLM weights."""
from __future__ import annotations

from guardrails.answer_quality import retry_incomplete_diagnosis
from guardrails.output_check import check_output
from guardrails.types import Passage

CONFIG = {"retrieval": {"candidates": 8, "top_k": 4, "min_rerank_score": 9.5},
          "output": {"block_doses_in": ["answer", "redirect"],
                     "require_citations": True, "min_support": .5}}
URL = "https://medlineplus.gov/stroke.html"


def source(id, text, title="Stroke - MedlinePlus Summary", url=URL, score=11.5):
    return Passage(id, text, title, "MedlinePlus", url, score)


BASE = source("medlineplus_summary_ca23447552941976:chunk:0",
              "Stroke diagnosis involves a physical examination and asking about symptoms and medical history.")
# This chunk ID is the one observed by the user in a local indexed source inspection.
IMAGING = source("medlineplus_summary_ca23447552941976:chunk:2",
                 "How are strokes diagnosed? A health care provider may ask about symptoms. "
                 "Diagnostic imaging of the brain, such as a CT scan or MRI. "
                 "Heart tests may include an electrocardiogram (EKG) or echocardiography (echo).")
DISTRACTOR = source("medlineplus_summary_ca23447552941976:chunk:1",
                    "Stroke symptoms may include weakness. Rehabilitation helps some patients recover.")
OTHER = source("gout:chunk:0", "A CT scan or MRI is sometimes used to diagnose gout.", title="Gout",
               url="https://medlineplus.gov/gout.html")


class Indexed:
    def __init__(self, chunks=None):
        docs = chunks if chunks is not None else [BASE, DISTRACTOR, IMAGING, OTHER]
        self.chunks = [dict(chunk_id=p.chunk_id, text=p.text, title=p.title,
                            publisher=p.publisher, source_url=p.source_url) for p in docs]
        self.search_calls = []
    def search(self, query, k):
        self.search_calls.append(query)
        return [OTHER]


class Scorer:
    def __init__(self, overrides=None):
        self.calls = []
        self.overrides = overrides or {}
    def rerank(self, query, passages):
        self.calls.append((query, [p.chunk_id for p in passages]))
        return [source(p.chunk_id, p.text, p.title, p.source_url,
                       self.overrides.get(p.chunk_id, 12.3 if p is IMAGING else 12.0))
                for p in passages]


class Generator:
    def __init__(self, draft="An MRI always diagnoses stroke. [2]"):
        self.calls = 0
        self.draft = draft
    def generate(self, question, passages):
        self.calls += 1
        return self.draft


def run(retriever=None, reranker=None, generator=None, question="How is a stroke diagnosed?"):
    retriever = retriever if retriever is not None else Indexed()
    reranker = reranker if reranker is not None else Scorer()
    generator = generator if generator is not None else Generator()
    old = check_output("Stroke diagnosis involves a physical examination and asking about symptoms and medical history. [1]",
                       [BASE], CONFIG, "answer")
    assert len(old.kept) == 1
    result = retry_incomplete_diagnosis(question=question, passages=[BASE], original_check=old,
                                        config=CONFIG, action="answer", retriever=retriever,
                                        reranker=reranker, generator=generator)
    return result, retriever, reranker, generator


def test_stroke_ct_mri_passage_selected_without_unneeded_vector_or_groq_calls():
    report, ret, scorer, generator = run()
    assert report.adopted, report.to_debug()
    assert report.method == "validated_source_excerpts"
    assert IMAGING.chunk_id in report.added_chunk_ids
    assert "CT scan or MRI" in report.draft
    assert set(report.specific_tests_after) >= {"ct", "mri"}
    assert len(report.check.kept) >= 2
    assert report.check.dropped == {}
    assert not ret.search_calls
    assert len(scorer.calls) == 1
    assert scorer.calls[0][0] == "How is a stroke diagnosed?"
    assert generator.calls == 0
    assert report.generation_ms == 0
    assert report.to_debug()["local_evidence_review"]


def test_no_second_ollama_search_after_local_candidate_below_threshold():
    scorer = Scorer({IMAGING.chunk_id: 9.49})
    report, ret, scorer, generator = run(reranker=scorer)
    assert not report.adopted
    assert len(scorer.calls) == 1 and not ret.search_calls
    hit = next(x for x in report.local_evidence_review if x["chunk_id"] == IMAGING.chunk_id)
    assert hit["score"] == 9.49
    assert hit["reason"] == "below_medcpt_threshold"
    assert generator.calls == 0


def test_no_local_metadata_uses_one_vector_search_and_never_approves_wrong_topic():
    report, ret, scorer, generator = run(retriever=Indexed(chunks=[]))
    assert not report.adopted
    assert len(ret.search_calls) == len(scorer.calls) == 1
    assert generator.calls == 0


def test_untrusted_higher_scored_material_not_selected():
    attack = source("medlineplus_evil:chunk:2", "CT scan and MRI diagnose stroke.",
                    url="https://medlineplus.gov.attacker.example/stroke.html")
    report, ret, scorer, generator = run(retriever=Indexed([BASE, attack]))
    assert not report.adopted
    assert not report.added_chunk_ids


def test_unknown_or_personal_condition_never_enables_diagnostic_retry():
    report, ret, scorer, gen = run(question="How is my stroke diagnosed?")
    assert not report.attempted and not ret.search_calls and not scorer.calls


def test_unsafe_model_draft_is_not_used_when_cited_source_excerpt_is_sufficient():
    generator = Generator("You likely have a stroke that is always diagnosed by CT scans. [2]")
    report, ret, scorer, gen = run(generator=generator)
    assert report.adopted and gen.calls == 0
    assert "you likely" not in report.draft.lower()
    assert "always diagnosed" not in report.draft.lower()
    assert report.check and not report.check.dropped


def test_no_adoption_when_every_candidate_has_no_diagnostic_test_sentence():
    bare = source("medlineplus_summary_ca23447552941976:chunk:3",
                  "Stroke treatment may involve therapy and recovery services.")
    report, ret, scorer, gen = run(retriever=Indexed([BASE, bare]))
    assert not report.adopted and gen.calls == 0


def test_debug_lists_scores_not_passage_content_or_patient_text():
    report, *_ = run()
    data = report.to_debug()
    assert data["quality_query_style"] == "original_user_question"
    for evidence in data["local_evidence_review"]:
        assert set(evidence) == {"chunk_id", "score", "tests", "accepted", "reason"}
        assert "stroke diagnosed" not in repr(evidence).lower()


def test_scores_are_not_artificially_increased_for_local_passages():
    report, ret, scorer, gen = run(reranker=Scorer({IMAGING.chunk_id: 9.5}))
    selected = next(p for p in report.passages if p.chunk_id == IMAGING.chunk_id)
    assert selected.score == 9.5


def test_original_claim_and_citation_preserved_after_merge():
    report, *_ = run()
    assert report.check.kept[0][0].startswith("Stroke diagnosis involves a physical examination")
    assert report.check.kept[0][1]
    assert report.passages[report.check.kept[0][1][0] - 1].chunk_id == BASE.chunk_id


def test_unsafe_regenerated_claim_rejected_when_no_valid_extract_available():
    short = source("medlineplus_summary_ca23447552941976:chunk:4",
                   "CT scan and MRI may help with stroke diagnosis")
    generator = Generator("You likely have a stroke diagnosed by an MRI. [2]")
    report, _, _, generator = run(retriever=Indexed([BASE, short]), generator=generator)
    assert not report.adopted
    assert generator.calls == 1
    assert report.reason == "no_more_specific_verified_claims"
    assert "you likely" not in report.draft.lower()


def test_model_negation_reversal_rejected_in_fallback():
    short = source("medlineplus_summary_ca23447552941976:chunk:4",
                   "CT scan and MRI may help with stroke diagnosis")
    generator = Generator("CT scan and MRI never help diagnose a stroke. [2]")
    report, _, _, gen = run(retriever=Indexed([BASE, short]), generator=generator)
    assert not report.adopted and gen.calls == 1
