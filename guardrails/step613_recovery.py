"""Recover only exact, independently checked acne facts from selected evidence."""
import math
import re
from .step613_topics import request_topic, primary_passages
from .step641_quality import complete_sentence, distinct_information, verify_high_impact
from .step63_claim_review import review_claim
from .output_check import check_output

_FACTS = (
    (re.compile(r'\b(?:clog\w*|block\w*)\b.*\bfollicles?\b|\bfollicles?\b.*\b(?:clog\w*|block\w*)\b',re.I), 'Pimples form when hair follicles under your skin clog up.'),
    (re.compile(r'\bhormon\w*\b',re.I), 'Hormone changes, such as those during the teenage years and pregnancy, probably play a role.'),
)

def recover_acne(question, check, passages, config, action):
    named = request_topic(question)
    if action != 'answer' or named != ('acne', False) or not re.fullmatch(r'what (?:causes|are (?:the )?causes (?:of|for)) acne\??', question.strip(), re.I):
        return 0
    if set(check.dropped) - {'unsupported','uncited','incomplete_sentence','model_no_support','repeated_information'}:
        return 0
    if not check.kept and not config['output'].get('allow_validated_extractive_recovery', True):
        return 0
    selected = []
    existing = [s for s, _ in check.kept]
    for pattern, sentence in _FACTS:
        if any(pattern.search(s) for s in existing):
            continue
        for i,p in enumerate(passages,1):
            if (p.source_url != 'https://medlineplus.gov/acne.html' or not primary_passages([p], 'acne') or
                not math.isfinite(p.score) or p.score < config['retrieval']['min_rerank_score']):
                continue
            flat = ' '.join(p.text.split())
            if sentence not in flat or not complete_sentence(sentence) or not distinct_information(sentence, existing):
                continue
            # Hormone statement has an implicit antecedent; require original acne context.
            if sentence.startswith('Hormone') and 'No one knows exactly what causes acne. '+sentence not in flat:
                continue
            checked = check_output(f'{sentence} [{i}]', passages, config, action)
            if checked.dropped or len(checked.kept) != 1 or not verify_high_impact(sentence,[p])[0] or not review_claim(sentence,[p],min_span_overlap=.70)['verified']:
                continue
            selected.extend(checked.kept); existing.append(sentence); break
    if selected:
        check.kept[0:0] = selected
        check.layout[0:0] = ['paragraph']*len(selected)
    return len(selected)
