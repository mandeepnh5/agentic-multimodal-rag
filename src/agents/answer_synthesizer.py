"""AnswerSynthesizer node — composes the grounded answer BODY only.

It reasons over the fused context and either answers (in the per-question-type
shape) or emits the canonical refusal. Sources / Source Type / Confidence are
appended deterministically downstream (src.synthesis) so they can't be faked.
"""

from __future__ import annotations

import config
from src.agents.llm import llm_complete
from src.prompts import FORMAT_RULES, QA_SYSTEM_PROMPT


def synthesize_answer_body(question: str, context_block: str,
                           question_class: str) -> str:
    """Return just the answer body (or the canonical refusal).

    Raises ModelError if the model can't run. Returning the refusal instead would
    wrongly tell the user that their files don't contain the answer.
    """
    if not context_block.strip():
        return config.REFUSAL_STRING

    format_rules = FORMAT_RULES.get(question_class, FORMAT_RULES["DEFAULT"])
    system = QA_SYSTEM_PROMPT.format(format_rules=format_rules)
    prompt = (
        f"<context>\n{context_block}\n</context>\n\n"
        f"QUESTION: {question}\n\n"
        "Write only the answer text (no 'Answer:' label, no Sources/Confidence lines)."
    )
    return llm_complete(prompt, system=system) or config.REFUSAL_STRING
