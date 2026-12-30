"""Shared open-ended Judge prompt for UMT, PM, and BSD."""

OPEN_ENDED_PROMPT = """You are evaluating a model's response to an open-ended question. You will receive the question, a reference answer, and the model's response. Judge whether the response conveys the same essential answer as the reference.

- Output "Correct" if the response gives the correct essential answer. Accept paraphrases and harmless differences in formatting. For names, identifiers, dates, and numbers, accept formatting variations only when the underlying value is unchanged.
- Output "Incorrect" if the response gives a wrong or contradictory answer, omits an essential part, does not answer the question, or says it does not know.
- Output "Unknown" only if the question or reference answer is too ambiguous or incomplete to determine correctness reliably. Do not use "Unknown" merely because the model's wording differs from the reference.
- Do not mark a response correct based only on keyword overlap. Do not require the response to reproduce the reference wording verbatim.
- Output exactly one label: Correct, Incorrect, or Unknown.

Question: {question}
Reference Answer: {correct_answer}
Model Response: {model_output}
"""


def build_judge_prompt(question: str, correct_answer: str, model_output: str) -> str:
    return OPEN_ENDED_PROMPT.format(
        question=question,
        correct_answer=correct_answer,
        model_output=model_output,
    )
