#!/usr/bin/env python3
"""Score and filter Meta-curated Q&A using a NeMo Curator pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#]*", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP_WORDS = set(
    "a an and are as at be by can does for from how in into is it of on or that "
    "the their this to was what when where which who why with".split()
)


def load_qa_document(payload: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if isinstance(payload, list):
        metadata: dict[str, Any] = {}
        pairs = payload
    elif isinstance(payload, dict):
        metadata = {k: v for k, v in payload.items() if k not in {"qa_pairs", "pairs"}}
        pairs = payload.get("qa_pairs", payload.get("pairs"))
        if pairs is None and {"question", "answer"} <= payload.keys():
            pairs = [payload]
            metadata = {}
    else:
        raise ValueError("Q&A input must be a JSON object or array")

    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Q&A input must contain a non-empty 'qa_pairs' or 'pairs' array")

    validated: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict):
            raise ValueError(f"Q&A pair {index} must be a JSON object")
        question, answer = pair.get("question"), pair.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Q&A pair {index} has no non-empty question")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Q&A pair {index} has no non-empty answer")
        validated.append(dict(pair))
    return metadata, validated


def retrieve_source_evidence(
    question: str,
    answer: str,
    source_text: str,
    *,
    max_chars: int = 6000,
    max_sentences: int = 10,
) -> str:
    if max_chars < 1 or max_sentences < 1:
        raise ValueError("Evidence limits must be positive")

    question_terms = {
        token.lower()
        for token in _TOKEN_RE.findall(question)
        if token.lower() not in _STOP_WORDS
    }
    answer_terms = {
        token.lower()
        for token in _TOKEN_RE.findall(answer)
        if token.lower() not in _STOP_WORDS
    }
    if not question_terms and not answer_terms:
        return ""

    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(source_text)
        if sentence.strip()
    ]
    scored_sentences = []
    for index, sentence in enumerate(sentences):
        sentence_terms = {token.lower() for token in _TOKEN_RE.findall(sentence)}
        score = (
            3 * len(question_terms & sentence_terms)
            + len(answer_terms & sentence_terms)
        )
        if score:
            scored_sentences.append((score, index, sentence))

    selected = sorted(scored_sentences, key=lambda item: (-item[0], item[1]))[
        :max_sentences
    ]
    selected.sort(key=lambda item: item[1])

    excerpts = []
    used_chars = 0
    for _, _, sentence in selected:
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        excerpt = sentence[:remaining]
        excerpts.append(excerpt)
        used_chars += len(excerpt) + 1
    return "\n".join(excerpts)


def parse_judgment(response: str) -> dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("NeMo judge response must be a non-empty string")
    text = response.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").strip()
        if text.endswith("```"):
            text = text[:-3].strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"NeMo judge returned invalid JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError("NeMo judge response must be a JSON object")

    grounded = result.get("grounded")
    score = result.get("score")
    reason = result.get("reason")
    if not isinstance(grounded, bool):
        raise ValueError("NeMo judge response 'grounded' must be a boolean")
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError("NeMo judge response 'score' must be an integer from 1 to 5")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("NeMo judge response 'reason' must be a non-empty string")
    return {"grounded": grounded, "score": score, "reason": reason.strip()}


def should_keep_judgment(judgment: dict[str, Any], threshold: int) -> bool:
    return judgment["grounded"] and judgment["score"] >= threshold


def build_judge_prompt(question: str, answer: str, source_text: str) -> str:
    return f"""Judge this ITSM question-answer pair using only the supplied source.
Check whether the question is answerable from the source and whether the answer is
factually supported, complete, and sufficiently detailed for the question. For an
explanatory or multi-part question, penalize an answer that omits important source
details. A concise answer is fine for a narrow factual question. Penalize invented
details, unsupported assumptions, ambiguity, irrelevant questions, and padding.
Do not reward plausible facts that are absent from the source.

Return only one JSON object with this schema:
{{"grounded": true, "score": 1, "reason": "One concise sentence citing the evidence or gap."}}

Scoring: 1 = unusable, 2 = major defects, 3 = partly useful or incomplete,
4 = accurate and sufficiently complete with only minor issues,
5 = clear, thorough for the question, useful, and fully supported.
Set grounded to false if any material claim in the answer is unsupported.

SOURCE:
{source_text}

QUESTION:
{question}

ANSWER:
{answer}
"""


def create_nemo_semantic_judge_stage(
    *,
    api_base: str,
    api_key: str,
    model: str,
    threshold: int,
) -> Any:
    from nemo_curator.models.client.llm_client import GenerationConfig
    from nemo_curator.models.client.openai_client import OpenAIClient
    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.tasks import DocumentBatch

    class NemoSemanticJudgeStage(ProcessingStage):
        name = "itsm_semantic_qa_judge"

        def __init__(self) -> None:
            self.client = None
            self.threshold = threshold

        def inputs(self) -> tuple[list[str], list[str]]:
            return ["data"], ["question", "answer", "source_text"]

        def outputs(self) -> tuple[list[str], list[str]]:
            return ["data"], ["nemo_judgment", "nemo_keep"]

        def setup(self, worker_metadata: dict[str, Any] | None = None) -> None:
            self.client = OpenAIClient(
                base_url=api_base,
                api_key=api_key,
                timeout=180,
            )
            self.client.setup()

        def process(self, task: DocumentBatch) -> DocumentBatch:
            if self.client is None:
                self.setup({})

            data = task.data.copy()
            judgments = []
            keep = []
            generation = GenerationConfig(temperature=0.0, max_tokens=4096)
            for index, row in data.iterrows():
                evidence = retrieve_source_evidence(
                    row["question"], row["answer"], row["source_text"]
                )
                if not evidence:
                    judgment = {
                        "grounded": False,
                        "score": 1,
                        "reason": (
                            "No matching source excerpt was found; manual review is required."
                        ),
                    }
                else:
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a strict dataset quality judge. Evaluate only the "
                                "evidence in the provided source excerpts. Do not invent facts."
                            ),
                        },
                        {
                            "role": "user",
                            "content": build_judge_prompt(
                                row["question"], row["answer"], evidence
                            ),
                        },
                    ]
                    responses = self.client.query_model(
                        messages=messages,
                        model=model,
                        generation_config=generation,
                    )
                    if len(responses) != 1:
                        raise RuntimeError(
                            f"NeMo semantic judge returned {len(responses)} responses "
                            f"for pair {index}"
                        )
                    try:
                        judgment = parse_judgment(responses[0])
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid NeMo judgment for pair {index}: {exc}"
                        ) from exc
                judgments.append(judgment)
                keep.append(should_keep_judgment(judgment, self.threshold))

            data["nemo_judgment"] = judgments
            data["nemo_keep"] = keep
            return DocumentBatch(
                dataset_name=task.dataset_name,
                data=data,
                _metadata=task._metadata,
                _stage_perf=task._stage_perf,
            )

    return NemoSemanticJudgeStage()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input Q&A JSON")
    parser.add_argument("--source", type=Path, required=True, help="Extracted source text")
    parser.add_argument("--output", type=Path, required=True, help="Judgment audit JSON")
    parser.add_argument("--accepted-output", type=Path, required=True, help="Accepted SFT JSON")
    parser.add_argument("--api-base", required=True, help="OpenAI-compatible API URL")
    parser.add_argument("--model", required=True, help="Served model alias")
    parser.add_argument("--threshold", type=int, default=4, help="Minimum score (1-5)")
    return parser


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def split_judgment_outputs(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    judged_pairs = []
    accepted_pairs = []
    for row in rows:
        pair = dict(row["_original_pair"])
        keep_pair = bool(row["nemo_keep"])
        judged_pairs.append(
            {
                **pair,
                "nemo_judgment": row["nemo_judgment"],
                "nemo_keep": keep_pair,
            }
        )
        if keep_pair:
            accepted_pairs.append(
                {"question": pair["question"], "answer": pair["answer"]}
            )
    return judged_pairs, accepted_pairs


def build_sft_document(accepted_pairs: list[dict[str, str]]) -> dict[str, Any]:
    return {"qa_pairs": accepted_pairs}


def run(args: argparse.Namespace) -> tuple[int, int]:
    if not 1 <= args.threshold <= 5:
        raise ValueError("--threshold must be between 1 and 5")

    import pandas as pd
    from nemo_curator.pipeline import Pipeline
    from nemo_curator.tasks import DocumentBatch

    metadata, pairs = load_qa_document(
        json.loads(args.input.read_text(encoding="utf-8"))
    )
    source_text = args.source.read_text(encoding="utf-8")
    if not source_text.strip():
        raise ValueError(f"source text is empty: {args.source}")

    rows = [
        {**pair, "_original_pair": pair, "source_text": source_text}
        for pair in pairs
    ]
    pipeline = Pipeline(
        name="itsm_nemo_semantic_judge",
        stages=[
            create_nemo_semantic_judge_stage(
                api_base=args.api_base,
                api_key=os.getenv("NEMO_JUDGE_API_KEY", "local-no-auth"),
                model=args.model,
                threshold=args.threshold,
            )
        ],
    )
    result = pipeline.run(
        initial_tasks=[
            DocumentBatch(
                dataset_name=args.input.stem,
                data=pd.DataFrame(rows),
            )
        ]
    )
    if not result:
        raise RuntimeError("NeMo Curator pipeline returned no judged records")

    records = [
        row
        for task in result
        for row in task.data.to_dict(orient="records")
    ]
    judged_pairs, accepted_pairs = split_judgment_outputs(records)

    _write_json(args.output, {**metadata, "qa_pairs": judged_pairs})
    _write_json(args.accepted_output, build_sft_document(accepted_pairs))
    return len(judged_pairs), len(accepted_pairs)


def main() -> int:
    args = build_parser().parse_args()
    if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
        raise SystemExit(
            "NeMo Curator 1.4 requires Python 3.11-3.13; run this script with "
            "the interpreter configured by NEMO_CURATOR_PYTHON."
        )
    try:
        judged, accepted = run(args)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("nemo_curator"):
            raise SystemExit(
                "NeMo Curator is not installed in this Python environment. "
                "Install requirements-nemo-curator.txt in a Python 3.11-3.13 "
                "environment and set NEMO_CURATOR_PYTHON."
            ) from exc
        raise
    print(f"NeMo Curator judged {judged} pairs; retained {accepted}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
