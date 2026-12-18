#!/usr/bin/env python3
"""Generate ITSM Q&A with Meta's Synthetic Data Kit and judge it with NeMo.

Install ``docling`` and ``synthetic-data-kit`` in the active Python environment.
Start the local GPT-OSS model server separately, then run:

    python pipeline_python/synthetic_data_kit_itsm.py

The discovered GPT-OSS GGUF can be served with:

    ~/Work/llama.cpp/build/bin/llama-server \\
      -m ~/Work/gpt-oss-1-lac/gpt_oss_lora_final_match_epoch1/checkpoint_2000_gguf_gguf/gpt-oss-20b.MXFP4.gguf \\
      --alias gpt-oss-20b --host 127.0.0.1 --port 8002 -ngl all -c 8192

Each invocation writes to a new timestamped folder under demo/outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

import yaml
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_BASE = "http://127.0.0.1:8002/v1"
DEFAULT_MODEL = "gpt-oss-20b"
DEFAULT_GGUF_PATH = (
    Path.home()
    / "Work"
    / "gpt-oss-1-lac"
    / "gpt_oss_lora_final_match_epoch1"
    / "checkpoint_2000_gguf_gguf"
    / "gpt-oss-20b.MXFP4.gguf"
)

ITSM_QA_PROMPT = """Create {num_pairs} high-quality ITSM question-answer pairs from this source.
Write them for supervised fine-tuning: the answers should teach a model to explain
ITSM concepts and practices accurately, not just recall short facts.

Rules:
- Prefer explanatory, multi-part questions that need synthesis of the source.
- Aim for 100-180 words per answer when the source provides enough evidence.
- Start with a direct answer, then explain relevant details, steps, roles,
  conditions, trade-offs, or rationale stated in the source.
- Be thorough but not padded. A short answer is appropriate for a genuinely
  narrow factual question; do not repeat points just to reach a word count.
- Keep every claim grounded in the source. Never invent examples, ticket IDs,
  incident details, customer impact, root causes, resolutions, or procedures.
- If the source does not establish a detail, say so rather than infer it.
- Avoid duplicate questions, trivial section/page lookups, and irrelevant metadata.
- Return only a valid JSON array with this schema:
[
  {{
    "question": "A substantive question answerable from the source?",
    "answer": "A detailed, clear explanation grounded in the source."
  }}
]

Source text:
{text}
"""

QA_RATING_PROMPT = """Rate each question-answer pair from 1 to 10 based on:
- Accuracy (0-3): factual correctness
- Relevance (0-2): relevance to the source
- Completeness and depth (0-2): enough explanation for the complexity of the question
- Clarity (0-1): clear, well-organized language
- Usefulness (0-2): value for supervised fine-tuning

Do not score length by itself. Penalize an answer that is too terse to answer a
complex question, but do not penalize a concise answer to a narrow factual question.
Do not reward repetition or unsupported detail.
Return only valid JSON with this schema:
[
  {{
    "question": "Exact question text",
    "answer": "Exact answer text",
    "rating": 8
  }}
]

Pairs to rate:
{pairs}
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract PDFs with Docling, generate ITSM-focused Q&A with "
            "Meta's Synthetic Data Kit, then curate and semantically judge pairs."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "input",
        help="Directory containing source PDFs (default: project input/)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "demo" / "outputs" / "synthetic_data_kit",
        help="Root folder for timestamped run outputs",
    )
    parser.add_argument(
        "--api-base",
        default=os.getenv("SYNTHETIC_DATA_API_BASE", DEFAULT_API_BASE),
        help="OpenAI-compatible API base URL (default: local llama.cpp)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("SYNTHETIC_DATA_MODEL", DEFAULT_MODEL),
        help="Model alias served by the API endpoint (default: gpt-oss-20b)",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=20,
        help="Target number of Q&A pairs to generate per PDF",
    )
    parser.add_argument(
        "--curate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Synthetic Data Kit curation after generation (default: enabled)",
    )
    parser.add_argument(
        "--curate-threshold",
        type=float,
        default=7.0,
        help="Keep examples scoring at least this quality threshold (1-10)",
    )
    parser.add_argument(
        "--nemo-judge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run NeMo Curator semantic judging after Meta curation (default: enabled)",
    )
    parser.add_argument(
        "--nemo-python",
        default=os.getenv(
            "NEMO_CURATOR_PYTHON",
            str(PROJECT_ROOT / ".venv-nemo" / "bin" / "python")
            if (PROJECT_ROOT / ".venv-nemo" / "bin" / "python").is_file()
            else sys.executable,
        ),
        help="Python 3.11-3.13 environment containing NeMo Curator",
    )
    parser.add_argument(
        "--nemo-judge-model",
        default=os.getenv("NEMO_JUDGE_MODEL"),
        help="Judge model alias (default: the generation model)",
    )
    parser.add_argument(
        "--nemo-threshold",
        type=int,
        default=4,
        help="Minimum NeMo semantic score to retain (1-5, default: 4)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed Synthetic Data Kit progress",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep raw generated data and temporary files after a successful run",
    )
    return parser


def build_config(
    *,
    input_dir: Path,
    parsed_dir: Path,
    generated_dir: Path,
    curated_dir: Path,
    final_dir: Path,
    api_base: str,
    model: str,
    num_pairs: int,
    curate_threshold: float,
) -> dict[str, object]:
    return {
        "paths": {
            "input": str(input_dir),
            "output": {
                "parsed": str(parsed_dir),
                "generated": str(generated_dir),
                "curated": str(curated_dir),
                "final": str(final_dir),
            },
        },
        "llm": {"provider": "api-endpoint"},
        "api-endpoint": {
            "api_base": api_base,
            "api_key": "local-no-auth",
            "model": model,
            "max_retries": 3,
            "retry_delay": 1.0,
            "sleep_time": 0.1,
        },
        "generation": {
            "temperature": 0.2,
            "top_p": 0.9,
            "chunk_size": 7000,
            "overlap": 350,
            "max_tokens": 1536,
            "num_pairs": num_pairs,
            "batch_size": 4,
            "max_context_length": 8000,
        },
        "curate": {
            "threshold": curate_threshold,
            "batch_size": 1,
            "inference_batch": 1,
            "temperature": 0.1,
        },
        "prompts": {
            "summary": (
                "Summarize this document in 3-5 sentences, focusing on the main "
                "topic and key concepts."
            ),
            "qa_generation": ITSM_QA_PROMPT,
            "qa_rating": QA_RATING_PROMPT,
        },
    }


def run_sdk_command(
    executable: str,
    config_path: Path,
    working_dir: Path,
    command: list[str],
) -> None:
    subprocess.run(
        [executable, "--config", str(config_path), *command],
        cwd=working_dir,
        check=True,
    )


def cleanup_pipeline_intermediates(
    run_dir: Path,
    *,
    keep_meta_curated: bool,
    keep_nemo_judgments: bool,
) -> None:
    intermediate_dirs = [
        run_dir / "docling_text",
        run_dir / "generated",
        run_dir / "sdk_work",
        run_dir / "parsed",
    ]
    if not keep_meta_curated:
        intermediate_dirs.append(run_dir / "curated")
    if not keep_nemo_judgments:
        intermediate_dirs.append(run_dir / "nemo_judged")

    for path in intermediate_dirs:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            raise NotADirectoryError(
                f"Expected an intermediate directory during cleanup: {path}"
            )

    config_path = run_dir / "synthetic_data_kit_config.yaml"
    if config_path.is_file():
        config_path.unlink()
    elif config_path.exists():
        raise IsADirectoryError(
            f"Expected a pipeline configuration file during cleanup: {config_path}"
        )


def verify_model_server(api_base: str, model: str) -> None:
    try:
        with urlopen(f"{api_base}/models", timeout=5) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ConnectionError(
            f"Cannot reach the model API at {api_base}. Start the default GPT-OSS "
            "server with:\n"
            f"  ~/Work/llama.cpp/build/bin/llama-server -m {DEFAULT_GGUF_PATH} "
            f"--alias {model} --host 127.0.0.1 --port 8002 -ngl all -c 8192"
        ) from exc

    model_ids = {
        entry.get("id")
        for entry in payload.get("data", [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    if model not in model_ids:
        available = ", ".join(sorted(model_ids)) or "(none reported)"
        raise RuntimeError(
            f"Model alias {model!r} is not served by {api_base}; "
            f"the endpoint reports: {available}"
        )


def verify_nemo_environment(python_executable: str) -> None:
    probe = (
        "import sys; "
        "from nemo_curator.pipeline import Pipeline; "
        "from nemo_curator.tasks import DocumentBatch; "
        "from nemo_curator.models.client.openai_client import OpenAIClient; "
        "print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    )
    result = subprocess.run(
        [python_executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            "NeMo Curator is unavailable in the configured Python environment. "
            "Install requirements-nemo-curator.txt into Python 3.11-3.13 and set "
            "NEMO_CURATOR_PYTHON to that environment's interpreter."
            + (f"\nInterpreter output: {detail}" if detail else "")
        )
    version_lines = result.stdout.strip().splitlines()
    version_parts = version_lines[-1].split(".") if version_lines else []
    if (
        len(version_parts) != 2
        or version_parts[0] != "3"
        or not (11 <= int(version_parts[1]) <= 13)
    ):
        raise RuntimeError(
            "NeMo Curator 1.4 requires Python 3.11-3.13; "
            f"{python_executable} reported {result.stdout.strip()!r}"
        )


def main() -> int:
    args = build_parser().parse_args()
    if args.num_pairs < 1:
        raise SystemExit("--num-pairs must be greater than zero")
    if not 1 <= args.curate_threshold <= 10:
        raise SystemExit("--curate-threshold must be between 1 and 10")
    if not 1 <= args.nemo_threshold <= 5:
        raise SystemExit("--nemo-threshold must be between 1 and 5")

    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"PDF input directory does not exist: {input_dir}")

    pdf_files = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")

    sdk_executable = shutil.which("synthetic-data-kit")
    if sdk_executable is None:
        interpreter_sdk = Path(sys.executable).parent / "synthetic-data-kit"
        if interpreter_sdk.is_file() and os.access(interpreter_sdk, os.X_OK):
            sdk_executable = str(interpreter_sdk)
    if sdk_executable is None:
        raise FileNotFoundError(
            "Synthetic Data Kit CLI not found on PATH or next to the active "
            f"Python interpreter ({sys.executable}). Install it in this "
            "environment with: uv pip install --python "
            f"{sys.executable} synthetic-data-kit"
        )
    if args.nemo_judge:
        verify_nemo_environment(args.nemo_python)

    api_base = args.api_base.rstrip("/")
    verify_model_server(api_base, args.model)
    judge_model = args.nemo_judge_model or args.model
    if args.nemo_judge and judge_model != args.model:
        verify_model_server(api_base, judge_model)
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
    run_dir = args.output_root.expanduser().resolve() / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    text_dir = run_dir / "docling_text"
    generated_root = run_dir / "generated"
    curated_root = run_dir / "curated"
    nemo_judged_root = run_dir / "nemo_judged"
    sdk_work_dir = run_dir / "sdk_work"
    parsed_dir = run_dir / "parsed"
    final_dir = run_dir / "final"
    for directory in (
        text_dir,
        generated_root,
        curated_root,
        nemo_judged_root,
        sdk_work_dir,
        parsed_dir,
        final_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "synthetic_data_kit_config.yaml"
    config = build_config(
        input_dir=text_dir,
        parsed_dir=parsed_dir,
        generated_dir=generated_root,
        curated_dir=curated_root,
        final_dir=final_dir,
        api_base=api_base,
        model=args.model,
        num_pairs=args.num_pairs,
        curate_threshold=args.curate_threshold,
    )
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    pipeline_options = PdfPipelineOptions(
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU)
    )
    pipeline_options.do_table_structure = True
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    for index, pdf_path in enumerate(pdf_files, start=1):
        safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", pdf_path.stem).strip("._")
        input_stem = f"{index:03d}_{safe_stem or 'document'}"
        text_path = text_dir / f"{input_stem}.txt"
        markdown = converter.convert(pdf_path).document.export_to_markdown()
        text_path.write_text(markdown, encoding="utf-8")
        print(f"\n[{index}/{len(pdf_files)}] Docling extracted: {pdf_path.name}")

        generated_dir = generated_root / input_stem
        generated_dir.mkdir(parents=True, exist_ok=False)
        create_command = [
            "create",
            str(text_path),
            "--type",
            "qa",
            "--output-dir",
            str(generated_dir),
            "--num-pairs",
            str(args.num_pairs),
            "--api-base",
            api_base,
            "--model",
            args.model,
        ]
        if args.verbose:
            create_command.append("--verbose")
        run_sdk_command(sdk_executable, config_path, sdk_work_dir, create_command)

        generated_files = sorted(
            path
            for path in generated_dir.glob("*.json")
            if path.name != "test_write.json"
        )
        if len(generated_files) != 1:
            raise RuntimeError(
                f"Expected one generated JSON file in {generated_dir}, "
                f"found {len(generated_files)}"
            )
        generated_file = generated_files[0]
        print(f"Generated Q&A: {generated_file}")

        selected_input = generated_file
        if args.curate:
            curated_dir = curated_root / input_stem
            curated_dir.mkdir(parents=True, exist_ok=False)
            curated_file = curated_dir / f"{input_stem}_meta_curated.json"
            curate_command = [
                "curate",
                str(generated_file),
                "--output",
                str(curated_file),
                "--threshold",
                str(args.curate_threshold),
                "--api-base",
                api_base,
                "--model",
                args.model,
            ]
            if args.verbose:
                curate_command.append("--verbose")
            run_sdk_command(sdk_executable, config_path, sdk_work_dir, curate_command)
            if not curated_file.is_file():
                raise FileNotFoundError(
                    f"Synthetic Data Kit did not create its curated output: {curated_file}"
                )
            print(f"Meta-curated Q&A: {curated_file}")
            selected_input = curated_file

        final_file = final_dir / f"{input_stem}_nemo_curated.json"
        if args.nemo_judge:
            judged_dir = nemo_judged_root / input_stem
            judged_dir.mkdir(parents=True, exist_ok=False)
            judged_file = judged_dir / f"{input_stem}_nemo_judgments.json"
            subprocess.run(
                [
                    args.nemo_python,
                    str(PROJECT_ROOT / "pipeline_python" / "nemo_curator_judge.py"),
                    "--input",
                    str(selected_input),
                    "--source",
                    str(text_path),
                    "--output",
                    str(judged_file),
                    "--accepted-output",
                    str(final_file),
                    "--api-base",
                    api_base,
                    "--model",
                    judge_model,
                    "--threshold",
                    str(args.nemo_threshold),
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )
            print(f"NeMo judgments: {judged_file}")
            print(f"NeMo-curated accepted Q&A: {final_file}")
        else:
            final_file = final_dir / f"{input_stem}_final.json"
            shutil.copy2(selected_input, final_file)
            print(f"Final Q&A (NeMo judging disabled): {final_file}")

    if not args.keep_intermediates:
        cleanup_pipeline_intermediates(
            run_dir,
            keep_meta_curated=args.curate,
            keep_nemo_judgments=args.nemo_judge,
        )

    print(f"\nRun outputs saved under: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
