"""
Paper-style G-Eval benchmark using native reward implementation.

Run with:
    uv run ep local-test --entry benchmarks/test_geval.py::test_geval_benchmark --ignore-docker
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from eval_protocol.models import EvaluationRow, MetricResult
from eval_protocol.pytest import evaluation_test
from eval_protocol.pytest.default_no_op_rollout_processor import NoOpRolloutProcessor

from geval.reward import SUMMEVAL_DIMENSIONS, summeval_g_eval_reward

DEFAULT_DATASET = "data/summeval_sample_100.jsonl"
DEFAULT_JUDGE_MODEL = "gpt-4.1-mini"


def _resolve_data_path() -> Path:
    override_path = os.getenv("GEVAL_DATA_PATH")
    if override_path:
        path = Path(override_path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        return path
    return Path(__file__).resolve().parents[1] / DEFAULT_DATASET


def _load_rows() -> List[EvaluationRow]:
    data_path = _resolve_data_path()
    if not data_path.exists():
        raise FileNotFoundError(f"G-Eval dataset file not found: {data_path}")
    rows: List[EvaluationRow] = []
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(EvaluationRow.model_validate(json.loads(line)))
    if not rows:
        raise RuntimeError(f"No rows loaded from {data_path}")
    return rows


def _average_ranks(values: List[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_centered = [x - x_mean for x in xs]
    y_centered = [y - y_mean for y in ys]
    num = sum(x * y for x, y in zip(x_centered, y_centered))
    den_x = sum(x * x for x in x_centered) ** 0.5
    den_y = sum(y * y for y in y_centered) ** 0.5
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def _resolve_judge_auth() -> tuple[Optional[str], Optional[str]]:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("EP_LLM_API_BASE") or os.getenv("EP_LLM_BASE_URL")

    fireworks_key = os.getenv("FIREWORKS_API_KEY")
    if api_key is None and fireworks_key:
        api_key = fireworks_key
        if base_url is None:
            base_url = "https://api.fireworks.ai/inference/v1"

    return api_key, base_url


SUMMEVAL_ROWS = _load_rows()
DIMENSION = os.getenv("GEVAL_DIMENSION", "consistency").lower().strip()
JUDGE_MODEL = os.getenv("GEVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
SAMPLE_FALLBACK_N = int(os.getenv("GEVAL_SAMPLING_FALLBACK_N", "20"))
TOP_LOGPROBS = int(os.getenv("GEVAL_TOP_LOGPROBS", "5"))


@pytest.mark.skipif(
    not (os.getenv("OPENAI_API_KEY") or os.getenv("FIREWORKS_API_KEY")),
    reason="Set OPENAI_API_KEY or FIREWORKS_API_KEY to run this benchmark.",
)
@evaluation_test(
    input_rows=[SUMMEVAL_ROWS],
    rollout_processor=NoOpRolloutProcessor(),
    aggregation_method="mean",
    mode="all",
)
def test_geval_benchmark(rows: List[EvaluationRow]) -> List[EvaluationRow]:
    if DIMENSION not in SUMMEVAL_DIMENSIONS:
        valid = ", ".join(sorted(SUMMEVAL_DIMENSIONS))
        raise ValueError(f"Unknown GEVAL_DIMENSION={DIMENSION!r}. Valid values: {valid}")

    api_key, base_url = _resolve_judge_auth()
    score_range = SUMMEVAL_DIMENSIONS[DIMENSION]["score_range"]
    score_min, score_max = score_range

    pred_by_doc: Dict[str, List[float]] = {}
    human_by_doc: Dict[str, List[float]] = {}

    for row in rows:
        eval_result = summeval_g_eval_reward(
            messages=[message.model_dump(exclude_none=True) for message in row.messages],
            ground_truth=row.ground_truth if isinstance(row.ground_truth, str) else None,
            dimension=DIMENSION,
            model=JUDGE_MODEL,
            openai_api_key=api_key,
            openai_base_url=base_url,
            use_probability_weighting=True,
            top_logprobs=TOP_LOGPROBS,
            sampling_fallback_n=SAMPLE_FALLBACK_N,
            normalize_to_0_1=True,
        )
        row.evaluation_result = eval_result

        summeval_meta = getattr(row.input_metadata, "summeval", {}) or {}
        if not isinstance(summeval_meta, dict):
            continue
        doc_id = str(summeval_meta.get("doc_id", ""))
        human_scores = summeval_meta.get("human_scores", {})
        if not isinstance(human_scores, dict):
            continue
        human_raw = human_scores.get(DIMENSION)
        if human_raw is None:
            continue

        try:
            human_raw_float = float(human_raw)
        except (TypeError, ValueError):
            continue
        human_norm = (human_raw_float - score_min) / (score_max - score_min)
        human_norm = max(0.0, min(1.0, human_norm))
        eval_result.metrics["summeval_human_score"] = MetricResult(
            score=human_norm,
            reason=f"Human {DIMENSION} score normalized from {human_raw_float:.3f}.",
            is_score_valid=True,
            data={"raw_score": human_raw_float, "score_range": [score_min, score_max]},
        )

        if doc_id:
            pred_by_doc.setdefault(doc_id, []).append(eval_result.score)
            human_by_doc.setdefault(doc_id, []).append(human_norm)

    doc_spearmans: List[float] = []
    for doc_id, preds in pred_by_doc.items():
        humans = human_by_doc.get(doc_id, [])
        corr = _spearman(preds, humans)
        if corr is not None:
            doc_spearmans.append(corr)

    if doc_spearmans:
        avg_spearman = sum(doc_spearmans) / len(doc_spearmans)
        normalized_avg = max(0.0, min(1.0, (avg_spearman + 1.0) / 2.0))
        for row in rows:
            if row.evaluation_result is None:
                continue
            row.evaluation_result.metrics["summeval_doc_spearman"] = MetricResult(
                score=normalized_avg,
                reason=(
                    f"Average per-document Spearman correlation ({DIMENSION}) = {avg_spearman:.4f} "
                    f"over {len(doc_spearmans)} docs."
                ),
                is_score_valid=True,
                data={"raw_spearman": avg_spearman, "num_docs": len(doc_spearmans), "dimension": DIMENSION},
            )

    return rows
