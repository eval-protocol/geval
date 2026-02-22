import json
import math
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from eval_protocol.models import EvaluateResult, Message, MetricResult
from eval_protocol.typed_interface import reward_function

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


DEFAULT_G_EVAL_CRITERIA = (
    "Assess the quality of ACTUAL_OUTPUT with respect to INPUT and EXPECTED_OUTPUT. "
    "Prefer answers that are accurate, relevant, and clear."
)

DEFAULT_G_EVAL_STEPS = [
    "Read INPUT and identify the task requirements and constraints.",
    "Compare ACTUAL_OUTPUT against INPUT and EXPECTED_OUTPUT for correctness and relevance.",
    "Assign an integer score based on the evaluation criteria.",
]


SUMMEVAL_DIMENSIONS: Dict[str, Dict[str, Any]] = {
    "coherence": {
        "criteria": (
            'Coherence (1-5) - the collective quality of all sentences. The summary should be '
            'well-structured and well-organized, not a heap of related information.'
        ),
        "steps": [
            "Read the source article and identify the main topic and key points.",
            "Read the summary and check whether it presents key points in a clear, logical order.",
            "Assign a coherence score from 1 (lowest) to 5 (highest).",
        ],
        "score_range": (1, 5),
    },
    "consistency": {
        "criteria": (
            "Consistency (1-5) - factual alignment between the summary and source. "
            "Penalize hallucinated or unsupported facts."
        ),
        "steps": [
            "Read the source article carefully and identify key facts.",
            "Compare the summary against the source and identify unsupported statements.",
            "Assign a consistency score from 1 (lowest) to 5 (highest).",
        ],
        "score_range": (1, 5),
    },
    "relevance": {
        "criteria": (
            "Relevance (1-5) - selection of important content from the source. "
            "Penalize redundancy and irrelevant details."
        ),
        "steps": [
            "Identify the main points from the source article.",
            "Check whether the summary covers important points without unnecessary details.",
            "Assign a relevance score from 1 (lowest) to 5 (highest).",
        ],
        "score_range": (1, 5),
    },
    "fluency": {
        "criteria": (
            "Fluency (1-3) - grammar, spelling, punctuation, word choice, and sentence structure quality."
        ),
        "steps": [
            "Read the summary only and evaluate readability and grammatical quality.",
            "Identify major grammar, punctuation, or wording issues.",
            "Assign a fluency score from 1 (poor) to 3 (good).",
        ],
        "score_range": (1, 3),
    },
}


def _coerce_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    parts.append(str(part["text"]))
                else:
                    parts.append(json.dumps(part))
            else:
                parts.append(str(part))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])
        return json.dumps(content)
    return str(content)


def _message_role_and_text(message: Union[Message, Dict[str, Any]]) -> Tuple[str, str]:
    if isinstance(message, Message):
        return message.role, _coerce_content_to_text(message.content)
    if isinstance(message, dict):
        return str(message.get("role", "")), _coerce_content_to_text(message.get("content", ""))
    return "", ""


def _extract_io(messages: Union[List[Message], List[Dict[str, Any]]]) -> Tuple[str, str]:
    if not messages:
        return "", ""

    rendered: List[Tuple[str, str]] = []
    for message in messages:
        role, text = _message_role_and_text(message)
        rendered.append((role, text))

    actual_output = ""
    for role, text in reversed(rendered):
        if role == "assistant" and text.strip():
            actual_output = text
            break

    if not actual_output and rendered:
        actual_output = rendered[-1][1]

    input_lines: List[str] = []
    for role, text in rendered[:-1]:
        if not text.strip():
            continue
        label = role.upper() if role else "MESSAGE"
        input_lines.append(f"{label}:\n{text}")
    input_text = "\n\n".join(input_lines).strip()
    return input_text, actual_output.strip()


def _normalize_score(score: float, score_range: Tuple[int, int]) -> float:
    lower, upper = score_range
    if upper <= lower:
        return 0.0
    normalized = (score - lower) / float(upper - lower)
    return max(0.0, min(1.0, normalized))


def _clamp_discrete_score(score: float, score_range: Tuple[int, int]) -> int:
    lower, upper = score_range
    if score < lower:
        return lower
    if score > upper:
        return upper
    return int(round(score))


def _parse_score_reason(raw_text: str, score_range: Tuple[int, int]) -> Tuple[int, str]:
    lower, upper = score_range
    raw_text = (raw_text or "").strip()
    if not raw_text:
        return lower, "Judge returned empty content."

    reason = raw_text
    score: Optional[float] = None

    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            maybe_score = data.get("score")
            maybe_reason = data.get("reason")
            if isinstance(maybe_score, (int, float, str)):
                score = float(maybe_score)
            if isinstance(maybe_reason, str):
                reason = maybe_reason.strip() or reason
    except Exception:
        pass

    if score is None:
        score_match = re.search(r'"?score"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', raw_text, flags=re.IGNORECASE)
        if not score_match:
            score_match = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\b", raw_text)
        if score_match:
            try:
                score = float(score_match.group(1))
            except ValueError:
                score = None

    if score is None:
        return lower, reason

    return _clamp_discrete_score(score, (lower, upper)), reason


def _try_int_token(token: str) -> Optional[int]:
    token = token.strip()
    if token.startswith('"') and token.endswith('"'):
        token = token[1:-1]
    if not token or not token.isdigit():
        return None
    return int(token)


def _extract_probabilities_from_logprobs(
    response: Any,
    chosen_score: int,
    score_range: Tuple[int, int],
    min_logprob: float = math.log(0.01),
) -> Optional[Dict[int, float]]:
    try:
        content_logprobs = response.choices[0].logprobs.content
    except Exception:
        return None
    if not content_logprobs:
        return None

    chosen_token_logprobs = None
    chosen_str = str(chosen_score)
    for token_logprob in content_logprobs:
        token_text = str(getattr(token_logprob, "token", "")).strip()
        if token_text == chosen_str:
            chosen_token_logprobs = token_logprob
            break

    if chosen_token_logprobs is None:
        return None

    lower, upper = score_range
    score_to_prob: Dict[int, float] = {}

    token_candidates = list(getattr(chosen_token_logprobs, "top_logprobs", []) or [])
    token_candidates.append(chosen_token_logprobs)

    for item in token_candidates:
        token_text = str(getattr(item, "token", ""))
        maybe_score = _try_int_token(token_text)
        if maybe_score is None or maybe_score < lower or maybe_score > upper:
            continue
        logprob = getattr(item, "logprob", None)
        if logprob is None:
            continue
        if logprob < min_logprob:
            continue
        linear_prob = math.exp(logprob)
        score_to_prob[maybe_score] = score_to_prob.get(maybe_score, 0.0) + linear_prob

    if not score_to_prob:
        return None

    total_prob = sum(score_to_prob.values())
    if total_prob <= 0:
        return None
    return {k: v / total_prob for k, v in score_to_prob.items()}


def _expected_score_from_distribution(score_probs: Mapping[int, float]) -> float:
    return sum(score * prob for score, prob in score_probs.items())


def _distribution_confidence(score_probs: Mapping[int, float]) -> Tuple[float, float]:
    if not score_probs:
        return 0.0, 1.0
    values = list(score_probs.values())
    confidence = max(values)
    entropy = 0.0
    for p in values:
        if p > 0:
            entropy -= p * math.log(p)
    max_entropy = math.log(len(values)) if len(values) > 1 else 1.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    return confidence, normalized_entropy


def _build_geval_prompt(
    input_text: str,
    actual_output: str,
    expected_output: Optional[str],
    criteria: str,
    evaluation_steps: Sequence[str],
    score_range: Tuple[int, int],
) -> str:
    lower, upper = score_range
    steps_text = "\n".join(f"{idx}. {step}" for idx, step in enumerate(evaluation_steps, start=1))
    expected_output_block = f"EXPECTED_OUTPUT:\n{expected_output}\n\n" if expected_output else ""
    return (
        "You are an evaluator following the G-Eval style form-filling paradigm.\n"
        "Evaluate ACTUAL_OUTPUT using the criteria and evaluation steps.\n"
        f"Return STRICT JSON with keys \"score\" and \"reason\".\n"
        f"\"score\" must be an integer from {lower} to {upper}.\n\n"
        "Evaluation Criteria:\n"
        f"{criteria}\n\n"
        "Evaluation Steps:\n"
        f"{steps_text}\n\n"
        "Test Case:\n"
        f"INPUT:\n{input_text or '(empty)'}\n\n"
        f"{expected_output_block}"
        f"ACTUAL_OUTPUT:\n{actual_output or '(empty)'}\n\n"
        "JSON:"
    )


def _make_openai_client(openai_api_key: Optional[str], openai_base_url: Optional[str]) -> Any:
    if OpenAI is None:
        raise ImportError("OpenAI package not installed.")

    client_kwargs: Dict[str, Any] = {}
    if openai_api_key:
        client_kwargs["api_key"] = openai_api_key
    if openai_base_url:
        client_kwargs["base_url"] = openai_base_url
    return OpenAI(**client_kwargs)


def _sample_score_distribution(
    client: Any,
    prompt: str,
    model: str,
    score_range: Tuple[int, int],
    n_samples: int,
    sampling_temperature: float,
) -> Optional[Dict[int, float]]:
    if n_samples <= 0:
        return None

    lower, upper = score_range
    parsed_scores: List[int] = []
    remaining = n_samples
    while remaining > 0:
        batch_size = min(remaining, 20)
        request_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": sampling_temperature,
            "max_tokens": 128,
            "n": batch_size,
            "response_format": {"type": "json_object"},
        }
        try:
            response = client.chat.completions.create(**request_kwargs)
        except Exception:
            # Fallback for providers that reject "n" and/or JSON mode.
            request_kwargs.pop("n", None)
            request_kwargs.pop("response_format", None)
            response = client.chat.completions.create(**request_kwargs)

        choices = getattr(response, "choices", []) or []
        for choice in choices:
            content = getattr(getattr(choice, "message", None), "content", "") or ""
            parsed_score, _ = _parse_score_reason(content, score_range)
            parsed_scores.append(parsed_score)

        if len(choices) == 0:
            break
        remaining -= len(choices)

    if not parsed_scores:
        return None

    freq: Dict[int, float] = {}
    for score in parsed_scores:
        if score < lower or score > upper:
            continue
        freq[score] = freq.get(score, 0.0) + 1.0

    total = sum(freq.values())
    if total <= 0:
        return None
    return {score: count / total for score, count in freq.items()}


@reward_function
def g_eval_reward(
    messages: Union[List[Message], List[Dict[str, Any]]],
    ground_truth: Optional[str] = None,
    criteria: str = DEFAULT_G_EVAL_CRITERIA,
    evaluation_steps: Optional[List[str]] = None,
    score_range: Tuple[int, int] = (1, 5),
    model: str = "gpt-4.1-mini",
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    use_probability_weighting: bool = True,
    top_logprobs: int = 5,
    sampling_fallback_n: int = 0,
    sampling_fallback_temperature: float = 1.0,
    normalize_to_0_1: bool = True,
    **kwargs: Any,
) -> EvaluateResult:
    """
    Native G-Eval reward without deepeval dependency.

    Supports two probability-normalization modes:
    1. Logprob expectation from the judge's score token (preferred when available).
    2. Sampling-based expectation fallback, inspired by the original G-Eval release.
    """
    if not messages:
        return EvaluateResult(
            score=0.0,
            is_score_valid=False,
            reason="No messages provided.",
            metrics={
                "g_eval_error": MetricResult(
                    score=0.0,
                    is_score_valid=False,
                    reason="No messages provided.",
                )
            },
        )

    input_text, actual_output = _extract_io(messages)
    if not actual_output:
        return EvaluateResult(
            score=0.0,
            is_score_valid=False,
            reason="No assistant output found for evaluation.",
            metrics={
                "g_eval_error": MetricResult(
                    score=0.0,
                    is_score_valid=False,
                    reason="No assistant output found for evaluation.",
                )
            },
        )

    steps = evaluation_steps or DEFAULT_G_EVAL_STEPS
    expected_output = ground_truth if isinstance(ground_truth, str) and ground_truth.strip() else None

    if openai_api_key is None:
        openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_base_url is None:
        openai_base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("EP_LLM_API_BASE") or os.getenv("EP_LLM_BASE_URL")

    if openai_api_key is None and (openai_base_url is None or "fireworks.ai" not in openai_base_url):
        return EvaluateResult(
            score=0.0,
            is_score_valid=False,
            reason="Missing OPENAI_API_KEY.",
            metrics={
                "g_eval_error": MetricResult(
                    score=0.0,
                    is_score_valid=False,
                    reason="Missing OPENAI_API_KEY.",
                )
            },
        )

    prompt = _build_geval_prompt(
        input_text=input_text,
        actual_output=actual_output,
        expected_output=expected_output,
        criteria=criteria,
        evaluation_steps=steps,
        score_range=score_range,
    )

    try:
        client = _make_openai_client(openai_api_key=openai_api_key, openai_base_url=openai_base_url)
        call_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
        }
        if use_probability_weighting:
            call_kwargs["logprobs"] = True
            call_kwargs["top_logprobs"] = top_logprobs

        try:
            response = client.chat.completions.create(**call_kwargs)
        except Exception:
            # Fallback for providers that do not support logprobs.
            call_kwargs.pop("logprobs", None)
            call_kwargs.pop("top_logprobs", None)
            response = client.chat.completions.create(**call_kwargs)

        judge_content = getattr(response.choices[0].message, "content", "") or ""
        discrete_score, judge_reason = _parse_score_reason(judge_content, score_range)

        probability_source = "none"
        score_distribution: Optional[Dict[int, float]] = None
        if use_probability_weighting:
            score_distribution = _extract_probabilities_from_logprobs(response, discrete_score, score_range)
            if score_distribution:
                probability_source = "logprobs"
            elif sampling_fallback_n > 0:
                score_distribution = _sample_score_distribution(
                    client=client,
                    prompt=prompt,
                    model=model,
                    score_range=score_range,
                    n_samples=sampling_fallback_n,
                    sampling_temperature=sampling_fallback_temperature,
                )
                if score_distribution:
                    probability_source = "sampling"

        final_raw_score = float(discrete_score)
        if score_distribution:
            final_raw_score = _expected_score_from_distribution(score_distribution)

        discrete_normalized = (
            _normalize_score(float(discrete_score), score_range) if normalize_to_0_1 else float(discrete_score)
        )
        final_normalized = _normalize_score(final_raw_score, score_range) if normalize_to_0_1 else final_raw_score

        confidence, normalized_entropy = _distribution_confidence(score_distribution or {})
        weighted_metric_reason = f"Probability source: {probability_source}."
        confidence_reason = (
            f"Judge confidence={confidence:.3f}, normalized_entropy={normalized_entropy:.3f}, source={probability_source}."
        )

        metrics: Dict[str, MetricResult] = {
            "g_eval_discrete": MetricResult(
                score=discrete_normalized,
                reason=f"Discrete judge score={discrete_score} in range {score_range}.",
                is_score_valid=True,
                data={
                    "raw_score": discrete_score,
                    "score_range": list(score_range),
                },
            ),
            "g_eval_weighted": MetricResult(
                score=final_normalized,
                reason=weighted_metric_reason,
                is_score_valid=True,
                data={
                    "raw_score": final_raw_score,
                    "score_range": list(score_range),
                    "probability_source": probability_source,
                    "score_distribution": {str(k): float(v) for k, v in (score_distribution or {}).items()},
                },
            ),
            "g_eval_confidence": MetricResult(
                score=confidence,
                reason=confidence_reason,
                is_score_valid=True,
                data={
                    "normalized_entropy": normalized_entropy,
                    "probability_source": probability_source,
                },
            ),
        }

        return EvaluateResult(
            score=final_normalized,
            reason=judge_reason,
            metrics=metrics,
            is_score_valid=True,
        )
    except Exception as exc:
        return EvaluateResult(
            score=0.0,
            is_score_valid=False,
            reason=f"G-Eval judge call failed: {exc}",
            metrics={
                "g_eval_error": MetricResult(
                    score=0.0,
                    is_score_valid=False,
                    reason=f"G-Eval judge call failed: {exc}",
                )
            },
        )


@reward_function
def summeval_g_eval_reward(
    messages: Union[List[Message], List[Dict[str, Any]]],
    ground_truth: Optional[str] = None,
    dimension: str = "consistency",
    model: str = "gpt-4.1-mini",
    openai_api_key: Optional[str] = None,
    openai_base_url: Optional[str] = None,
    use_probability_weighting: bool = True,
    top_logprobs: int = 5,
    sampling_fallback_n: int = 20,
    sampling_fallback_temperature: float = 1.0,
    normalize_to_0_1: bool = True,
    **kwargs: Any,
) -> EvaluateResult:
    """G-Eval preset aligned with SummEval-style dimensions from the original paper."""
    dimension_key = dimension.lower().strip()
    if dimension_key not in SUMMEVAL_DIMENSIONS:
        valid = ", ".join(sorted(SUMMEVAL_DIMENSIONS))
        return EvaluateResult(
            score=0.0,
            is_score_valid=False,
            reason=f"Unknown SummEval dimension '{dimension}'. Valid values: {valid}.",
            metrics={
                "g_eval_error": MetricResult(
                    score=0.0,
                    is_score_valid=False,
                    reason=f"Unknown SummEval dimension '{dimension}'. Valid values: {valid}.",
                )
            },
        )

    cfg = SUMMEVAL_DIMENSIONS[dimension_key]
    return g_eval_reward(
        messages=messages,
        ground_truth=ground_truth,
        criteria=cfg["criteria"],
        evaluation_steps=cfg["steps"],
        score_range=cfg["score_range"],
        model=model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        use_probability_weighting=use_probability_weighting,
        top_logprobs=top_logprobs,
        sampling_fallback_n=sampling_fallback_n,
        sampling_fallback_temperature=sampling_fallback_temperature,
        normalize_to_0_1=normalize_to_0_1,
        **kwargs,
    )
