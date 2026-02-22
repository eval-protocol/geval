from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from geval.reward import g_eval_reward, summeval_g_eval_reward


def _make_response(content: str, token_logprobs=None, extra_choices=None):
    choice = SimpleNamespace(
        message=SimpleNamespace(content=content),
        logprobs=SimpleNamespace(content=token_logprobs) if token_logprobs is not None else None,
    )
    choices = [choice]
    if extra_choices:
        choices.extend(extra_choices)
    return SimpleNamespace(choices=choices)


def _make_choice_with_score(score: int):
    return SimpleNamespace(
        message=SimpleNamespace(content=f'{{"score": {score}, "reason": "sample"}}'),
        logprobs=None,
    )


def test_geval_uses_logprob_weighted_score():
    with patch("geval.reward.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        token_logprobs = [
            SimpleNamespace(
                token="4",
                logprob=-0.1,
                top_logprobs=[
                    SimpleNamespace(token="4", logprob=-0.1),
                    SimpleNamespace(token="5", logprob=-0.2),
                    SimpleNamespace(token="3", logprob=-1.0),
                ],
            )
        ]
        mock_client.chat.completions.create.return_value = _make_response(
            '{"score": 4, "reason": "Strong answer."}', token_logprobs=token_logprobs
        )

        result = g_eval_reward(
            messages=[
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris is the capital of France."},
            ],
            ground_truth="Paris",
            openai_api_key="test-key",
            model="gpt-4.1-mini",
        )

        assert result.is_score_valid is True
        assert "g_eval_weighted" in result.metrics
        assert result.metrics["g_eval_weighted"].data["probability_source"] == "logprobs"
        assert result.score > 0.0


def test_geval_sampling_fallback_when_logprobs_unavailable():
    with patch("geval.reward.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        # 1) first call with logprobs enabled fails
        # 2) retry without logprobs succeeds (discrete score)
        # 3) sampling fallback call returns four sampled scores
        mock_client.chat.completions.create.side_effect = [
            Exception("logprobs unsupported"),
            _make_response('{"score": 4, "reason": "Good"}', token_logprobs=None),
            _make_response(
                '{"score": 4, "reason": "unused"}',
                token_logprobs=None,
                extra_choices=[
                    _make_choice_with_score(5),
                    _make_choice_with_score(5),
                    _make_choice_with_score(4),
                    _make_choice_with_score(3),
                ],
            ),
        ]

        result = g_eval_reward(
            messages=[
                {"role": "user", "content": "Rate this summary."},
                {"role": "assistant", "content": "The summary is concise and factual."},
            ],
            openai_api_key="test-key",
            model="gpt-4.1-mini",
            sampling_fallback_n=4,
        )

        assert result.is_score_valid is True
        assert result.metrics["g_eval_weighted"].data["probability_source"] == "sampling"
        assert result.score >= result.metrics["g_eval_discrete"].score


def test_summeval_geval_reward_rejects_unknown_dimension():
    result = summeval_g_eval_reward(
        messages=[
            {"role": "user", "content": "Input"},
            {"role": "assistant", "content": "Output"},
        ],
        dimension="not-a-real-dimension",
    )

    assert result.is_score_valid is False
    assert "Unknown SummEval dimension" in (result.reason or "")

