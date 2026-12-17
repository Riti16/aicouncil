"""The Claude Code provider: one ``claude -p`` call per request, on the user's subscription."""

from __future__ import annotations

import json
import subprocess

import pytest
from pydantic import BaseModel

from ai_council.llm import ClaudeCodeLLM, CouncilLLMError, create_llm
from ai_council.llm.claude_code import clean_env


class Pick(BaseModel):
    choice: str
    score: int


def reply(**extra) -> str:
    body = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "",
        "session_id": "sess-1",
        "usage": {"input_tokens": 120, "cache_creation_input_tokens": 30, "cache_read_input_tokens": 400, "output_tokens": 55},
        "modelUsage": {"claude-sonnet-5-5": {}},
    }
    body.update(extra)
    return json.dumps(body)


class FakeCLI:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = ""):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls: list[dict] = []

    def __call__(self, args, stdin, env, cwd, timeout):
        self.calls.append({"args": list(args), "stdin": stdin, "env": env, "cwd": cwd})
        return subprocess.CompletedProcess(args, self.returncode, self.stdout, self.stderr)


def ask(llm: ClaudeCodeLLM, effort: str = "medium"):
    return llm.generate(system="You are the Skeptic.", prompt="Should we?", schema=Pick, effort=effort, node="opening_statement", agent_id="skeptic")


def test_a_structured_reply_becomes_the_output_and_a_call_record():
    cli = FakeCLI(reply(structured_output={"choice": "wait", "score": 3}))
    result = ask(ClaudeCodeLLM(runner=cli))
    assert result.output == Pick(choice="wait", score=3)
    call = result.call
    assert (call.model, call.agent_id, call.node) == ("claude-sonnet-5-5", "skeptic", "opening_statement")
    assert (call.input_tokens, call.cache_read_input_tokens, call.output_tokens) == (150, 400, 55)
    assert call.cost_usd == 0.0


def test_the_command_has_no_tools_settings_or_mcp_and_a_strict_schema():
    cli = FakeCLI(reply(structured_output={"choice": "go", "score": 1}))
    ask(ClaudeCodeLLM("sonnet", binary="claude", runner=cli), effort="high")
    sent = cli.calls[0]
    args = sent["args"]
    flag = lambda name: args[args.index(name) + 1]
    assert args[:2] == ["claude", "-p"]
    assert flag("--model") == "sonnet"
    assert flag("--tools") == "" and flag("--setting-sources") == ""
    assert "--strict-mcp-config" in args and "--no-session-persistence" in args
    assert flag("--system-prompt") == "You are the Skeptic."
    assert flag("--effort") == "high"
    schema = json.loads(flag("--json-schema"))
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"choice", "score"}
    assert sent["stdin"] == "Should we?"


def test_the_child_cli_uses_its_own_login_not_a_parent_session_or_api_key():
    env = clean_env({"HOME": "/h", "PATH": "/bin", "CLAUDECODE": "1", "CLAUDE_CODE_ENTRYPOINT": "x", "ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "u"})
    assert env == {"HOME": "/h", "PATH": "/bin"}


def test_json_in_the_text_is_used_when_there_is_no_structured_output():
    cli = FakeCLI(reply(result='Here you go: {"choice": "go", "score": 2}'))
    assert ask(ClaudeCodeLLM(runner=cli)).output == Pick(choice="go", score=2)


def test_a_reply_that_does_not_fit_the_schema_is_an_error():
    cli = FakeCLI(reply(structured_output={"choice": "go"}))
    with pytest.raises(CouncilLLMError, match="did not match Pick"):
        ask(ClaudeCodeLLM(runner=cli))


@pytest.mark.parametrize(
    "stdout, returncode, quota",
    [
        (json.dumps({"is_error": True, "result": "Not logged in · Please run /login"}), 1, True),
        (json.dumps({"is_error": True, "result": "Claude AI usage limit reached|1797400000"}), 1, True),
        (json.dumps({"is_error": True, "result": "API Error: 529 overloaded"}), 1, False),
        ("", 1, False),
    ],
)
def test_failures_say_whether_waiting_will_help(stdout, returncode, quota):
    cli = FakeCLI(stdout, returncode, stderr="boom")
    with pytest.raises(CouncilLLMError) as e:
        ask(ClaudeCodeLLM(runner=cli))
    assert e.value.quota_exhausted is quota


def test_a_missing_cli_or_a_hang_is_an_error():
    def missing(*a):
        raise FileNotFoundError("claude")

    def hang(args, *a):
        raise subprocess.TimeoutExpired(args, 1)

    with pytest.raises(CouncilLLMError, match="not found"):
        ask(ClaudeCodeLLM(runner=missing))
    with pytest.raises(CouncilLLMError, match="did not finish"):
        ask(ClaudeCodeLLM(runner=hang))


def test_create_llm_offers_it_by_name_only():
    llm = create_llm("claude-code")
    assert isinstance(llm, ClaudeCodeLLM) and llm.model == "claude-sonnet-5-5"


class SequenceCLI(FakeCLI):
    def __init__(self, *stdouts: str):
        super().__init__("")
        self.queue = list(stdouts)

    def __call__(self, args, stdin, env, cwd, timeout):
        self.stdout = self.queue.pop(0)
        self.returncode = 1 if '"is_error": true' in self.stdout else 0
        return super().__call__(args, stdin, env, cwd, timeout)


GAVE_UP = reply(subtype="error_max_structured_output_retries", is_error=True, result="")


def test_when_claude_keeps_submitting_empty_replies_it_is_asked_once_for_plain_json():
    cli = SequenceCLI(GAVE_UP, reply(result='{"choice": "go", "score": 4}'))
    result = ask(ClaudeCodeLLM(binary="claude", runner=cli))
    assert result.output == Pick(choice="go", score=4)
    first, second = cli.calls
    assert "--json-schema" in first["args"] and "--json-schema" not in second["args"]
    assert second["stdin"].startswith("Should we?") and '"score"' in second["stdin"]
    assert result.call.output_tokens == 110  # both attempts are counted


def test_a_second_give_up_is_an_error():
    cli = SequenceCLI(GAVE_UP, GAVE_UP)
    with pytest.raises(CouncilLLMError, match="error_max_structured_output_retries"):
        ask(ClaudeCodeLLM(runner=cli))
