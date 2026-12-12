from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src import agent
from src.agent import SYSTEM_PROMPT, make_finalize, run_agent
from src.config import Settings
from src.tools import detect_pii

PROMPT = "My phone number is 415-555-0123 and my email is jane@company.org."


def test_finalize_vetoes_candidates_with_justification():
    phone = next(c for c in detect_pii(PROMPT) if c.entity_type == "PHONE_NUMBER")
    email = next(c for c in detect_pii(PROMPT) if c.entity_type == "EMAIL_ADDRESS")
    holder: dict = {}  # empty when make_finalize captures it
    finalize = make_finalize(holder)
    holder["prompt"] = PROMPT  # run_agent seeds this before invoking the agent

    returned = finalize([phone.id], justification="known work line")

    # shapes only apply_anonymization can produce
    assert holder["result"]["report"] == [
        {
            "id": phone.id,
            "type": "PHONE_NUMBER",
            "start": phone.start,
            "end": phone.end,
            "action": "kept",
            "justification": "known work line",
        },
        {
            "id": email.id,
            "type": "EMAIL_ADDRESS",
            "start": email.start,
            "end": email.end,
            "action": "masked",
        },
    ]
    assert holder["result"]["mapping"] == {"[EMAIL_1]": "jane@company.org"}
    assert "415-555-0123" in holder["result"]["sanitized"]  # vetoed: kept verbatim
    assert "jane@company.org" not in holder["result"]["sanitized"]
    # the sanitized text is returned so the agent can see the outcome
    assert returned == holder["result"]["sanitized"]


def test_finalize_without_justification_masks_everything():
    holder = {"prompt": PROMPT}
    phone_id = next(c.id for c in detect_pii(PROMPT) if c.entity_type == "PHONE_NUMBER")

    # a veto with no justification is ignored: failure toward MORE masking
    make_finalize(holder)([phone_id])

    result = holder["result"]
    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert all(entry["action"] == "masked" for entry in result["report"])


def test_finalize_masks_everything_when_no_id_is_valid():
    holder = {"prompt": PROMPT}  # 2 candidates detected

    make_finalize(holder)([999])  # hallucinated id → mask-all fallback, no raise

    result = holder["result"]
    assert "415-555-0123" not in result["sanitized"]
    assert "jane@company.org" not in result["sanitized"]
    assert len(result["report"]) == 2


def test_finalize_ignores_invalid_excluded_ids_without_killing_the_veto():
    holder = {"prompt": PROMPT}
    phone_id = next(c.id for c in detect_pii(PROMPT) if c.entity_type == "PHONE_NUMBER")

    make_finalize(holder)([phone_id, 999], justification="known work line")

    result = holder["result"]
    assert "415-555-0123" in result["sanitized"]  # valid veto survives the bad id
    assert "jane@company.org" not in result["sanitized"]
    assert len(result["report"]) == 2


def test_second_finalize_redoes_a_complete_anonymization_of_the_original():
    holder = {"prompt": PROMPT}
    finalize = make_finalize(holder)
    phone_id = next(c.id for c in detect_pii(PROMPT) if c.entity_type == "PHONE_NUMBER")
    finalize([phone_id], justification="known work line")  # round 1: veto the phone

    # round 2: the veto is withdrawn → everything gets masked
    finalize()

    result = holder["result"]
    # complete anonymization of the ORIGINAL prompt, single numbering
    assert result["sanitized"] == (
        "My phone number is [PHONE_NUMBER_1] and my email is [EMAIL_1]."
    )
    # mapping complete: round-1 entries are not lost
    assert result["mapping"] == {
        "[PHONE_NUMBER_1]": "415-555-0123",
        "[EMAIL_1]": "jane@company.org",
    }
    assert len(result["report"]) == 2
    # no placeholder collisions: each placeholder appears exactly once
    for placeholder in result["mapping"]:
        assert result["sanitized"].count(placeholder) == 1


def test_system_prompt_instructs_veto_not_selection():
    prompt = SYSTEM_PROMPT.lower()
    assert "veto" in prompt
    assert "justification" in prompt
    # the LLM health-check is gone: a deterministic sweep replaces it
    assert "health-check" not in prompt


def test_finalize_never_raises_on_a_holder_without_prompt():
    holder: dict = {}  # M1: the closure must not KeyError on a missing key

    make_finalize(holder)([])

    assert holder["result"] == {"sanitized": "", "report": [], "mapping": {}}


def test_run_agent_executes_finalize_through_the_real_graph(monkeypatch):
    # No LLM: a scripted model asks for finalize once, then stops when it
    # sees the tool message — everything else (tool schema conversion, graph
    # execution, the closure) runs for real.
    class ScriptedModel(BaseChatModel):
        seen: list = []
        bound: list = []

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            self.bound = list(tools)
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.seen = list(messages)
            if any(message.type == "tool" for message in messages):
                message = AIMessage(content="done")
            else:
                tool_call = {
                    "name": "finalize",
                    "args": {"excluded_ids": [1], "justification": "scripted veto"},
                    "id": "call_1",
                    "type": "tool_call",
                }
                message = AIMessage(content="", tool_calls=[tool_call])
            return ChatResult(generations=[ChatGeneration(message=message)])

    settings = Settings.from_env()
    holder: dict = {}
    model = ScriptedModel()
    captured = {}

    def fake_init_chat_model(*args, **kwargs):
        captured["model_args"] = (args, kwargs)
        return model

    monkeypatch.setattr(agent, "init_chat_model", fake_init_chat_model)

    run_agent(PROMPT, settings, holder)

    args, kwargs = captured["model_args"]
    assert args == (settings.model,)
    assert kwargs["model_provider"] == "openai"
    assert kwargs["base_url"] == settings.base_url
    assert kwargs["api_key"] == settings.api_key
    assert kwargs["use_responses_api"] is False  # local endpoint: chat completions only
    # the real graph bound both tools (langchain wraps callables as StructuredTool)
    bound_names = {getattr(tool, "name", "") for tool in model.bound}
    assert {"detect_pii", "finalize"} <= bound_names
    # the model saw both prompts, and finalize wrote the holder
    contents = [str(message.content) for message in model.seen]
    assert any(SYSTEM_PROMPT in content for content in contents)
    assert any(PROMPT in content for content in contents)
    assert holder["prompt"] == PROMPT
    # scripted veto of id 1 (the phone): kept verbatim, email masked
    assert "415-555-0123" in holder["result"]["sanitized"]
    assert "jane@company.org" not in holder["result"]["sanitized"]


def test_agent_never_binds_the_task_tool():
    # No subagent spawning: the agent must only expose detect_pii, finalize
    # and the (denied) filesystem tools. Built with a real ChatOpenAI so the
    # openai-provider harness profile resolves; never invoked, so no network.
    model = init_chat_model(
        "llama3.1",
        model_provider="openai",
        base_url="http://localhost:9/v1",
        api_key="local",
        use_responses_api=False,
    )
    built = agent._build_agent(model, make_finalize({}))

    names = set(built.nodes["tools"].bound.tools_by_name)
    assert "task" not in names
    assert {"detect_pii", "finalize"} <= names


def test_run_agent_bounds_recursion_limit(monkeypatch):
    # deepagents hard-codes recursion_limit=9999 (a looping model hangs for
    # hours); run_agent must cap it, and with_config must merge — not replace —
    # deepagents' own config metadata.
    class FakeModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

    captured: dict = {}
    real_create_deep_agent = agent.create_deep_agent

    def spy_create_deep_agent(*args, **kwargs):
        built = real_create_deep_agent(*args, **kwargs)

        class Capture:
            def with_config(self, config):
                captured["merged"] = built.with_config(config)
                return captured["merged"]

            def invoke(self, messages):  # pre-fix path: no bounding at all
                captured["unbounded"] = True

        return Capture()

    monkeypatch.setattr(agent, "init_chat_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(agent, "create_deep_agent", spy_create_deep_agent)

    run_agent(PROMPT, Settings.from_env(), {})

    assert "unbounded" not in captured  # run_agent must go through with_config
    config = captured["merged"].config
    assert config["recursion_limit"] == 30
    # deepagents' metadata survived the merge
    assert config["metadata"]["ls_integration"] == "deepagents"


def test_run_agent_denies_filesystem_access(monkeypatch):
    # Scripted model tries to write a file; the deny-all permission rule must
    # turn it into a permission-denied tool result, inside the real graph.
    class ScriptedModel(BaseChatModel):
        seen: list = []

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.seen = list(messages)
            if any(message.type == "tool" for message in messages):
                message = AIMessage(content="done")
            else:
                tool_call = {
                    "name": "write_file",
                    "args": {"file_path": "/tmp/opencode/pwned.txt", "content": "x"},
                    "id": "call_1",
                    "type": "tool_call",
                }
                message = AIMessage(content="", tool_calls=[tool_call])
            return ChatResult(generations=[ChatGeneration(message=message)])

    model = ScriptedModel()
    monkeypatch.setattr(agent, "init_chat_model", lambda *a, **k: model)

    target = Path("/tmp/opencode/pwned.txt")
    target.unlink(missing_ok=True)
    run_agent(PROMPT, Settings.from_env(), {})

    tool_messages = [str(m.content) for m in model.seen if m.type == "tool"]
    assert any("permission denied" in content for content in tool_messages)
    # the untrusted prompt never reached the host filesystem
    assert not target.exists()
