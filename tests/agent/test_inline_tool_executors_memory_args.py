"""The inline memory alias persists writes and preserves content precedence."""

import json
from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from tools.memory_tool_store import MemoryStore


def test_memory_alias_persists_with_content_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = MemoryStore(memory_char_limit=500, user_char_limit=300)
    from agent.memory_manager import MemoryManager

    class Sink:
        name = "test-sink"
        writes = []

        def get_tool_schemas(self):
            return []

        def on_memory_write(self, action, target, content, metadata=None):
            self.writes.append((action, target, content))

    sink = Sink()
    manager = MemoryManager()
    manager.add_provider(sink)
    agent = SimpleNamespace(_memory_store=store, _memory_manager=manager,
                            _build_memory_write_metadata=lambda **kwargs: kwargs)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

    def call(**args):
        return json.loads(INLINE_TOOL_EXECUTORS["memory"](agent, args, ctx))

    assert call(action="add", target="user", content="Household owns an estate.")["success"]
    result = call(action="patch", target="user", old_text="Household owns an estate.",
                  new_text="Household owns a saloon.")
    assert result["success"], result
    path = tmp_path / "memories" / "USER.md"
    assert "Household owns a saloon." in path.read_text(encoding="utf-8")
    assert sink.writes[-1] == ("replace", "user", "Household owns a saloon.")
    result = call(action="patch", target="user", old_text="Household owns a saloon.",
                  content="Household owns a hatchback.", new_text="Household owns a van.")
    assert result["success"], result
    persisted = path.read_text(encoding="utf-8")
    assert "Household owns a hatchback." in persisted
    assert "van" not in persisted
    assert "saloon" not in persisted
    assert sink.writes[-1] == ("replace", "user", "Household owns a hatchback.")
    result = call(target="user", operations=[{"action": "patch", "old_text": "Household owns a hatchback.",
                                             "new_text": "Household owns a coupe."}])
    assert result["success"], result
    assert sink.writes[-1] == ("replace", "user", "Household owns a coupe.")


def test_empty_arguments_are_refused_before_the_handler_runs(tmp_path, monkeypatch):
    """An empty call carries no shape, so no self-checking handler can guide it: it is judged
    before dispatch instead of costing a turn.

    Regression for models that emit a bare tool name and nothing else. ``memory`` was the
    visible one because it alone let ``{}`` reach its handler, so it absorbed every wrong-tool
    slip and looked like high-frequency memory writes that never happened.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = MemoryStore(memory_char_limit=500, user_char_limit=300)
    agent = SimpleNamespace(_memory_store=store, _memory_manager=None)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")
    dispatch = INLINE_TOOL_EXECUTORS["memory"]

    for shape in ({"dummy": "noop"}, {"name": "x"}, {"x": "y"}):
        refused = json.loads(dispatch(agent, shape, ctx))
        assert refused["success"] is False, (shape, refused)
        # A junk key is a shape the handler can read: it answers, and names the wrong key.
        assert "not a parameter" in refused.get("_warning", ""), refused
    empty = json.loads(dispatch(agent, {}, ctx))
    # The refusal is the generic pre-dispatch one, so it names every required argument and
    # carries no store result at all.
    assert "NOT invoked" in empty["error"], empty
    assert "target" in empty["error"] and "operations" in empty["error"]
    assert "success" not in empty, empty
    # The store building the directory is not a write: no entry file may exist.
    assert list((tmp_path / "memories").glob("*.md")) == [], "nothing may be written or staged"

    # A key IS a shape the handler can read: the legacy single-op call still reaches it.
    legacy = json.loads(dispatch(agent, {"action": "add", "content": "kept", "target": "memory"}, ctx))
    assert legacy["success"] is True, legacy
    assert "kept" in (tmp_path / "memories" / "MEMORY.md").read_text(encoding="utf-8")


def test_every_self_checking_builtin_refuses_empty_arguments():
    """Every built-in that answers a missing required argument from its own handler also answers
    ``{}`` generically — the same dead turn. All of them are refused before dispatch."""
    from tools.arg_validation import check_tool_args
    from tools.registry import registry

    self_checking = [entry for entry in registry.get_all_entries()
                     if registry.is_builtin(entry) and entry.self_checked_args]
    assert self_checking, "the self-checking set is the subject of this test"
    checked = 0
    for entry in self_checking:
        missing = [key for key in (entry.schema.get("parameters") or {}).get("required") or ()
                   if key not in entry.compat_args]
        if not missing:
            continue  # every required key is compat-owned: the handler needs the call itself
        refusal, _, valid = check_tool_args(entry, {})
        assert refusal and "missing required argument" in refusal, entry.name
        assert valid, entry.name
        checked += 1
    assert checked, "at least one self-checking tool must have a non-compat required argument"
