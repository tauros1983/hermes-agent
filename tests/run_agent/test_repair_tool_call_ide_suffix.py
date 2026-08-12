"""Tool names carrying an IDE/client namespace suffix must still resolve.

Some clients (the Hermes IDE/ACP surface among them) present tools to the model
under a namespaced name -- ``todo`` becomes ``todo_ide``. The canonical registry
only ever contains the bare name, so every one of those calls was validated as
"tool does not exist".

That failure mode was not merely noisy, it was turn-ending: three invalid names
in a turn trips the strike budget in agent/conversation_loop.py and the run
aborts with "Model generated invalid tool call". Worse, it looked *intermittent*
-- ``terminal_ide`` happened to land within difflib's 0.7 cutoff and got
repaired by luck, while the short ``todo_ide`` did not, so identical mistakes
produced different outcomes.

The repair path already normalizes casing, separators, CamelCase and a trailing
``_tool``. These tests pin the namespace-suffix case to the same contract.
"""

import pytest

from agent.agent_runtime_helpers import repair_tool_call


class _Agent:
    """Minimal stand-in: repair_tool_call only reads valid_tool_names."""

    def __init__(self, names):
        self.valid_tool_names = set(names)


# Deliberately includes short names (todo, patch, memory). Length is the whole
# point: fuzzy matching rescues long names by accident and abandons short ones,
# which is what made the bug look random.
CANONICAL = {
    "todo",
    "patch",
    "memory",
    "terminal",
    "read_file",
    "write_file",
    "search_files",
    "skill_view",
    "vision_analyze",
}


@pytest.mark.parametrize("bare", sorted(CANONICAL))
def test_single_ide_suffix_resolves_to_bare_tool(bare):
    agent = _Agent(CANONICAL)
    assert repair_tool_call(agent, f"{bare}_ide") == bare


@pytest.mark.parametrize("bare", sorted(CANONICAL))
def test_repeated_ide_suffix_resolves(bare):
    """A doubled suffix is a real emission, not a hypothetical.

    Once the model sees ``x_ide`` in its own transcript it will sometimes append
    the namespace again, producing ``x_ide_ide``.
    """
    agent = _Agent(CANONICAL)
    assert repair_tool_call(agent, f"{bare}_ide_ide") == bare


def test_short_names_are_not_left_to_fuzzy_matching():
    """The specific regression: todo_ide returned None while terminal_ide worked.

    Asserting both in one test keeps the asymmetry visible -- a future change
    that reintroduces a length-sensitive path fails here.
    """
    agent = _Agent(CANONICAL)
    assert repair_tool_call(agent, "todo_ide") == "todo"
    assert repair_tool_call(agent, "terminal_ide") == "terminal"


def test_suffix_stripping_composes_with_existing_normalisation():
    agent = _Agent(CANONICAL)
    assert repair_tool_call(agent, "ReadFile_ide") == "read_file"
    assert repair_tool_call(agent, "read-file-ide") == "read_file"
    assert repair_tool_call(agent, "TodoTool_ide") == "todo"


def test_a_genuine_ide_tool_is_never_shadowed():
    """If a tool really is named ``*_ide``, the exact name still wins.

    Stripping must be a fallback, never a rewrite of a valid call.
    """
    agent = _Agent(CANONICAL | {"configure_ide"})
    assert repair_tool_call(agent, "configure_ide") == "configure_ide"


def test_unknown_tools_still_fail():
    """The repair path must not start inventing tools.

    Without this, a permissive strip could map any nonsense ending in _ide onto
    a real tool and turn a clear error into a silent wrong action.
    """
    agent = _Agent(CANONICAL)
    assert repair_tool_call(agent, "definitely_not_a_tool_ide") is None
    assert repair_tool_call(agent, "_ide") is None
    assert repair_tool_call(agent, "") is None
