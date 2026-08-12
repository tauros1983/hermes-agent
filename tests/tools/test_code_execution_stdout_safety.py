"""Regression test: concurrent sandbox tool dispatch must not corrupt sys.stdout.

``execute_code`` dispatches each inner tool call through ``handle_function_call``
while silencing stdout/stderr so the handlers' status prints don't leak into the
CLI spinner.  The original implementation did this by reassigning the
*process-global* ``sys.stdout``:

    _real_stdout = sys.stdout          # save
    sys.stdout = devnull               # silence
    ...
    sys.stdout = _real_stdout          # restore
    devnull.close()

That is not safe when two dispatches overlap (sandbox RPC runs on its own
thread, and a session can have more than one in flight).  The interleaving:

    A: saves REAL,      sets devnull_A
    B: saves devnull_A, sets devnull_B     <-- B captures A's devnull as "real"
    A: restores REAL,   closes devnull_A
    B: restores devnull_A  <-- CLOSED FILE is now sys.stdout, permanently

leaves ``sys.stdout`` pointing at a closed file for the rest of the process.
Every later bare ``print()`` in the agent loop then raises
``ValueError: I/O operation on closed file`` — observed as ~200 consecutive
failed API calls, each dying at the ``Auto-repaired tool name`` print in
``agent/conversation_loop.py``.

The fix is the module already written for this exact bug class:
``agent.thread_scoped_output.thread_scoped_silence`` (issue #55769 / #55925),
which routes writes per-thread and never reassigns the global stream.

These tests assert the *invariant* (stdout stays usable, silencing still works),
not the implementation, so they keep protecting the behaviour if the internals
change again.
"""

import io
import sys
import threading

from agent.thread_scoped_output import thread_scoped_silence


def _silence_like_sandbox(barrier, errors):
    """Mimic one sandbox tool dispatch using the thread-scoped helper."""
    try:
        with thread_scoped_silence():
            # Both threads are inside the silenced region simultaneously —
            # this is the exact overlap the old save/restore dance mishandled.
            barrier.wait(timeout=5)
            print("suppressed-inner-output")
    except Exception as exc:  # pragma: no cover - surfaced via `errors`
        errors.append(exc)


def test_overlapping_silenced_dispatches_leave_stdout_usable():
    """Two concurrent silenced regions must not leave stdout closed.

    This is the regression: with the old global save/restore, the second
    thread's `finally` restored the first thread's already-closed devnull.
    """
    real_out = io.StringIO()
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = real_out
    barrier = threading.Barrier(2)
    errors: list[Exception] = []
    try:
        threads = [
            threading.Thread(target=_silence_like_sandbox, args=(barrier, errors))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive(), "silenced dispatch thread hung"

        assert not errors, f"silenced dispatch raised: {errors}"

        # The actual regression assertion: stdout must still accept writes.
        # Against a closed file this raises ValueError.
        print("after-dispatch")
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    written = real_out.getvalue()
    assert "after-dispatch" in written, (
        "stdout stopped reaching the real stream after concurrent silencing"
    )
    # And silencing must still actually silence — otherwise a 'fix' that
    # simply removed the suppression would pass the assertion above.
    assert "suppressed-inner-output" not in written


def test_sandbox_dispatch_sites_do_not_reassign_global_stdout():
    """The two dispatch sites must not hand-roll global stdout swapping.

    Asserted against source because the failure mode is a *process-global*
    side effect that a unit-level mock of the dispatch would not reproduce.
    """
    from pathlib import Path

    module_path = (
        Path(__file__).resolve().parents[2] / "tools" / "code_execution_tool.py"
    )
    assert module_path.is_file(), f"source not found at {module_path}"
    src = module_path.read_text(encoding="utf-8")

    # Guard against the test silently passing on a renamed/moved file.
    assert "handle_function_call(" in src, "dispatch site not found in source"

    assert "sys.stdout = devnull" not in src, (
        "code_execution_tool reassigns the process-global sys.stdout; "
        "use agent.thread_scoped_output.thread_scoped_silence instead"
    )
    assert "sys.stderr = devnull" not in src
    assert "thread_scoped_silence" in src, (
        "dispatch sites should silence via thread_scoped_silence"
    )
