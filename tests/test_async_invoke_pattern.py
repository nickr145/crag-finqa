import asyncio

import pytest


def _sync_fn_using_asyncio_run():
    """Mirrors evaluate_node: a sync function whose body calls asyncio.run()."""

    async def inner():
        return 42

    coro = inner()
    try:
        return asyncio.run(coro)
    except RuntimeError:
        # asyncio.run() raises before ever scheduling coro when a loop is
        # already running; close it explicitly so it doesn't leak a
        # "coroutine was never awaited" warning out of this test.
        coro.close()
        raise


def test_calling_asyncio_run_directly_inside_running_loop_fails():
    # Documents the bug app.py used to hit: evaluate_node's asyncio.run()
    # blows up once it's invoked from code already running inside an
    # event loop, exactly what an async FastAPI handler does.
    async def outer():
        return _sync_fn_using_asyncio_run()

    with pytest.raises(RuntimeError):
        asyncio.run(outer())


def test_asyncio_to_thread_avoids_nested_run_error():
    # Regression: app.py's handle_query now runs the sync graph via
    # asyncio.to_thread(), which sidesteps the nested asyncio.run() error
    # above because the thread has no event loop of its own.
    async def outer():
        return await asyncio.to_thread(_sync_fn_using_asyncio_run)

    result = asyncio.run(outer())
    assert result == 42
