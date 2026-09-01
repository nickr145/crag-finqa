import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests marked 'live' that call the real Anthropic API",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "live: calls the real Anthropic API (needs --run-live)"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="needs --run-live (calls the real Anthropic API)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
