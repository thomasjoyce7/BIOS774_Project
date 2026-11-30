import torch


def pytest_sessionstart(session):
    torch.set_num_threads(1)


import pytest


@pytest.fixture(autouse=True)
def no_live_credentials(monkeypatch):
    # Integration tests use mock or explicitly injected SDK stubs only.
    monkeypatch.setenv('OPENAI_API_KEY', '')
