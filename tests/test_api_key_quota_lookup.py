# Copyright (C) 2026 Sugar Labs, Inc.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""Tests that endpoints report quota for the authenticated API key."""

from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
from fastapi import FastAPI

from app.routes import api


class FakeProvider:
    def get_model_name(self):
        return "fake-model"


class FakeAgent:
    def __init__(self, on_call=None):
        self._provider = FakeProvider()
        self._on_call = on_call

    @asynccontextmanager
    async def use_provider(self):
        yield self._provider

    async def run(self, question, params=None, provider=None):
        if self._on_call is not None:
            self._on_call()
        return "rag answer"

    async def generate(self, prompt, params=None, provider=None):
        if self._on_call is not None:
            self._on_call()
        return "llm answer"

    async def run_with_custom_prompt(
        self, question, custom_prompt, params=None, provider=None
    ):
        if self._on_call is not None:
            self._on_call()
        return "prompted answer"

    async def run_chat_completion(self, messages, params=None, provider=None):
        if self._on_call is not None:
            self._on_call()
        return "chat answer"

    async def debug(self, code, context, params=None, provider=None):
        if self._on_call is not None:
            self._on_call()
        return "debug answer"


@pytest.fixture
def client_factory(monkeypatch):
    today = datetime.now().date()
    monkeypatch.setattr(
        api.settings,
        "API_KEYS",
        {
            "key-first": {"name": "Teacher", "can_change_model": False},
            "key-second": {"name": "Teacher", "can_change_model": False},
        },
    )
    monkeypatch.setattr(api.settings, "MAX_DAILY_REQUESTS", 10)
    monkeypatch.setattr(
        api,
        "user_quotas",
        {
            "key-first": {"count": 7, "date": today},
            "key-second": {"count": 1, "date": today},
        },
    )

    def make_client(on_call=None):
        monkeypatch.setattr(api, "agent", FakeAgent(on_call=on_call))
        app = FastAPI()
        app.include_router(api.router)
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        )

    return make_client


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/ask", {"params": {"question": "hi"}}),
        ("POST", "/ask-llm", {"params": {"question": "hi"}}),
        (
            "POST",
            "/ask-llm-prompted",
            {"json": {"question": "hi", "custom_prompt": "be concise"}},
        ),
        (
            "POST",
            "/ask-llm-prompted",
            {"json": {"chat": True, "messages": [{"role": "user", "content": "hi"}]}},
        ),
        ("POST", "/debug", {"params": {"code": "x = 1", "context": False}}),
    ],
)
async def test_duplicate_display_name_reports_callers_own_quota(
    client_factory, method, path, kwargs
):
    async with client_factory() as client:
        response = await client.request(
            method, path, headers={"X-API-Key": "key-second"}, **kwargs
        )

    assert response.status_code == 200
    # key-second started at count=1 and check_quota increments it to 2 -> 8 remaining.
    assert response.json()["quota"] == {"remaining": 8, "total": 10}


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("POST", "/ask", {"params": {"question": "hi"}}),
        ("POST", "/ask-llm", {"params": {"question": "hi"}}),
        (
            "POST",
            "/ask-llm-prompted",
            {"json": {"question": "hi", "custom_prompt": "be concise"}},
        ),
        (
            "POST",
            "/ask-llm-prompted",
            {"json": {"chat": True, "messages": [{"role": "user", "content": "hi"}]}},
        ),
        ("POST", "/debug", {"params": {"code": "x = 1", "context": False}}),
    ],
)
async def test_key_revoked_during_generation_does_not_500(
    client_factory, method, path, kwargs
):
    def revoke_key():
        api.settings.API_KEYS.pop("key-first", None)
        api.settings.API_KEYS.pop("key-second", None)

    async with client_factory(on_call=revoke_key) as client:
        response = await client.request(
            method, path, headers={"X-API-Key": "key-second"}, **kwargs
        )

    assert response.status_code == 200
    assert response.json()["quota"] == {"remaining": 8, "total": 10}
