# Copyright (c) Microsoft. All rights reserved.

import pytest

from semantic_kernel.connectors.ai.voyage_ai import VoyageAIReranker, VoyageAITextEmbedding


@pytest.mark.parametrize(
    ("api_key", "endpoint", "expected"),
    [
        ("pa-key", None, "https://api.voyageai.com/v1"),
        ("al-key", None, "https://ai.mongodb.com/v1"),
        ("al-key", "https://custom.example/v1", "https://custom.example/v1"),
        ("pa-key", "https://custom.example/v1", "https://custom.example/v1"),
    ],
)
def test_host_is_chosen_by_key_prefix_and_explicit_endpoint_wins(api_key, endpoint, expected):
    service = VoyageAITextEmbedding(ai_model_id="voyage-4", api_key=api_key, endpoint=endpoint)

    assert service.aclient._params["base_url"] == expected


def test_injected_client_is_used():
    from unittest.mock import MagicMock

    client = MagicMock()
    service = VoyageAIReranker(ai_model_id="rerank-3", api_key="pa-key", client=client)

    assert service.aclient is client


@pytest.mark.asyncio
async def test_headers_on_the_wire():
    """The SDK identifies itself, Semantic Kernel is registered as wrapper, and the model is in a header."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from semantic_kernel.utils.telemetry.user_agent import version_info

    seen: dict = {}

    async def handler(request: web.Request) -> web.Response:
        seen["headers"] = dict(request.headers)
        seen["body"] = await request.json()
        return web.json_response({
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
            "model": "voyage-4",
            "usage": {"total_tokens": 1},
        })

    app = web.Application()
    app.router.add_post("/v1/embeddings", handler)
    async with TestServer(app) as server:
        service = VoyageAITextEmbedding(ai_model_id="voyage-4", api_key="pa-key", endpoint=str(server.make_url("/v1")))
        await service.generate_embeddings(["hello"])

    headers = {name.lower(): value for name, value in seen["headers"].items()}
    assert headers["user-agent"].startswith("voyageai-python/")
    assert headers["x-voyage-wrapper"] == f"semantic-kernel/{version_info}"
    assert headers["x-voyage-model"] == seen["body"]["model"] == "voyage-4"
