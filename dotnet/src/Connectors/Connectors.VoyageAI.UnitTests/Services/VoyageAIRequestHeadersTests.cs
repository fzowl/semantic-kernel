// Copyright (c) Microsoft. All rights reserved.

using System;
using System.Net;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using FluentAssertions;
using Xunit;

namespace Microsoft.SemanticKernel.Connectors.VoyageAI.UnitTests.Services;

/// <summary>
/// Tests of the HTTP headers sent with every Voyage AI request.
/// </summary>
public sealed class VoyageAIRequestHeadersTests : IDisposable
{
    private const string EmbeddingResponse = """{"data":[{"embedding":[0.1],"index":0}],"usage":{"total_tokens":1}}""";
    private const string ContextualizedResponse = """{"data":[{"data":[{"embedding":[0.1],"index":0}],"index":0}],"usage":{"total_tokens":1}}""";
    private const string RerankResponse = """{"data":[{"index":0,"relevance_score":0.5}],"usage":{"total_tokens":1}}""";

    private readonly CapturingHandler _handler = new();
    private readonly HttpClient _httpClient;

    public VoyageAIRequestHeadersTests()
    {
        this._httpClient = new HttpClient(this._handler);
    }

    [Fact]
    public async Task TextEmbeddingSendsModelAndWrapperHeadersAsync()
    {
        this._handler.Response = EmbeddingResponse;
        var service = new VoyageAITextEmbeddingGenerationService("voyage-4", "test-api-key", httpClient: this._httpClient);

        await service.GenerateEmbeddingsAsync(["text"]);

        this.AssertHeaders("voyage-4");
    }

    [Fact]
    public async Task ContextualizedEmbeddingSendsModelAndWrapperHeadersAsync()
    {
        this._handler.Response = ContextualizedResponse;
        var service = new VoyageAIContextualizedEmbeddingGenerationService("voyage-context-4", "test-api-key", httpClient: this._httpClient);

        await service.GenerateEmbeddingsAsync(["text"]);

        this.AssertHeaders("voyage-context-4");
    }

    [Fact]
    public async Task MultimodalEmbeddingSendsModelAndWrapperHeadersAsync()
    {
        this._handler.Response = EmbeddingResponse;
        var service = new VoyageAIMultimodalEmbeddingGenerationService("voyage-multimodal-3.5", "test-api-key", httpClient: this._httpClient);

        await service.GenerateEmbeddingsAsync(["text"]);

        this.AssertHeaders("voyage-multimodal-3.5");
    }

    [Fact]
    public async Task RerankingSendsModelAndWrapperHeadersAsync()
    {
        this._handler.Response = RerankResponse;
        var service = new VoyageAITextRerankingService("rerank-3", "test-api-key", httpClient: this._httpClient);

        await service.RerankAsync("query", ["document"]);

        this.AssertHeaders("rerank-3");
    }

    private void AssertHeaders(string expectedModel)
    {
        using var body = JsonDocument.Parse(this._handler.Body!);
        var modelInBody = body.RootElement.GetProperty("model").GetString();

        modelInBody.Should().Be(expectedModel);
        this._handler.Headers["X-Voyage-Model"].Should().Be(modelInBody);
        this._handler.Headers["X-Voyage-Wrapper"].Should().MatchRegex(@"^semantic-kernel/\d+(\.\d+)+$");
        // The integration keeps its own user agent and never claims to be the Voyage AI SDK.
        this._handler.Headers["User-Agent"].Should().Be("Semantic-Kernel");
    }

    public void Dispose()
    {
        this._httpClient.Dispose();
        this._handler.Dispose();
    }

    private sealed class CapturingHandler : HttpMessageHandler
    {
        public string Response { get; set; } = "{}";
        public string? Body { get; private set; }
        public System.Collections.Generic.Dictionary<string, string> Headers { get; } = new();

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            this.Body = await request.Content!.ReadAsStringAsync(cancellationToken);
            foreach (var header in request.Headers)
            {
                this.Headers[header.Key] = string.Join(",", header.Value);
            }

            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(this.Response) };
        }
    }
}
