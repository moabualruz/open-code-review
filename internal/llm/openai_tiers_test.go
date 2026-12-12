// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestOpenAITiersUseProviderCatalog(t *testing.T) {
	clearAllEnv(t)
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != "GET" || r.URL.Path != "/v1/models" || r.Header.Get("Authorization") != "Bearer fixture" || r.Header.Get("X-Project") != "test" {
			t.Error("unexpected catalog request")
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"object":"list","data":[
			{"id":"gpt-9.9-astra"},{"id":"gpt-9.10-astra"},{"id":"gpt-10-astra-preview"},
			{"id":"gpt-10-astra-2030-01-01"},{"id":"gpt-8-astra"},{"id":"gpt-12-sol"},
			{"id":"gpt-11.15-sol"},{"id":"gpt-10-terra"},{"id":"gpt-11-luna"}
		]}`)
	}))
	defer server.Close()
	for _, provider := range []string{"openai", "openai-responses"} {
		suffix := "/chat/completions"
		if provider == "openai-responses" {
			suffix = "/responses"
		}
		path, _ := writeResolverConfig(t, configFile{Provider: provider, Providers: map[string]providerEntryConfig{
			provider: {URL: server.URL + "/v1" + suffix, APIKey: "fixture", Model: "auto:frontier", ExtraHeaders: map[string]string{"X-Project": SessionKeyTemplateVar}},
		}})
		for choice, want := range map[string]string{"": "gpt-9.10-astra", "auto:premium": "gpt-12-sol", "auto:standard": "gpt-10-terra", "auto:economy": "gpt-11-luna", "explicit": "explicit"} {
			before := calls.Load()
			opts := ResolveOptions{Model: choice, Context: ContextWithSessionKey(context.Background(), "test")}
			if choice != "" {
				opts.Provider = provider
			}
			ep, err := ResolveEndpointWithOptions(path, opts)
			if err != nil || ep.Model != want {
				t.Fatalf("%s %q: got %q, %v", provider, choice, ep.Model, err)
			}
			if choice == "explicit" && calls.Load() != before {
				t.Error("explicit selection unexpectedly queried the catalog")
			}
			if (ep.ExtraBody["reasoning_effort"] == "none") != (provider == "openai" && choice == "auto:economy") {
				t.Error("unexpected Luna reasoning policy")
			}
		}
	}
}

func TestOpenAITierErrors(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/denied/models" {
			http.Error(w, "private response", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"data":[{"id":"gpt-11-luna"}]}`)
	}))
	defer server.Close()
	ep := ResolvedEndpoint{Provider: "openai", URL: server.URL + "/denied", Token: "fixture", Protocol: ProtocolOpenAIChatCompletions, Model: "auto:frontier"}
	if _, err := resolveOpenAITier(nil, ep, "astra"); err == nil || strings.Contains(err.Error(), "private response") {
		t.Fatal("missing or unredacted catalog error")
	}
	ep.URL = server.URL
	for _, body := range []map[string]any{
		{"model": "other"},
		{"service_tier": "ultrafast"},
		{"reasoning": map[string]any{"mode": "pro"}},
	} {
		ep.ExtraBody = body
		if _, err := resolveOpenAITier(nil, ep, "astra"); err == nil || strings.Contains(err.Error(), "catalog") {
			t.Fatal("expected option validation before discovery")
		}
	}
	ep.ExtraBody = nil
	if _, err := resolveOpenAITier(nil, ep, "astra"); err == nil {
		t.Fatal("cross-tier fallback accepted")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := resolveOpenAITier(ctx, ep, "astra"); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation: %v", err)
	}
	ep.ExtraBody = map[string]any{"reasoning_effort": "high"}
	if _, err := resolveOpenAITier(nil, ep, "luna"); err == nil {
		t.Fatal("overrode explicit reasoning effort")
	}
	ep.Protocol = ProtocolAnthropic
	if _, err := resolveOpenAITier(nil, ep, "luna"); err == nil {
		t.Fatal("accepted incompatible protocol")
	}
}
