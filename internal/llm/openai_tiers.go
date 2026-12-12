// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 alibaba/open-code-review Contributors

package llm

import (
	"context"
	"fmt"
	"go/version"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

var openAITiers = []struct{ choice, family string }{
	{"auto:frontier", "astra"},
	{"auto:premium", "sol"},
	{"auto:standard", "terra"},
	{"auto:economy", "luna"},
}

func openAITierChoices() []string {
	choices := make([]string, len(openAITiers))
	for i, tier := range openAITiers {
		choices[i] = tier.choice
	}
	return choices
}

func openAITierFamily(choice string) string {
	for _, tier := range openAITiers {
		if choice == tier.choice {
			return tier.family
		}
	}
	return ""
}

// Only stable family aliases participate. Snapshots, previews and fine-tunes
// must stay explicit selections even when the provider lists them first.
var openAIStableModel = regexp.MustCompile(`^gpt-([1-9][0-9]*(?:\.(?:0|[1-9][0-9]*)){0,2})-([a-z]+)$`)

func newestOpenAIModel(slugs []string, family, protocol string) (string, error) {
	var best, bestVersion string
	for _, slug := range slugs {
		parts := openAIStableModel.FindStringSubmatch(slug)
		if parts == nil || parts[2] != family {
			continue
		}
		// GPT-5.6 tool calls require Responses (issue #559).
		if protocol == ProtocolOpenAIChatCompletions && (parts[1] == "5.6" || strings.HasPrefix(parts[1], "5.6.")) {
			continue
		}
		v := "go" + parts[1]
		if best == "" || version.Compare(v, bestVersion) > 0 {
			best, bestVersion = slug, v
		}
	}
	if best == "" {
		return "", fmt.Errorf("no compatible %s model in the provider catalog for %s", family, protocol)
	}
	return best, nil
}

func validateOpenAITierBody(family string, body map[string]any) error {
	if _, present := body["model"]; present {
		return fmt.Errorf("choose either a model tier or extra_body.model")
	}
	if family == "astra" {
		reasoning, _ := body["reasoning"].(map[string]any)
		if reasoning["mode"] == "pro" || body["reasoning.mode"] == "pro" || body["service_tier"] == "ultrafast" {
			return fmt.Errorf("the frontier tier does not support Pro or Ultrafast mode")
		}
	}
	return nil
}

func resolveOpenAITier(ctx context.Context, ep ResolvedEndpoint, family string) (ResolvedEndpoint, error) {
	if err := validateOpenAITierBody(family, ep.ExtraBody); err != nil {
		return ResolvedEndpoint{}, err
	}
	if ep.Protocol != ProtocolOpenAIChatCompletions && ep.Protocol != ProtocolOpenAIResponses {
		return ResolvedEndpoint{}, fmt.Errorf("OpenAI model tiers do not support protocol %q", ep.Protocol)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	timeout := 30 * time.Second
	if ep.Timeout > 0 {
		timeout = min(timeout, ep.Timeout)
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	base := strings.TrimRight(ep.URL, "/")
	base = strings.TrimSuffix(strings.TrimSuffix(base, "/chat/completions"), "/responses")
	client := httpClientWithHeaderTimeout(timeout)
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	opts := []option.RequestOption{
		option.WithAPIKey(ep.Token), option.WithBaseURL(base),
		option.WithHTTPClient(client), option.WithMaxRetries(0),
	}
	key := SessionKeyFromContext(ctx)
	if key == "" {
		key = NewSessionKey()
	}
	for k, v := range expandSessionKeyInHeaders(ep.ExtraHeaders, key) {
		opts = append(opts, option.WithHeader(k, v))
	}
	sdk := openai.NewClient(opts...)
	page, err := sdk.Models.List(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return ResolvedEndpoint{}, ctx.Err()
		}
		// A provider error may echo request credentials or a private URL.
		return ResolvedEndpoint{}, fmt.Errorf("could not list models for %s to resolve %s", ep.Provider, ep.Model)
	}
	slugs := make([]string, 0, len(page.Data))
	for _, model := range page.Data {
		slugs = append(slugs, model.ID)
	}
	ep.Model, err = newestOpenAIModel(slugs, family, ep.Protocol)
	if err != nil {
		return ResolvedEndpoint{}, err
	}
	// Luna tool calls via Chat Completions require reasoning to be disabled.
	if family == "luna" && ep.Protocol == ProtocolOpenAIChatCompletions {
		if ep.ExtraBody == nil {
			ep.ExtraBody = make(map[string]any)
		}
		if effort, ok := ep.ExtraBody["reasoning_effort"]; ok && effort != "none" {
			return ResolvedEndpoint{}, fmt.Errorf("use the Responses API for Luna tool calls with reasoning")
		}
		ep.ExtraBody["reasoning_effort"] = "none"
	}
	return ep, nil
}
