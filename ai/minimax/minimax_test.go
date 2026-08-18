package minimax

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"go-micro.dev/v6/ai"
)

func TestProvider_String(t *testing.T) {
	if NewProvider().String() != "minimax" {
		t.Errorf("got %q", NewProvider().String())
	}
}

func TestProvider_Defaults(t *testing.T) {
	opts := NewProvider().Options()
	if opts.Model != "MiniMax-M3" {
		t.Errorf("default model = %q", opts.Model)
	}
	if opts.BaseURL != "https://api.minimax.io" {
		t.Errorf("default base URL = %q", opts.BaseURL)
	}
}

func TestProvider_Init(t *testing.T) {
	p := NewProvider()
	if err := p.Init(ai.WithModel("m"), ai.WithAPIKey("k")); err != nil {
		t.Fatal(err)
	}
	if p.Options().Model != "m" || p.Options().APIKey != "k" {
		t.Error("Init did not apply options")
	}
}

func TestProvider_Generate_NoAPIKey(t *testing.T) {
	if _, err := NewProvider().Generate(context.Background(), &ai.Request{Prompt: "hi"}); err == nil {
		t.Error("expected error without API key")
	}
}

func TestProvider_Stream(t *testing.T) {
	var sawStream bool
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Fatalf("path = %s, want /v1/chat/completions", r.URL.Path)
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		sawStream, _ = body["stream"].(bool)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n"))
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer ts.Close()

	p := NewProvider(ai.WithAPIKey("test-key"), ai.WithBaseURL(ts.URL))
	stream, err := p.Stream(context.Background(), &ai.Request{Prompt: "Hello"})
	if err != nil {
		t.Fatalf("Stream returned error: %v", err)
	}
	defer stream.Close()
	if !sawStream {
		t.Fatal("stream request did not set stream=true")
	}

	first, err := stream.Recv()
	if err != nil || first.Reply != "hel" {
		t.Fatalf("first chunk = %#v, %v; want hel", first, err)
	}
	second, err := stream.Recv()
	if err != nil || second.Reply != "lo" {
		t.Fatalf("second chunk = %#v, %v; want lo", second, err)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("final error = %v, want EOF", err)
	}
}

func TestProvider_Registration(t *testing.T) {
	m := ai.New("minimax", ai.WithAPIKey("test"))
	if m == nil {
		t.Fatal("provider not registered")
	}
	if m.String() != "minimax" {
		t.Errorf("got %q", m.String())
	}
}

// TestProvider_GenerateThreadsMessages checks that Generate forwards
// Request.Messages between the system prompt and the current prompt, and that
// structured content parts are forwarded unchanged so multimodal inputs reach
// the model.
func TestProvider_GenerateThreadsMessages(t *testing.T) {
	var body map[string]any
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer ts.Close()

	structured := []any{
		map[string]any{"type": "text", "text": "what is in this frame"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.com/frame.png"}},
	}
	p := NewProvider(ai.WithAPIKey("test-key"), ai.WithBaseURL(ts.URL))
	if _, err := p.Generate(context.Background(), &ai.Request{
		SystemPrompt: "system",
		Messages: []ai.Message{
			{Role: "user", Content: structured},
			{Role: "assistant", Content: "previous answer"},
		},
		Prompt: "current question",
	}); err != nil {
		t.Fatalf("Generate returned error: %v", err)
	}

	messages, ok := body["messages"].([]any)
	if !ok || len(messages) != 4 {
		t.Fatalf("messages = %#v, want system + history + prompt", body["messages"])
	}
	wantRoles := []string{"system", "user", "assistant", "user"}
	for i, wantRole := range wantRoles {
		message, ok := messages[i].(map[string]any)
		if !ok || message["role"] != wantRole {
			t.Fatalf("message[%d] = %#v, want role %q", i, messages[i], wantRole)
		}
	}

	parts, ok := messages[1].(map[string]any)["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("history content = %#v, want two structured parts", messages[1])
	}
	if part, ok := parts[1].(map[string]any); !ok || part["type"] != "image_url" {
		t.Fatalf("structured part = %#v, want image_url part preserved", parts[1])
	}
	if got := messages[3].(map[string]any)["content"]; got != "current question" {
		t.Fatalf("prompt content = %#v, want current question", got)
	}
}

// TestProvider_GenerateOmitsEmptyPrompt checks that a request carrying only
// Messages does not append a trailing empty user turn.
func TestProvider_GenerateOmitsEmptyPrompt(t *testing.T) {
	var body map[string]any
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer ts.Close()

	p := NewProvider(ai.WithAPIKey("test-key"), ai.WithBaseURL(ts.URL))
	if _, err := p.Generate(context.Background(), &ai.Request{
		SystemPrompt: "system",
		Messages:     []ai.Message{{Role: "user", Content: "only history"}},
	}); err != nil {
		t.Fatalf("Generate returned error: %v", err)
	}

	messages, ok := body["messages"].([]any)
	if !ok || len(messages) != 2 {
		t.Fatalf("messages = %#v, want system + history only", body["messages"])
	}
	if got := messages[1].(map[string]any)["content"]; got != "only history" {
		t.Fatalf("history content = %#v, want only history", got)
	}
}
