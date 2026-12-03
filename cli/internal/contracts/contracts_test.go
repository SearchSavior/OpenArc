package contracts

import (
	"reflect"
	"strings"
	"testing"
)

func TestSchemaLoaded(t *testing.T) {
	s := Get()
	for _, want := range []string{"llm", "vlm", "kokoro", "qwen3_tts_voice_clone", "diffusion"} {
		if _, ok := s.Routing[want]; !ok {
			t.Errorf("no routing for %s", want)
		}
	}
	if len(s.Engines) == 0 || len(s.ToolCallParsers) == 0 || len(s.BlockNames) == 0 {
		t.Fatal("enum lists missing")
	}
	for _, name := range []string{"num_assistant_tokens", "assistant_confidence_threshold", "tool_call_parser", "messages", "prompt"} {
		if _, ok := s.Field(name); ok {
			t.Errorf("%s must not be a contract flag", name)
		}
	}
}

func TestResolveRoutesSharedNamesByModelType(t *testing.T) {
	s := Get()
	sched, blocks, err := s.Resolve("llm", map[string]any{"temperature": 0.5, "max_num_seqs": int64(4)})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(sched, []NamedValue{{"max_num_seqs", int64(4)}}) {
		t.Fatalf("scheduler: %#v", sched)
	}
	if len(blocks) != 1 || blocks[0].Name != "sampler_config" {
		t.Fatalf("blocks: %#v", blocks)
	}

	_, blocks, err = s.Resolve("qwen3_tts_voice_clone", map[string]any{"temperature": 0.5, "ref_text": "hi"})
	if err != nil {
		t.Fatal(err)
	}
	names := []string{blocks[0].Name, blocks[1].Name}
	if !reflect.DeepEqual(names, []string{"qwen3_tts_config", "qwen3_tts_voice_clone_config"}) {
		t.Fatalf("tts routing: %v", names)
	}
}

func TestResolveRejectsInapplicableFlags(t *testing.T) {
	_, _, err := Get().Resolve("kokoro", map[string]any{"temperature": 0.5, "seed": int64(1)})
	if err == nil {
		t.Fatal("sampler flags accepted for kokoro")
	}
	msg := err.Error()
	if !strings.Contains(msg, "--seed, --temperature do not apply to model_type 'kokoro'") ||
		!strings.Contains(msg, "--voice") {
		t.Fatal(msg)
	}
}

func TestParse(t *testing.T) {
	s := Get()
	cases := []struct {
		field, in string
		want      any
		ok        bool
	}{
		{"max_tokens", "128", int64(128), true},
		{"max_tokens", "1.5", nil, false},
		{"temperature", "0.7", 0.7, true},
		{"temperature", "hot", nil, false},
		{"stream", "false", false, true},
		{"voice", "af_sarah", "af_sarah", true},
		{"voice", "nobody", nil, false},
		{"chat_template_kwargs", `{"enable_thinking": false, "n": 2}`, map[string]any{"enable_thinking": false, "n": int64(2)}, true},
		{"chat_template_kwargs", `[1]`, nil, false},
		{"chat_template_kwargs", `{`, nil, false},
	}
	for _, c := range cases {
		f, ok := s.Field(c.field)
		if !ok {
			t.Fatalf("no field %s", c.field)
		}
		got, err := f.Parse(c.in)
		if (err == nil) != c.ok {
			t.Errorf("%s=%q: err=%v", c.field, c.in, err)
			continue
		}
		if c.ok && !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s=%q: got %#v want %#v", c.field, c.in, got, c.want)
		}
	}
}
