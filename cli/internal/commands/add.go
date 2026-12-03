package commands

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/SearchSavior/OpenArc/cli/internal/config"
	"github.com/SearchSavior/OpenArc/cli/internal/contracts"
	"github.com/SearchSavior/OpenArc/cli/internal/modelfiles"
	"github.com/SearchSavior/OpenArc/cli/internal/ui"
)

const modelCheckFailed = "Model file check failed! %s does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model."

const runtimeConfigExample = `Example format: '{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}'`

// loadFlags are the hand-declared load_config flags, in help order.
var loadFlags = []string{
	"help",
	"model-name",
	"model-path",
	"engine",
	"model-type",
	"device",
	"runtime-config",
	"cache-dir",
	"draft-model-path",
	"draft-device",
	"num-assistant-tokens",
	"assistant-confidence-threshold",
	"tool-call-parser",
	"context-window",
}

func newAddCmd(a *app) *cobra.Command {
	schema := contracts.Get()
	cmd := &cobra.Command{
		Use:   "add",
		Short: "Add a model configuration to the config file.",
		Long: `Add a model configuration to the config file.

Model defaults (--temperature, --max-tokens, --max-num-seqs, --guidance-scale,
--num-inference-steps, ...) are generated from the pydantic contracts in
src/server/schemas/modeling, so they never drift from the request schema. Each
help panel below is one config.yaml key. A flag is written to the key that
backs it for the chosen --model-type, and a flag that does not apply to that
model type is rejected. Only flags you actually pass are written, so
everything else keeps using the contract's own default.`,
		Args: cobra.NoArgs,
	}
	cmd.InitDefaultHelpFlag()

	f := cmd.Flags()
	f.String("model-name", "", "Public facing name of the model.")
	f.String("model-path", "", "Path to OpenVINO IR converted model. Relative paths are resolved against the config file.")
	f.String("engine", "", "Engine used to load the model.")
	f.String("model-type", "", "Model type.")
	f.String("device", "", "Device(s) to load the model on.")
	f.String("runtime-config", "", `OpenVINO runtime configuration as JSON string (e.g., '{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}'). Docs: https://searchsavior.github.io/OpenArc/configure/#runtime_config`)
	f.String("cache-dir", "", "Directory for the OpenVINO model cache. Caching compiled model blobs here speeds up subsequent loads of this model. Relative paths are resolved against the config file, like --model-path.")
	f.String("draft-model-path", "", "Path to draft model for speculative decoding.")
	f.String("draft-device", "", "Draft model device.")
	f.Int("num-assistant-tokens", 0, "Number of tokens draft model generates per step.")
	f.Float64("assistant-confidence-threshold", 0, "Confidence threshold for accepting draft tokens.")
	f.String("tool-call-parser", "", "Tool-call output format for this model (qwen35 XML, hermes JSON, gemma4 call syntax, or museglimmer Harmony atem). llm/vlm only; required for tool calling. Detected from config.json architectures when omitted.")
	f.String("context-window", "", "Opt-in context window (tokens) advertised for this model in the /v1/models response "+
		"(as the OpenAI-standard context_window field and as meta.n_ctx) so clients can size their "+
		"conversation (e.g. for auto-compaction). Omit to leave it unset (nothing is advertised). "+
		"Use 'auto' to advertise the model's own max_position_embeddings read from config.json, "+
		"or a positive integer to advertise that value as-is; a pinned integer larger than the "+
		"model's real max_position_embeddings triggers a loud warning on `openarc serve`/`openarc load`.")

	required(cmd, "model-name", "model-path", "engine", "model-type", "device")
	choices(cmd, "engine", schema.Engines)
	choices(cmd, "model-type", schema.ModelTypes)
	choices(cmd, "tool-call-parser", schema.ToolCallParsers)
	metavar(cmd, "context-window", "INTEGER|auto")
	metavar(cmd, "runtime-config", "JSON")

	for _, field := range schema.Fields {
		help := field.Help
		switch field.Kind {
		case "bool":
			f.Bool(field.Flag(), false, help)
			continue
		case "json":
			help = strings.TrimSpace(help + " (JSON object)")
		}
		f.String(field.Flag(), "", help)
		switch field.Kind {
		case "int":
			metavar(cmd, field.Flag(), "INTEGER")
		case "float":
			metavar(cmd, field.Flag(), "FLOAT")
		case "json":
			metavar(cmd, field.Flag(), "JSON")
		case "enum":
			choices(cmd, field.Flag(), field.Choices)
		}
	}

	aliases(cmd, map[string][]string{
		"model-name":                     {"mn"},
		"model-path":                     {"m"},
		"engine":                         {"en"},
		"model-type":                     {"mt"},
		"device":                         {"d"},
		"runtime-config":                 {"rtc"},
		"cache-dir":                      {"cd"},
		"draft-model-path":               {"dmp"},
		"draft-device":                   {"dd"},
		"num-assistant-tokens":           {"nat"},
		"assistant-confidence-threshold": {"act"},
		"context-window":                 {"cw"},
	})

	// One help panel per config.yaml key.
	groups := []flagGroup{{Title: "load_config", Flags: loadFlags}}
	for _, g := range schema.Groups {
		names := make([]string, len(g.Fields))
		for i, n := range g.Fields {
			names[i] = contracts.Kebab(n)
		}
		groups = append(groups, flagGroup{Title: g.Label, Flags: names})
	}
	for _, g := range groups {
		for _, n := range g.Flags {
			mustFlag(cmd, n)
		}
	}
	flagGroups[cmd] = groups

	cmd.RunE = func(cmd *cobra.Command, _ []string) error { return runAdd(a, cmd) }
	return cmd
}

// parseContextWindow accepts a positive integer (tokens) or "auto".
func parseContextWindow(value string) (any, error) {
	token := strings.TrimSpace(value)
	if strings.EqualFold(token, "auto") {
		return "auto", nil
	}
	n, err := strconv.ParseInt(token, 10, 64)
	if err != nil {
		return nil, fmt.Errorf("`%s` must be a positive integer (tokens) or 'auto'", value)
	}
	if n <= 0 {
		return nil, fmt.Errorf("`%s` must be a positive integer (tokens) or 'auto' (was %d)", value, n)
	}
	return n, nil
}

func runAdd(a *app, cmd *cobra.Command) error {
	schema := contracts.Get()
	f := cmd.Flags()
	str := func(name string) string { v, _ := f.GetString(name); return v }

	modelName, modelPath := str("model-name"), str("model-path")
	engine, modelType, device := str("engine"), str("model-type"), str("device")

	if err := checkChoice(cmd, "engine", engine, schema.Engines); err != nil {
		return err
	}
	if err := checkChoice(cmd, "model-type", modelType, schema.ModelTypes); err != nil {
		return err
	}
	toolCallParser := str("tool-call-parser")
	if toolCallParser != "" {
		if err := checkChoice(cmd, "tool-call-parser", toolCallParser, schema.ToolCallParsers); err != nil {
			return err
		}
	}
	var contextWindow any
	if f.Changed("context-window") {
		cw, err := parseContextWindow(str("context-window"))
		if err != nil {
			return &usageError{cmd: cmd, err: err}
		}
		contextWindow = cw
	}

	cfg, err := a.config()
	if err != nil {
		return err
	}

	resolvedPath := cfg.ResolvePath(modelPath)
	if !modelfiles.HasOpenVINOModel(resolvedPath) {
		a.println(ui.Red.Render(fmt.Sprintf(modelCheckFailed, modelPath)))
		return exit(1)
	}

	runtimeConfig := map[string]any{}
	if raw := str("runtime-config"); raw != "" {
		parsed, err := contracts.ParseJSONObject(raw)
		if err != nil {
			a.println(ui.Red.Render("Error: runtime_config must be a JSON object: "), err.Error())
			a.println(ui.Yellow.Render(runtimeConfigExample))
			return exit(1)
		}
		runtimeConfig = parsed
	}
	// llm/vlm always get a model cache: compiled blobs live alongside the IR.
	// An explicit CACHE_DIR in --runtime-config wins. Stored absolute because
	// runtime_config values reach OpenVINO verbatim, unlike model_path they
	// are not resolved against the config file.
	if modelType == "llm" || modelType == "vlm" {
		if _, ok := runtimeConfig["CACHE_DIR"]; !ok {
			runtimeConfig["CACHE_DIR"] = filepath.Join(resolvedPath, "model_cache")
		}
	}

	// Contract-derived flags: only those actually passed are written.
	values := map[string]any{}
	for _, field := range schema.Fields {
		if !f.Changed(field.Flag()) {
			continue
		}
		if field.Kind == "bool" {
			values[field.Name], _ = f.GetBool(field.Flag())
			continue
		}
		v, err := field.Parse(str(field.Flag()))
		if err != nil {
			a.println(ui.Red.Render("Error: invalid model configuration options:"))
			a.println(err.Error())
			return exit(1)
		}
		values[field.Name] = v
	}
	scheduler, blocks, err := schema.Resolve(modelType, values)
	if err != nil {
		a.println(ui.Red.Render("Error: invalid model configuration options:"))
		a.println(err.Error())
		return exit(1)
	}

	load := config.OrderedMap{
		{Key: "model_name", Value: modelName},
		{Key: "model_path", Value: modelPath},
		{Key: "model_type", Value: modelType},
		{Key: "engine", Value: engine},
		{Key: "device", Value: device},
	}
	if v := str("cache-dir"); v != "" {
		load = append(load, config.KV{Key: "cache_dir", Value: v})
	}
	if v := str("draft-model-path"); v != "" {
		if !modelfiles.HasOpenVINOModel(cfg.ResolvePath(v)) {
			a.println(ui.Red.Render(fmt.Sprintf(modelCheckFailed, v)))
			return exit(1)
		}
		load = append(load, config.KV{Key: "draft_model_path", Value: v})
	}
	if v := str("draft-device"); v != "" {
		load = append(load, config.KV{Key: "draft_device", Value: v})
	}
	if f.Changed("num-assistant-tokens") {
		v, _ := f.GetInt("num-assistant-tokens")
		load = append(load, config.KV{Key: "num_assistant_tokens", Value: v})
	}
	if f.Changed("assistant-confidence-threshold") {
		v, _ := f.GetFloat64("assistant-confidence-threshold")
		load = append(load, config.KV{Key: "assistant_confidence_threshold", Value: v})
	}
	if toolCallParser == "" {
		toolCallParser = modelfiles.ResolveToolCallParser(resolvedPath)
	}
	if toolCallParser != "" {
		load = append(load, config.KV{Key: "tool_call_parser", Value: toolCallParser})
	}
	if contextWindow != nil {
		load = append(load, config.KV{Key: "context_window", Value: contextWindow})
	}

	// runtime_config / scheduler_config and the request-default blocks are
	// siblings of load_config, matching the canonical config.yaml shape.
	entry := config.OrderedMap{{Key: "load_config", Value: load}}
	if len(runtimeConfig) > 0 {
		entry = append(entry, config.KV{Key: "runtime_config", Value: runtimeConfig})
	}
	if len(scheduler) > 0 {
		entry = append(entry, config.KV{Key: contracts.SchedulerDest, Value: ordered(scheduler)})
	}
	for _, block := range blocks {
		entry = append(entry, config.KV{Key: block.Name, Value: ordered(block.Values)})
	}

	if err := cfg.SetModel(modelName, entry); err != nil {
		a.println(ui.Red.Render("Error: "), err.Error())
		return exit(1)
	}
	a.println(ui.Green.Render("Model configuration saved:"), " ", modelName)
	a.println(ui.Dim.Render(fmt.Sprintf("Use 'openarc load %s' to load this model.", modelName)))
	return nil
}

func ordered(values []contracts.NamedValue) config.OrderedMap {
	out := make(config.OrderedMap, len(values))
	for i, v := range values {
		out[i] = config.KV{Key: v.Field, Value: v.Value}
	}
	return out
}
