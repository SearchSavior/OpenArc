# openarc CLI

The `openarc` command line tool, in Go. User documentation is in
[docs/commands.md](../docs/commands.md); this file is for working on the CLI.

## Build and test

```
cd cli
go build -o ../.venv/bin/openarc ./cmd/openarc   # Windows: ..\.venv\Scripts\openarc.exe
go vet ./...
go test ./...
```

## Layout

| Package | What it does |
| --- | --- |
| `cmd/openarc` | `main`: runs the command tree. |
| `internal/commands` | One file per command, the root command and the styled `--help` renderer. |
| `internal/config` | Reads `config.yaml` like the server does (`${VAR}` expansion, flattening, relative paths) and edits it in place, keeping comments. |
| `internal/contracts` | The server's pydantic request contracts, embedded from `contracts.json`, behind `openarc add`'s generated flags. |
| `internal/client` | HTTP client for the server. |
| `internal/benchdb` | `openarc_bench.db` (pure-Go SQLite, no cgo). |
| `internal/project` | Finds the OpenArc checkout, `config.yaml`, the bench DB and the server's Python. |
| `internal/modelfiles` | Model directory checks and tool-call parser detection. |
| `internal/ui` | Colors, panels, tables, spinner and prompts. |

## What runs where

Anything that needs Python libraries runs in the server, and the CLI calls it
over HTTP:

- `openarc serve start` execs `python -m src.server.launch`.
- `openarc bench` sends token counts; the server builds the input with the
  model's tokenizer (`POST /openarc/bench` with `input_tokens`/`depth`).
- `openarc tool` calls `GET /openarc/devices`, `GET /openarc/devices/properties`
  and `POST /openarc/inspect-ir`.

## Contract flags

`openarc add` declares one flag per field of the request contracts in
`src/server/schemas/modeling/`. After changing a contract, regenerate the
embedded description:

```
cd cli
go generate ./...        # runs internal/contracts/gen_contracts.py
```

The generator needs only Python with pydantic. `tests/unit/test_cli_contracts_unit.py`
fails when `contracts.json` is stale.
