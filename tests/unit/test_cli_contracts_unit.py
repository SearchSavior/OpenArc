"""The Go CLI embeds cli/internal/contracts/contracts.json, generated from the
pydantic request contracts. Fail when a contract changed without regenerating
it, so `openarc add` never drifts from the server's schema."""

import subprocess
import sys
from pathlib import Path

GENERATOR = Path(__file__).resolve().parents[2] / "cli" / "internal" / "contracts" / "gen_contracts.py"


def test_contracts_json_is_current() -> None:
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "cli/internal/contracts/contracts.json is stale. Regenerate it with "
        "`go generate ./...` in cli/ (or run gen_contracts.py directly).\n" + result.stderr
    )
