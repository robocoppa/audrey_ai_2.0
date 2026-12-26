#!/usr/bin/env bash
# Compare the checkout with the package resolved by the running backend, without importing Audrey.
set -euo pipefail
IFS=$'\n\t'

die() {
    printf 'FAIL %s\n' "$*" >&2
    exit 2
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../src/audrey" || die 'Missing Audrey checkout.'
shopt -s nullglob
files=(agent*.py app_state/agent*.py tools/agent*.py routes/app/agent*.py)
[[ -f agent_executor.py ]] || die 'Missing agent_executor.py in checkout.'
for file in "${files[@]}"; do
    [[ -f "$file" && ! -L "$file" ]] || die "Expected a regular file at $file"
done
manifest="$(sha256sum -- "${files[@]}")" || die 'Could not read checkout files.'

result="$(docker exec -i audrey /opt/venv/bin/python -B - "$manifest" <<'PY'
import hashlib
import sys
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("audrey")
if not spec or not spec.origin:
    sys.exit("Audrey package missing.")
root = Path(spec.origin).parent
checksums = (line.split(maxsplit=1) for line in sys.argv[1].splitlines())
expected = {name: digest for digest, name in checksums}
installed = {}
for pattern in ("agent*.py", "app_state/agent*.py", "tools/agent*.py", "routes/app/agent*.py"):
    for path in root.glob(pattern):
        name = str(path.relative_to(root))
        if not path.is_file() or path.is_symlink():
            sys.exit(f"Expected a regular file at {name}")
        installed[name] = hashlib.sha256(path.read_bytes()).hexdigest()

for name in sorted(expected.keys() | installed.keys()):
    if name not in installed:
        print(f"Missing in container: {name}")
    elif name not in expected:
        print(f"Only in container: {name}")
    elif installed[name] != expected[name]:
        print(f"Changed: {name}")
if installed == expected:
    print(f"PASS {len(expected)} Agent files match the checkout.")
PY
)" || die 'Could not inspect the audrey container.'
[[ -n "$result" ]] || die 'Empty build check result.'
if [[ "$result" != PASS* ]]; then
    printf 'FAIL Agent build differs from checkout.\n%s\n' "$result" >&2
    exit 1
fi
printf '%s\n' "$result"
