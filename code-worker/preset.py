"""Fixed unittest entry point. This file is run only by CPython inside WASI."""

import importlib.util
import json
import sys
import traceback
import unittest
from pathlib import Path


def run():
    # Keep diagnostic prints separate from the final machine-readable counts.
    report = sys.stdout
    sys.stdout = sys.stderr
    root = Path("/workspace")
    sys.path.insert(0, str(root))
    suite = unittest.TestSuite()
    import_errors = 0
    for index, name in enumerate(sys.argv[1:]):
        directory = (root / name).parent
        package = []
        parent = directory
        while parent != root and (parent / "__init__.py").is_file():
            package.insert(0, parent.name)
            parent = parent.parent
        # Both packages and simple directories containing tests.py and
        # sibling modules are common in exported libraries.
        for folder in (parent, directory):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        module_name = ".".join([*package, f"_suite_{index}"])
        try:
            spec = importlib.util.spec_from_file_location(module_name, root / name)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            suite.addTests(unittest.TestLoader().loadTestsFromModule(module))
        except BaseException:  # noqa: BLE001 - even SystemExit in a test module is a discovery error
            traceback.print_exc()
            import_errors += 1
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    failed = len(result.failures) + len(result.unexpectedSuccesses)
    errors = len(result.errors) + import_errors
    skipped = len(result.skipped) + len(result.expectedFailures)
    code = 1 if failed or errors else (5 if result.testsRun <= skipped else 0)
    if import_errors:
        print(f"{import_errors} test module(s) could not be loaded.", file=sys.stderr)
    print(json.dumps([result.testsRun, failed, errors, skipped]), file=report, flush=True)
    raise SystemExit(code)


run()
