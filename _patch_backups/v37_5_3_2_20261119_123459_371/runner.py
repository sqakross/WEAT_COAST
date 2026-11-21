import ast
import importlib.util
import pathlib
import sys
import traceback

root = pathlib.Path(sys.argv[1])
source_file = pathlib.Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "mobile_api"))

try:
    source = source_file.read_text(encoding="utf-8-sig")
    ast.parse(source, filename=str(source_file))
    print("PASS: Python syntax")

    spec = importlib.util.spec_from_file_location(
        "wccr_v3753_verified",
        source_file,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    print("PASS: Module import")
    module.self_test()

except BaseException:
    print("FULL PYTHON TRACEBACK:")
    traceback.print_exc(file=sys.stdout)
    print("RESULT: FAIL")
    sys.exit(1)