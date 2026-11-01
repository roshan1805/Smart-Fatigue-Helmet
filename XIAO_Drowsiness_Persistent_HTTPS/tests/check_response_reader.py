"""Evaluate response_reader_tests.cpp with libclang when no compiler CLI exists.

Requires Python's libclang package. Only size_t/uint32_t standard declarations
are supplied virtually; the actual reader and every static_assert are parsed
and evaluated by Clang's C++17 frontend. This is not a complete firmware build.
"""
from pathlib import Path
import tempfile

from clang import cindex


def main() -> None:
    source = Path(__file__).with_name("response_reader_tests.cpp").resolve()
    with tempfile.TemporaryDirectory(prefix="bounded-http-check-") as directory:
        includes = Path(directory)
        unsaved = [
            (str(includes / "stddef.h"), "#pragma once\ntypedef __SIZE_TYPE__ size_t;\n"),
            (str(includes / "stdint.h"), "#pragma once\ntypedef unsigned int uint32_t;\n"),
        ]
        unit = cindex.Index.create().parse(
            str(source), args=["-std=c++17", "-nostdinc", "-I", directory],
            unsaved_files=unsaved,
        )
        errors = [diagnostic for diagnostic in unit.diagnostics if diagnostic.severity >= cindex.Diagnostic.Error]
        if errors:
            for diagnostic in errors:
                print(diagnostic)
            raise SystemExit(1)
        assertions = source.read_text(encoding="utf-8").count("static_assert(")
        print(f"Clang evaluated all {assertions} response-reader static assertions successfully.")


if __name__ == "__main__":
    main()
