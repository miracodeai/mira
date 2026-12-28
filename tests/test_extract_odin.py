"""Odin symbol extraction and source boundaries."""

from mira.core.file_types import language_from_path
from mira.index.extract import extract_symbols, find_symbol_by_name


def test_odin_declarations_and_lookup():
    source = """\
package example

State :: enum u8 { Idle, Active }
Item :: union { int, string }
Box :: struct($T: typeid) {
    value: T,
}

@(private)
read :: proc "contextless" (
    box: Box(int),
) -> int {
    if box.value > 0 { return box.value }
    return 0
}
"""
    language = language_from_path("box.odin")
    symbols = extract_symbols(source, language)
    assert [(s.name, s.kind, s.start_line, s.end_line) for s in symbols] == [
        ("State", "enum", 3, 3),
        ("Item", "union", 4, 4),
        ("Box", "struct", 5, 7),
        ("read", "function", 9, 15),
    ]
    assert find_symbol_by_name(source, language, "read") == symbols[-1]
    assert symbols[-1].source == source[source.index("@(private)") :].rstrip()


def test_odin_ignores_non_code_and_local_declarations():
    source = """\
/*
fake :: proc() {}
*/
text :: `example
also_fake :: proc() {}
`
run :: proc(opts := Options{}) {
    local :: proc() {}
    fmt.println("}", '{') // }
    /* } */ return
}
@(test) check :: proc() {}
"""
    symbols = extract_symbols(source, "Odin")
    assert [(s.name, s.start_line, s.end_line) for s in symbols] == [
        ("run", 7, 11),
        ("check", 12, 12),
    ]


def test_odin_bodyless_declarations_do_not_consume_next_symbol():
    source = """\
Callback :: #type proc(x: int)
external :: proc() ---
Alias :: proc(x: int)
fallback := Options{}
answer :: 42
run :: inline proc() { return }
"""
    symbols = extract_symbols(source, "odin")
    assert [(s.name, s.source) for s in symbols] == [("run", "run :: inline proc() { return }")]
