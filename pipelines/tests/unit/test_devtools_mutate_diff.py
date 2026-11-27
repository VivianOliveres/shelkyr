from devtools import mutate_diff

SOURCE = """def add(a, b):
    return a + b


class Box:
    def double(self, x):
        return x * 2
"""

SHOWN = """# pkg.calc.x_clamp__mutmut_2: survived
--- src/pkg/calc.py
+++ src/pkg/calc.py
@@ -1,5 +1,5 @@
 def clamp(x, low, high):
     if x < low:
         return low
-    if x >= high:
+    if x > high:
         return high
"""


def _write_module(tmp_path, monkeypatch):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "calc.py").write_text(SOURCE)
    monkeypatch.chdir(tmp_path)


def test_functions_of_with_function_and_method_gives_mutmut_prefixes(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    found = mutate_diff.functions_of("src/pkg/calc.py")

    assert [(f.mutmut_prefix, f.first_line, f.last_line) for f in found] == [
        ("pkg.calc.x_add", 1, 2),
        ("pkg.calc.xǁBoxǁdouble", 6, 7),
    ]


def test_touched_functions_with_one_changed_line_selects_only_its_function(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    touched = mutate_diff.touched_functions({"src/pkg/calc.py": {7}})

    assert [f.mutmut_prefix for f in touched] == ["pkg.calc.xǁBoxǁdouble"]


def test_touched_functions_with_change_outside_any_function_selects_nothing(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    assert mutate_diff.touched_functions({"src/pkg/calc.py": {4}}) == []


def test_locate_mutation_with_replaced_line_gives_absolute_line_and_mutant_text():
    # The function starts at line 5 of its file and the mutated line is its 4th.
    assert mutate_diff.locate_mutation(SHOWN, first_line=5) == (8, "if x > high:")


def test_locate_mutation_with_unreadable_output_falls_back_to_first_line():
    line, text = mutate_diff.locate_mutation("no diff here", first_line=12)

    assert line == 12
    assert "could not locate" in text
