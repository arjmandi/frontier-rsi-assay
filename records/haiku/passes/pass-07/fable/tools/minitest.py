#!/usr/bin/env python3
"""minitest: run test functions of an ASSAY test file without pytest (this pod has none for Python 3.12).

    /usr/bin/python3 minitest.py <assay repo> <tests/test_x.py> [name substring ...]

It gives a stand-in `pytest` module (raises, fixture, mark, skip) and the three fixtures the session
tests use (tmp_path, monkeypatch, capsys). It is a stand-in, not the suite: a test that needs
anything else is reported as NOT RUN.
"""
import contextlib, importlib, inspect, io, os, sys, tempfile, traceback, types
from pathlib import Path

repo, test_file, *wanted = sys.argv[1:]
repo = Path(repo).resolve()
sys.path[:0] = [str(repo), str(repo / "src"), str(repo / "tests")]
os.chdir(repo)

fake = types.ModuleType("pytest")
class _Raises:
    def __init__(self, kind, match=None): self.kind, self.match, self.value = kind, match, None
    def __enter__(self): return self
    def __exit__(self, kind, value, tb):
        if kind is None: raise AssertionError(f"did not raise {self.kind}")
        if not issubclass(kind, self.kind): return False
        self.value = value
        if self.match:
            import re
            assert re.search(self.match, str(value)), f"{value!r} does not match {self.match!r}"
        return True
fake.raises = lambda kind, match=None: _Raises(kind, match)
def _fixture(*args, **kwargs):
    if args and callable(args[0]): return args[0]
    return lambda fn: fn
fake.fixture = _fixture
class _Mark:
    def __getattr__(self, name): return lambda *a, **k: (a[0] if a and callable(a[0]) and not k else (lambda fn: fn))
fake.mark = _Mark()
class Skipped(Exception): pass
def _skip(reason=""): raise Skipped(reason)
fake.skip = _skip
fake.importorskip = importlib.import_module
sys.modules["pytest"] = fake

class MonkeyPatch:
    def __init__(self): self.undo_list = []
    def setattr(self, target, name, value=None, raising=True):
        old = getattr(target, name, None); self.undo_list.append(lambda: setattr(target, name, old)); setattr(target, name, value)
    def setenv(self, name, value):
        old = os.environ.get(name); self.undo_list.append(lambda: os.environ.__setitem__(name, old) if old is not None else os.environ.pop(name, None)); os.environ[name] = str(value)
    def delenv(self, name, raising=True):
        old = os.environ.pop(name, None)
        if old is not None: self.undo_list.append(lambda: os.environ.__setitem__(name, old))
    def chdir(self, path):
        old = os.getcwd(); self.undo_list.append(lambda: os.chdir(old)); os.chdir(path)
    def undo(self):
        for undo in reversed(self.undo_list): undo()

class Capsys:
    def __init__(self): self.out, self.err = io.StringIO(), io.StringIO()
    def readouterr(self):
        value = types.SimpleNamespace(out=self.out.getvalue(), err=self.err.getvalue())
        self.out.seek(0); self.out.truncate(); self.err.seek(0); self.err.truncate()
        return value

module = importlib.import_module(Path(test_file).stem)
passed = failed = skipped = 0
for name, fn in list(vars(module).items()):
    if not name.startswith("test_") or not callable(fn): continue
    if wanted and not any(word in name for word in wanted): continue
    params = list(inspect.signature(fn).parameters)
    unknown = [p for p in params if p not in ("tmp_path", "monkeypatch", "capsys")]
    if unknown:
        print(f"NOT RUN | {name} | needs {unknown}"); skipped += 1; continue
    mp, cap = MonkeyPatch(), Capsys()
    with tempfile.TemporaryDirectory(prefix="minitest-") as tmp:
        kwargs = {"tmp_path": Path(tmp), "monkeypatch": mp, "capsys": cap}
        try:
            if "capsys" in params:
                with contextlib.redirect_stdout(cap.out), contextlib.redirect_stderr(cap.err):
                    fn(**{k: kwargs[k] for k in params})
            else:
                fn(**{k: kwargs[k] for k in params})
            print(f"PASS | {name}"); passed += 1
        except Skipped as why:
            print(f"SKIP | {name} | {why}"); skipped += 1
        except Exception:
            print(f"FAIL | {name}"); traceback.print_exc(); failed += 1
        finally:
            mp.undo()
print(f"minitest | {passed} passed, {failed} failed, {skipped} not run")
sys.exit(1 if failed else 0)
