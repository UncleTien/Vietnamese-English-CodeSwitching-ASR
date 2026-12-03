"""LOCAL_TEST_ONLY: storage audit/cleanup guard rails on a temporary tree (never touches real caches)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import cp33_storage as S  # noqa: E402


def mk(p, n=1000):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(b"x" * n)


def setup(tmp_path, monkeypatch):
    home, wd = tmp_path / "home", tmp_path / "work"
    monkeypatch.setattr(S, "HOME", str(home))
    mk(str(home / ".cache/pip/a.whl"), 5000)
    mk(str(home / ".cache/uv/b"), 3000)
    mk(str(wd / "cp33/tmp/x.pt"), 2000)
    mk(str(wd / "cp33/logs/keep.log"), 100)
    mk(str(wd / "cp3/model/model.pt"), 7000)          # previous CP3.1/3.2 artifacts
    mk(str(wd / "mystery_user_file.bin"), 9000)
    mk(str(wd / "gipformer-train-env/bin/python"), 4000)
    return {"workdir_root": str(wd), "env_dir": str(wd / "gipformer-train-env"), "icefall_dir": str(wd / "icefall")}, home, wd


def test_audit_classifies_and_marks_unobservable(tmp_path, monkeypatch):
    cfg, home, wd = setup(tmp_path, monkeypatch)
    a = S.audit("t", cfg)
    byp = {e["path"]: e for e in a["entries"]}
    assert "PROTECTED" in byp[str(wd / "cp3")]["cleanup_eligibility"]
    assert "NOT_ELIGIBLE" in byp[cfg["env_dir"]]["cleanup_eligibility"]
    assert byp[str(home / ".cache/pip")]["cleanup_eligibility"].startswith("ELIGIBLE")
    assert any("mystery_user_file" in e["path"] and e["cleanup_eligibility"].startswith("PROTECTED") for e in a["working_top_level_other"])
    assert a["status_not_observable"] == "NOT_OBSERVABLE_FROM_RUNTIME" and "notebook saved versions" in a["not_observable_from_runtime"]


def test_cleanup_only_allowlisted_and_requires_verified_deps(tmp_path, monkeypatch):
    cfg, home, wd = setup(tmp_path, monkeypatch)
    r = S.cleanup(cfg, deps_verified=False)
    assert (home / ".cache/pip/a.whl").exists() and (home / ".cache/uv/b").exists()      # caches kept: deps not verified
    assert not (wd / "cp33/tmp/x.pt").exists() and (wd / "cp33/tmp").is_dir()             # contents only
    assert (wd / "cp33/logs/keep.log").exists()
    r = S.cleanup(cfg, deps_verified=True)
    assert not (home / ".cache/pip").exists() and not (home / ".cache/uv").exists()
    assert (wd / "cp3/model/model.pt").exists() and (wd / "mystery_user_file.bin").exists() and (wd / "gipformer-train-env/bin/python").exists()


def test_cleanup_refuses_non_allowlisted(tmp_path, monkeypatch):
    cfg, home, wd = setup(tmp_path, monkeypatch)
    # the inner act() guard is exercised via the public report: nothing outside the allow-list is ever listed as DELETED
    r = S.cleanup(cfg, deps_verified=True)
    deleted = [a["path"] for a in r["actions"] if a.get("result") == "DELETED"]
    allowed = set(r["allow_list"])
    assert all(os.path.abspath(p) in allowed or "huggingface" in p for p in deleted)
    assert "freed_gb" in r and r["freed_gb"] >= 0
