"""The source step of a rendered kernel (`kaggle/templates/run.py.j2`).

A GitHub token never reaches the kernel log, a command line, an exception or `.git/config`, and the commit a
stage records is the commit of the source it ran. The rendered `run.py` runs in this process with Kaggle's
folders moved under ``tmp_path``, a fake `kaggle_secrets` holding a dummy token and every external process
mocked, up to the point where the script hands over to the GPU stack. The tests marked "real git" run git
itself, offline, against a local repository and an isolated git configuration.
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from world2.kaggle import bootstrap
from world2.kaggle.cli import render_kernel

RENDERED = "1234567890abcdef1234567890abcdef12345678"  # the commit the kernel is rendered at
OTHER = "fedcba0987654321fedcba0987654321fedcba09"
TOKEN = "dummy-gh-token-for-tests-only"  # not a credential
GIT_URL = "https://github.com/shengvic/world2"
REAL_RUN = subprocess.run


class HandOverError(Exception):
    """Raised by the patched `kaggle_env`: the script got past its source step."""


@dataclass
class Call:
    cmd: str | list[str]
    env: dict[str, str] | None
    shell: bool

    @property
    def text(self) -> str:
        return self.cmd if isinstance(self.cmd, str) else " ".join(self.cmd)

    @property
    def is_git(self) -> bool:
        return self.text.startswith("git ")


@dataclass
class Run:
    root: Path
    calls: list[Call]
    secret_reads: list[str]
    out: str
    err: str
    exit_code: Any = None  # SystemExit code, or None when the script handed over
    error: str = ""  # text of any other exception
    recorded_commit: str | None = None  # WORLD2_COMMIT after the source step
    files: dict[str, str] = field(default_factory=dict)

    @property
    def handed_over(self) -> bool:
        return self.exit_code is None and not self.error

    def ran(self, word: str) -> bool:
        return any(word in c.text for c in self.calls)


def render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str = "dataset", commit: str = RENDERED) -> str:
    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    monkeypatch.setenv("WORLD2_COMMIT", commit)
    folder = render_kernel("rollouts", "simroom", source=source, out_root=tmp_path / "kernels")
    return (folder / "run.py").read_text()


def kaggle_root(tmp_path: Path) -> Path:
    root = tmp_path / "fs"
    (root / "kaggle" / "input").mkdir(parents=True)
    (root / "kaggle" / "tmp").mkdir(parents=True)
    return root


def put_dataset(root: Path, commit: str | None, extracted: bool = False) -> Path:
    """A world2-src dataset as `world2 kaggle src` writes it: world2-src.tgz with COMMIT beside it."""
    ds = root / "kaggle" / "input" / "datasets" / "tester" / "world2-src"
    ds.mkdir(parents=True)
    if commit is not None:
        (ds / "COMMIT").write_text(commit + "\n")
    pyproject = b"[project]\nname = 'world2'\n"
    if extracted:  # as if Kaggle had unpacked the archive one level down
        (ds / "world2-src" / "world2").mkdir(parents=True)
        (ds / "world2-src" / "world2" / "pyproject.toml").write_bytes(pyproject)
        return ds
    with tarfile.open(ds / "world2-src.tgz", "w:gz") as t:
        d = tarfile.TarInfo("world2")
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        t.addfile(d)
        f = tarfile.TarInfo("world2/pyproject.toml")
        f.size = len(pyproject)
        t.addfile(f, io.BytesIO(pyproject))
    return ds


def run_kernel(
    script: str,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    *,
    token: str | None = TOKEN,
    git_fails: str = "",
    head: str = RENDERED,
    real_git: bool = False,
) -> Run:
    """Run the rendered script with Kaggle's folders under ``root`` until it hands over to the GPU stack.

    ``token=None`` means no GH_TOKEN secret; ``git_fails`` names the git command that exits 128; ``head`` is
    what `git rev-parse HEAD` answers; ``real_git`` runs git itself instead of the mock."""
    code = script.replace("/kaggle/", f"{root}/kaggle/")
    secret_reads: list[str] = []

    class UserSecretsClient:
        def get_secret(self, label: str) -> str:
            secret_reads.append(label)
            if token is None:
                raise RuntimeError(f"no secret {label} attached")
            return token

    calls: list[Call] = []

    def fake_run(cmd: Any, *args: Any, **kw: Any) -> subprocess.CompletedProcess[Any]:
        call = Call(cmd, kw.get("env"), bool(kw.get("shell")))
        calls.append(call)
        if real_git and call.is_git:
            return REAL_RUN(cmd, *args, **kw)
        rc, out = 0, ""
        if call.is_git and git_fails and f" {git_fails} " in f" {call.text} ":
            rc = 128
        elif call.is_git and "rev-parse" in call.text:
            out = head + "\n"
        if kw.get("check") and rc:
            raise subprocess.CalledProcessError(rc, cmd)
        text_mode = kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")
        return subprocess.CompletedProcess(cmd, rc, stdout=out if text_mode else out.encode(), stderr="")

    def handed_over(*_a: Any, **_k: Any) -> None:
        raise HandOverError

    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=UserSecretsClient))
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(bootstrap, "kaggle_env", handed_over)
    monkeypatch.setenv("WORLD2_COMMIT", "set-by-the-test")  # restored after the test
    exit_code: Any = None
    error = ""
    try:
        exec(compile(code, "run.py", "exec"), {"__name__": "__main__"})
    except HandOverError:
        pass
    except SystemExit as e:
        exit_code = e.code
    except Exception as e:  # its text is part of what is checked
        error = f"{type(e).__name__}: {e} {e!r}"
    captured = capfd.readouterr()
    recorded = os.environ.get("WORLD2_COMMIT")
    files = {
        str(p.relative_to(root)): p.read_text(errors="replace")
        for p in root.rglob("*")
        if p.is_file() and p.suffix != ".tgz"
    }
    return Run(
        root,
        calls,
        secret_reads,
        captured.out,
        captured.err,
        exit_code,
        error,
        None if recorded == "set-by-the-test" else recorded,
        files,
    )


def assert_token_never_shown(run: Run) -> None:
    assert TOKEN not in run.out and TOKEN not in run.err, "the token reached the kernel log"
    assert TOKEN not in run.error, "the token reached an exception"
    for c in run.calls:
        assert TOKEN not in c.text, f"the token reached a command line: {c.text.replace(TOKEN, '<token>')}"
        if not c.is_git:
            assert TOKEN not in (c.env or {}).values(), f"a non-git process got the token: {c.text}"
    assert TOKEN not in os.environ.values(), "the token was left in the kernel's environment"
    for name, text in run.files.items():
        assert TOKEN not in text, f"the token was written to {name}"


# --- the world2-src dataset ------------------------------------------------------------------------------------


def test_dataset_source_never_reads_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, RENDERED)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over, (run.exit_code, run.error, run.out)
    assert run.secret_reads == [], "the dataset path asked Kaggle for GH_TOKEN"
    assert not any(c.is_git for c in run.calls)
    assert (root / "kaggle" / "tmp" / "src" / "world2" / "pyproject.toml").is_file()
    assert run.ran("pip install") and run.recorded_commit == RENDERED
    assert_token_never_shown(run)


def test_dataset_of_another_commit_records_that_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A pinned or older world2-src version runs (pinning stays possible) and the stage records its commit."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, OTHER)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over, (run.exit_code, run.error, run.out)
    assert run.recorded_commit == OTHER
    assert any("WARNING" in line and OTHER in line and RENDERED in line for line in run.out.splitlines()), run.out


@pytest.mark.parametrize("content", [None, "", "unknown", "1234567", RENDERED.upper()])
def test_dataset_without_a_valid_commit_stops_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], content: str | None
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, content)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert "COMMIT" in run.out and "make kaggle-src" in run.out
    assert run.secret_reads == []


def test_extracted_dataset_reads_the_commit_above_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, OTHER, extracted=True)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over, (run.exit_code, run.error, run.out)
    assert run.recorded_commit == OTHER and run.secret_reads == []


# --- git ----------------------------------------------------------------------------------------------------------


def test_git_source_with_a_token_keeps_it_out_of_sight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch, source="git")
    assert "@" not in script.split("GIT_URL = ", 1)[1].split("\n", 1)[0]
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over, (run.exit_code, run.error, run.out)
    assert run.secret_reads == ["GH_TOKEN"] and run.recorded_commit == RENDERED
    git = [c for c in run.calls if c.is_git]
    assert [next(a for a in c.cmd if a in ("clone", "fetch", "checkout", "rev-parse")) for c in git] == [
        "clone",
        "fetch",
        "checkout",
        "rev-parse",
    ]
    for c in git:
        assert isinstance(c.cmd, list) and not c.shell, "git must run without a shell"
        assert c.env is not None and c.env.get("GIT_TERMINAL_PROMPT") == "0"
    clone, fetch = git[0], git[1]
    assert GIT_URL in clone.cmd, "the clone URL must be the plain one, with no credential in it"
    for c in (clone, fetch):  # the network commands authenticate through the helper, from the environment
        assert c.env is not None and c.env.get("WORLD2_GH_TOKEN") == TOKEN
        i = c.cmd.index("credential.helper=")  # resets any helper (a `store` would write the token to disk)
        assert c.cmd[i - 1] == "-c" and c.cmd[i + 2].startswith("credential.helper=!")
    assert_token_never_shown(run)
    assert "source from git" in run.out


@pytest.mark.parametrize("fails", ["clone", "fetch", "checkout"])
def test_git_failure_stops_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], fails: str
) -> None:
    """A failed clone (as when authentication fails), fetch or checkout ends the kernel before anything runs."""
    script = render(tmp_path, monkeypatch, source="git")
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd, git_fails=fails)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and not run.ran("world2.kaggle.stage")
    assert run.recorded_commit is None
    assert_token_never_shown(run)


def test_git_checkout_of_another_commit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch, source="git")
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd, head=OTHER)
    assert run.exit_code == 2, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert OTHER in run.out and RENDERED in run.out


def test_git_source_without_a_commit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch, source="git", commit="unknown")
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2, (run.exit_code, run.error, run.out)
    assert not any(c.is_git for c in run.calls) and not run.ran("pip install")


def test_missing_dataset_falls_back_to_git_only_with_a_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch)
    run = run_kernel(script, kaggle_root(tmp_path / "with"), monkeypatch, capfd)
    assert run.handed_over and run.recorded_commit == RENDERED, (run.exit_code, run.error, run.out)
    assert run.secret_reads == ["GH_TOKEN"] and any(c.is_git for c in run.calls)
    assert_token_never_shown(run)
    bare = run_kernel(script, kaggle_root(tmp_path / "without"), monkeypatch, capfd, token=None)
    assert bare.exit_code == 2 and not any(c.is_git for c in bare.calls) and not bare.ran("pip install")
    assert "no world2 source found" in bare.out


# --- real git, offline --------------------------------------------------------------------------------------------


def isolate_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty HOME whose global git configuration keeps credentials in a file (`credential.helper=store`), and no
    system configuration, so nothing here reads or writes the user's own credentials."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(
        "[credential]\n\thelper = store\n[user]\n\tname = t\n\temail = t@example.invalid\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(var, raising=False)
    return home


def credential_helper(script: str) -> str:
    for node in ast.parse(script).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CREDENTIAL_HELPER":
            return str(ast.literal_eval(node.value))
    raise AssertionError("run.py defines no CREDENTIAL_HELPER")


def test_real_git_helper_answers_from_the_environment_and_stores_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = isolate_git(tmp_path, monkeypatch)
    helper = credential_helper(render(tmp_path, monkeypatch, source="git"))
    query = "protocol=https\nhost=example.invalid\n\n"  # a host nobody holds a credential for
    found = "protocol=https\nhost=example.invalid\nusername=x-access-token\npassword=" + TOKEN + "\n\n"
    git = ["git", "-c", "credential.helper=", "-c", "credential.helper=" + helper, "credential"]
    env = dict(os.environ, WORLD2_GH_TOKEN=TOKEN, GIT_TERMINAL_PROMPT="0")
    fill = REAL_RUN([*git, "fill"], input=query, capture_output=True, text=True, env=env, check=True)
    assert f"password={TOKEN}" in fill.stdout.splitlines() and "username=x-access-token" in fill.stdout
    REAL_RUN([*git, "approve"], input=found, capture_output=True, text=True, env=env, check=True)
    assert not (home / ".git-credentials").exists(), "the token was stored by a configured helper"
    # the control: without the reset, the configured `store` helper does write it
    REAL_RUN(["git", "credential", "approve"], input=found, capture_output=True, text=True, env=env, check=True)
    assert (home / ".git-credentials").exists()


@pytest.mark.slow  # about 1.0 to 1.1 s of git processes (ADR-040's 1 s rule)
def test_real_git_checks_out_the_rendered_commit_and_keeps_no_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    home = isolate_git(tmp_path, monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    (work / "pyproject.toml").write_text("[project]\nname = 'world2'\n")
    git = ["git", "-C", str(work)]
    REAL_RUN([*git, "init", "-q", "-b", "main"], check=True)
    REAL_RUN([*git, "add", "pyproject.toml"], check=True)
    REAL_RUN([*git, "commit", "-qm", "one"], check=True)
    first = REAL_RUN([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    (work / "pyproject.toml").write_text("[project]\nname = 'world2'\nversion = '2'\n")
    REAL_RUN([*git, "commit", "-qam", "two"], check=True)  # the rendered commit is not the branch tip
    REAL_RUN(["git", "clone", "-q", "--bare", str(work), str(tmp_path / "remote.git")], check=True)
    script = render(tmp_path, monkeypatch, source="git", commit=first)
    script = script.replace(f'GIT_URL = "{GIT_URL}"', f'GIT_URL = "file://{tmp_path / "remote.git"}"')
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd, real_git=True)
    assert run.handed_over and run.recorded_commit == first, (run.exit_code, run.error, run.out, run.err)
    repo = root / "kaggle" / "tmp" / "src" / "world2"
    head = REAL_RUN(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert head.stdout.strip() == first
    config = (repo / ".git" / "config").read_text()
    assert TOKEN not in config and "credential" not in config
    assert not (home / ".git-credentials").exists()
    assert_token_never_shown(run)


# --- the dataset's COMMIT file ------------------------------------------------------------------------------------


def test_source_dataset_names_the_commit_it_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """COMMIT is the commit that was archived, even when WORLD2_COMMIT (which the manifests honour) says otherwise."""
    from world2.kaggle import cli

    isolate_git(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname = 'world2'\n")
    REAL_RUN(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    REAL_RUN(["git", "-C", str(repo), "add", "pyproject.toml"], check=True)
    REAL_RUN(["git", "-C", str(repo), "commit", "-qm", "one"], check=True)
    head = REAL_RUN(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    monkeypatch.setenv("WORLD2_COMMIT", OTHER)
    monkeypatch.setattr(cli, "repo_root", lambda: repo)
    uploads: list[tuple[Path, str]] = []
    monkeypatch.setattr(cli, "dataset_version", lambda folder, slug, *_a, **_k: uploads.append((folder, slug)))
    tgz = cli.src_dataset("tester", build=tmp_path / "build")
    assert (tmp_path / "build" / "COMMIT").read_text() == head.stdout
    assert uploads == [(tmp_path / "build", "world2-src")]
    with tarfile.open(tgz) as t:
        assert "world2/pyproject.toml" in t.getnames()
