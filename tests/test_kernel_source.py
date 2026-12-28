"""The source step of a rendered kernel (`kaggle/templates/run.py.j2`).

In these runs a dummy GitHub token is not found in the kernel log, a command line the kernel runs, an exception,
the environment of a process the kernel starts other than git, or a file under the test's Kaggle folders; and the
commit a stage records is git's own HEAD on the git path and what the dataset's COMMIT file declares on the dataset
path. The rendered `run.py` runs in this process with Kaggle's folders moved under ``tmp_path``, a fake
`kaggle_secrets` holding a dummy token and every external process mocked, up to the point where the script hands
over to the GPU stack (or, with ``through_stage``, up to the stage command). The tests marked "real git" run git
itself, offline, against a local repository, a closed loopback port and an isolated git configuration. No test
runs an authenticated clone, so none shows what git and the processes git starts do with the token over a real
connection.
"""

from __future__ import annotations

import io
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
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
# what a kernel session's environment could hold: git's tracing, which prints the variables it names
TRACING = {
    "GIT_TRACE": "1",
    "GIT_TRACE2": "1",
    "GIT_TRACE2_EVENT": "1",
    "GIT_TRACE2_ENV_VARS": "WORLD2_GH_TOKEN",
    "GIT_TRACE_CURL": "1",
    "GIT_TRACE_REDACT": "0",
    "GIT_CURL_VERBOSE": "1",
}


class HandOverError(Exception):
    """Raised by the patched `kaggle_env`: the script got past its source step."""


@dataclass
class Call:
    cmd: str | list[str]
    env: dict[str, str]  # the environment the process gets: its own, or the kernel's when none is given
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

    @property
    def repo(self) -> Path:
        """The source folder the run installed with pip."""
        pip = [c.text for c in self.calls if "pip install" in c.text]
        assert pip, "the run installed nothing"
        return Path(shlex.split(pip[0])[-1])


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


PYPROJECT = b"[project]\nname = 'world2'\n"


def put_dataset(
    root: Path,
    commit: str | bytes | None,
    extracted: bool = False,
    archived: str | None = "",
    files: dict[str, bytes] | None = None,
    unnamed: tuple[str, ...] = (),
    slug: str = "world2-src",
) -> Path:
    """A world2-src dataset as `world2 kaggle src` writes it: world2-src.tgz with COMMIT beside it.

    ``archived`` is the commit the archive names in every member's pax ``comment``, as `git archive` writes it
    (`None`: no name; by default the one in COMMIT); ``files`` are the archived files under world2/ and
    ``unnamed`` adds files that name no commit; ``slug`` is the dataset's name under Kaggle's input folder."""
    ds = root / "kaggle" / "input" / "datasets" / "tester" / slug
    ds.mkdir(parents=True)
    if isinstance(commit, bytes):
        (ds / "COMMIT").write_bytes(commit)
    elif commit is not None:
        (ds / "COMMIT").write_text(commit + "\n")
    if archived == "":
        archived = commit if isinstance(commit, str) else None
    files = {"pyproject.toml": PYPROJECT} if files is None else files
    if extracted:  # as if Kaggle had unpacked the archive one level down
        for name, data in files.items():
            (ds / "world2-src" / "world2" / name).parent.mkdir(parents=True, exist_ok=True)
            (ds / "world2-src" / "world2" / name).write_bytes(data)
        return ds
    with tarfile.open(ds / "world2-src.tgz", "w:gz") as t:
        named = {"comment": archived} if archived else {}
        d = tarfile.TarInfo("world2")
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        d.pax_headers = dict(named)
        t.addfile(d)
        for name, data in [*files.items(), *((n, b"") for n in unnamed)]:
            f = tarfile.TarInfo(f"world2/{name}")
            f.size = len(data)
            f.pax_headers = {} if name in unnamed else dict(named)
            t.addfile(f, io.BytesIO(data))
    return ds


def source_tree(run: Run) -> dict[str, bytes]:
    """Every file under the folder that holds the source pip installed (the run's own scratch folder)."""
    src = run.repo.parent
    return {str(p.relative_to(src)): p.read_bytes() for p in sorted(src.rglob("*")) if p.is_file()}


def unpacked(root: Path) -> list[Path]:
    """Every world2/ source folder under Kaggle's scratch folder."""
    return sorted((root / "kaggle" / "tmp").glob("*/world2"))


def run_kernel(
    script: str,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    *,
    token: str | None = TOKEN,
    git_fails: str = "",
    git_says: str = "",
    head: str = RENDERED,
    real_git: bool = False,
    through_stage: bool = False,
) -> Run:
    """Run the rendered script with Kaggle's folders under ``root`` until it hands over to the GPU stack.

    ``token=None`` means no GH_TOKEN secret; ``git_fails`` names the git command that exits 128; ``git_says`` is
    what every mocked git writes to its stderr (into the kernel log, unless the kernel captures it); ``head`` is
    what `git rev-parse HEAD` answers; ``real_git`` runs git itself instead of the mock; ``through_stage`` stubs
    the GPU stack and runs on to the (mocked) stage command and the script's exit."""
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
        call = Call(cmd, dict(kw.get("env") or os.environ), bool(kw.get("shell")))
        calls.append(call)
        if real_git and call.is_git:
            return REAL_RUN(cmd, *args, **kw)
        rc, out, err = 0, "", ""
        if call.is_git and git_fails and f" {git_fails} " in f" {call.text} ":
            rc = 128
        elif call.is_git and "rev-parse" in call.text:
            out = head + "\n"
        elif call.is_git and "clone" in call.cmd:
            Path(call.cmd[-1]).mkdir(parents=True)  # as git does; it fails on a folder that is not empty
        if call.is_git and git_says:
            if kw.get("capture_output") or kw.get("stderr") == subprocess.PIPE:
                err = git_says
            else:  # git's stderr is the kernel's: it goes straight to the log
                os.write(2, git_says.encode())
        if kw.get("check") and rc:
            raise subprocess.CalledProcessError(rc, cmd)
        text_mode = kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")
        return subprocess.CompletedProcess(
            cmd, rc, stdout=out if text_mode else out.encode(), stderr=err if text_mode else err.encode()
        )

    def handed_over(*_a: Any, **_k: Any) -> None:
        raise HandOverError

    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=UserSecretsClient))
    monkeypatch.setattr(subprocess, "run", fake_run)
    if through_stage:
        monkeypatch.setattr(bootstrap, "kaggle_env", lambda *_a, **_k: None)
        monkeypatch.setattr(bootstrap, "install_gpu_stack", lambda *_a, **_k: "stubbed by the test")
        monkeypatch.chdir(root)  # the script changes into its source folder; the test's folder comes back after
    else:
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
            assert TOKEN not in c.env.values(), f"a non-git process got the token: {c.text}"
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
    assert run.repo.parent.parent == root / "kaggle" / "tmp" and (run.repo / "pyproject.toml").is_file()
    assert run.ran("pip install") and run.recorded_commit == RENDERED
    assert_token_never_shown(run)


@pytest.mark.parametrize("second", ["tgz", "extracted"])
def test_two_mounted_sources_stop_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], second: str
) -> None:
    """Whole-branch review, P2-2: the kernel took the first world2 source it found under Kaggle's input folder, in
    the order of the mount names, so a second mounted dataset that holds a source could run in place of the pinned
    world2-src. Mounted sources that name different commits stop the kernel before anything is unpacked or
    installed, and the log names both."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    pinned = put_dataset(root, RENDERED)
    other = put_dataset(root, OTHER, extracted=second == "extracted", slug="another-src")
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert "more than one world2 source" in run.out and str(pinned) in run.out and str(other) in run.out
    assert not run.ran("pip install") and run.recorded_commit is None and unpacked(root) == []
    assert run.secret_reads == [] and not any(c.is_git for c in run.calls)


def test_two_mounts_of_one_commit_are_one_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The refusal is for sources that name different commits. One dataset that Kaggle shows under a second path
    (here a link), or a second dataset of the same commit, is one source: the kernel runs and records it."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    pinned = put_dataset(root, OTHER)
    (pinned.parent / "linked-src").symlink_to(pinned, target_is_directory=True)
    put_dataset(root, OTHER, slug="copy-src")
    run = run_kernel(script, root, monkeypatch, capfd, through_stage=True)
    assert run.exit_code == 0 and not run.error, (run.exit_code, run.error, run.out)
    assert "more than one world2 source" not in run.out
    assert run.recorded_commit == OTHER and run.secret_reads == []


def test_a_second_source_of_no_named_commit_stops_the_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Every mounted source is asked for its commit, so one without a COMMIT file stops the kernel even when the
    pinned dataset comes first by name (before, only the first was read). The log names the folder that lacks it."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, RENDERED)
    nameless = put_dataset(root, None, slug="zz-src")
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert f"{nameless} has no COMMIT file" in run.out
    assert not run.ran("pip install") and run.recorded_commit is None and unpacked(root) == []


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


@pytest.mark.parametrize("content", [None, "", "unknown", "1234567", RENDERED.upper(), b"\xff\xfe"])
def test_dataset_without_a_valid_commit_stops_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], content: str | bytes | None
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, content, archived=RENDERED)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert "COMMIT" in run.out and "make kaggle-src" in run.out
    assert run.secret_reads == []


@pytest.mark.parametrize(
    ("archived", "unnamed"),
    [(OTHER, ()), (None, ()), (RENDERED, ("added-later.py",))],
    ids=["another-commit", "no-commit", "a-member-without-one"],
)
def test_archive_that_does_not_name_the_commit_file_s_commit_stops_before_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    archived: str | None,
    unnamed: tuple[str, ...],
) -> None:
    """`git archive` names the commit it archived in the tgz and `world2 kaggle src` writes COMMIT from the same
    SHA, so a tgz that names another commit, none, or not on every file, is not the source COMMIT names."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, RENDERED, archived=archived, unnamed=unnamed)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert "make kaggle-src" in run.out and RENDERED in run.out
    assert unpacked(root) == [], "the archive was unpacked before the check"
    assert run.secret_reads == []


@pytest.mark.parametrize("extracted", [False, True], ids=["tgz", "extracted"])
def test_a_second_run_installs_only_the_new_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], extracted: bool
) -> None:
    """A source folder an earlier run left behind (a reused session) does not mix into this run's source."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, OTHER, extracted, files={"pyproject.toml": b"# old\n", "stale.py": b"# old\n"})
    first = run_kernel(script, root, monkeypatch, capfd)
    assert first.handed_over and first.recorded_commit == OTHER, (first.exit_code, first.error, first.out)
    shutil.rmtree(root / "kaggle" / "input" / "datasets")
    put_dataset(root, RENDERED, extracted, files={"pyproject.toml": PYPROJECT})
    second = run_kernel(script, root, monkeypatch, capfd)
    assert second.handed_over and second.recorded_commit == RENDERED, (second.exit_code, second.error, second.out)
    assert source_tree(second) == {"world2/pyproject.toml": PYPROJECT}
    assert second.repo != first.repo and second.repo.parent.parent == root / "kaggle" / "tmp"


@pytest.mark.parametrize("source", ["tgz", "extracted", "git"])
def test_a_folder_at_the_old_fixed_path_is_left_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], source: str
) -> None:
    """The kernel makes a new scratch folder of its own for the source and removes nothing that exists, so other
    work a reused session keeps at /kaggle/tmp/src (the folder earlier kernels emptied) survives the run."""
    script = render(tmp_path, monkeypatch, source="git" if source == "git" else "dataset")
    root = kaggle_root(tmp_path)
    other = root / "kaggle" / "tmp" / "src"
    (other / "world2").mkdir(parents=True)
    (other / "notes.txt").write_text("unrelated work\n")
    (other / "world2" / "pyproject.toml").write_text("# not this run's source\n")
    if source != "git":
        put_dataset(root, RENDERED, extracted=source == "extracted")
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over and run.recorded_commit == RENDERED, (run.exit_code, run.error, run.out)
    assert (other / "notes.txt").read_text() == "unrelated work\n"
    assert (other / "world2" / "pyproject.toml").read_text() == "# not this run's source\n"
    assert run.repo.parent != other and run.repo.parent.parent == root / "kaggle" / "tmp"


def test_without_kaggle_s_scratch_folder_the_source_goes_to_a_new_temporary_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    (root / "kaggle" / "tmp").rmdir()
    system_tmp = tmp_path / "system-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
    put_dataset(root, RENDERED)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over and run.recorded_commit == RENDERED, (run.exit_code, run.error, run.out)
    assert run.repo.parent.parent == system_tmp and run.repo.parent.name.startswith("world2-src-")
    assert source_tree(run) == {"world2/pyproject.toml": PYPROJECT}


def test_extracted_dataset_reads_the_commit_above_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, OTHER, extracted=True)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over, (run.exit_code, run.error, run.out)
    assert run.recorded_commit == OTHER and run.secret_reads == []


@pytest.mark.parametrize(
    "content", [None, "unknown", RENDERED[:12], b"\xff\xfe"], ids=["missing", "word", "short", "bytes"]
)
def test_extracted_dataset_without_a_valid_commit_stops_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], content: str | bytes | None
) -> None:
    """An extracted world2/ folder carries no commit of its own, so without a valid COMMIT above it the kernel
    stops (the valid case is the test above)."""
    script = render(tmp_path, monkeypatch)
    root = kaggle_root(tmp_path)
    put_dataset(root, content, extracted=True)
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert "COMMIT" in run.out and "make kaggle-src" in run.out
    assert run.secret_reads == [] and unpacked(root) == []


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
        assert c.cmd[i - 1] == "-c" and c.cmd[i + 2].startswith("credential.https://github.com.helper=!")
    assert_token_never_shown(run)
    assert "source from git" in run.out


def test_git_output_reaches_the_log_with_the_token_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """git's stderr (here a line holding the token, as a trace of its environment would) is in the log, masked."""
    script = render(tmp_path, monkeypatch, source="git")
    said = f"fatal: something about {TOKEN} went wrong\n"
    run = run_kernel(script, kaggle_root(tmp_path), monkeypatch, capfd, git_fails="clone", git_says=said)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert "fatal: something about <GH_TOKEN> went wrong" in run.out
    assert_token_never_shown(run)


def test_a_token_goes_to_git_only_over_https(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    script = render(tmp_path, monkeypatch, source="git")
    script = script.replace(f'GIT_URL = "{GIT_URL}"', f'GIT_URL = "{GIT_URL.replace("https://", "http://")}"')
    run = run_kernel(script, kaggle_root(tmp_path), monkeypatch, capfd)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
    assert not any(c.is_git for c in run.calls) and not run.ran("pip install")
    assert "https" in run.out
    assert_token_never_shown(run)


def test_no_process_the_kernel_starts_but_git_gets_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """pip, the stage and every other process the kernel starts itself run without the token in their environment
    (the processes git starts, such as its credential helper, are not observed here), and the stage gets the commit
    of its source."""
    script = render(tmp_path, monkeypatch, source="git")
    run = run_kernel(script, kaggle_root(tmp_path), monkeypatch, capfd, through_stage=True)
    assert run.exit_code == 0 and not run.error, (run.exit_code, run.error, run.out)
    stage = [c for c in run.calls if "world2.kaggle.stage" in c.text]
    assert run.ran("pip install") and len(stage) == 1
    assert stage[0].env.get("WORLD2_COMMIT") == RENDERED
    assert_token_never_shown(run)


@pytest.mark.parametrize("fails", ["clone", "fetch", "checkout", "rev-parse"])
def test_git_failure_stops_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], fails: str
) -> None:
    """A failed clone (as when authentication fails), fetch, checkout or `rev-parse HEAD` ends the kernel before
    anything runs."""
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


@pytest.mark.parametrize("clone_fails", [False, True], ids=["public", "private"])
def test_git_source_without_a_token_clones_anonymously(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], clone_fails: bool
) -> None:
    """`--source git` with no GH_TOKEN secret tries a clone with no credential: a public repository is cloned; a
    private one fails at the clone (mocked here as git's exit 128), and the kernel stops with exit 2 before the
    install."""
    script = render(tmp_path, monkeypatch, source="git")
    run = run_kernel(
        script, kaggle_root(tmp_path), monkeypatch, capfd, token=None, git_fails="clone" if clone_fails else ""
    )
    assert run.secret_reads == ["GH_TOKEN"] and "no GH_TOKEN secret" in run.out
    git = [c for c in run.calls if c.is_git]
    assert git and git[0].cmd[:2] == ["git", "clone"] and GIT_URL in git[0].cmd
    for c in git:
        assert "WORLD2_GH_TOKEN" not in c.env and not any("credential" in a for a in c.cmd)
        assert c.env.get("GIT_TERMINAL_PROMPT") == "0"
    if clone_fails:
        assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out)
        assert len(git) == 1 and not run.ran("pip install") and run.recorded_commit is None
        assert "git clone" in run.out and "failed with exit code 128" in run.out
    else:
        assert run.handed_over and run.recorded_commit == RENDERED, (run.exit_code, run.error, run.out)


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


def test_real_git_helper_gives_the_token_to_the_git_host_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """git, run with the options and environment the kernel's clone gets, hands the token to github.com (the host
    of GIT_URL) and to no other host, with tracing on in the session does not write it to the stderr of `git
    credential`, and does not save it through the `store` helper the session's configuration names."""
    home = isolate_git(tmp_path, monkeypatch)
    for name, value in TRACING.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("SSH_ASKPASS", raising=False)  # a prompt program would be asked about the other host
    run = run_kernel(render(tmp_path, monkeypatch, source="git"), kaggle_root(tmp_path), monkeypatch, capfd)
    clone = next(c for c in run.calls if c.is_git and "clone" in c.cmd)
    git = list(clone.cmd[: clone.cmd.index("clone")])  # git and the options the kernel gives it

    def credential(action: str, host: str, extra: str = "") -> subprocess.CompletedProcess[str]:
        query = f"protocol=https\nhost={host}\n{extra}\n"
        return REAL_RUN([*git, "credential", action], input=query, capture_output=True, text=True, env=clone.env)

    github = credential("fill", "github.com")
    assert github.returncode == 0 and f"password={TOKEN}" in github.stdout.splitlines(), github.stderr
    assert TOKEN not in github.stderr, "git printed the token"
    other = credential("fill", "other.example")
    assert other.returncode != 0 and TOKEN not in other.stdout + other.stderr, "another host got the token"
    found = f"username=x-access-token\npassword={TOKEN}\n"
    assert credential("approve", "github.com", found).returncode == 0
    assert not (home / ".git-credentials").exists(), "the token was stored by a configured helper"
    # the control: git as configured in this session does store what it is given
    REAL_RUN(
        ["git", "credential", "approve"],
        input=f"protocol=https\nhost=github.com\n{found}\n",
        text=True,
        capture_output=True,
        check=True,
    )
    assert (home / ".git-credentials").exists()


def test_real_git_error_reaches_the_log_without_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A clone that fails (here: nothing listens on the loopback port it names, so no request leaves the
    machine and nothing is authenticated) stops the kernel with git's own message in the log and no token in it,
    with tracing on in the session's environment and in the user's git configuration."""
    home = isolate_git(tmp_path, monkeypatch)
    trace = tmp_path / "trace2.json"
    with (home / ".gitconfig").open("a") as f:
        f.write(f"[trace2]\n\teventTarget = {trace}\n\tenvVars = WORLD2_GH_TOKEN\n")
    for name, value in TRACING.items():
        monkeypatch.setenv(name, value)
    with socket.socket() as s:  # a port that was free a moment ago; closed, so a connection is refused
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = render(tmp_path, monkeypatch, source="git")
    script = script.replace(f'GIT_URL = "{GIT_URL}"', f'GIT_URL = "https://127.0.0.1:{port}/world2"')
    root = kaggle_root(tmp_path)
    run = run_kernel(script, root, monkeypatch, capfd, real_git=True)
    assert run.exit_code == 2 and not run.error, (run.exit_code, run.error, run.out, run.err)
    assert not run.ran("pip install") and run.recorded_commit is None
    assert_token_never_shown(run)
    assert "unable to access" in run.out, "git's own error is not in the log"
    assert not trace.exists() or TOKEN not in trace.read_text(), "git's configured trace holds the token"
    assert not (home / ".git-credentials").exists()


def test_real_git_checks_out_the_rendered_commit_into_a_fresh_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """git puts exactly the rendered commit in the run's new source folder, also when a checkout an earlier run left
    behind was changed. The remote is a local file:// one, so no token is used (it goes to git over https only)."""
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
    repos: list[Path] = []
    for attempt in ("first run", "second run after a changed checkout"):
        run = run_kernel(script, root, monkeypatch, capfd, token=None, real_git=True)
        assert run.handed_over and run.recorded_commit == first, (attempt, run.exit_code, run.error, run.out)
        repo = run.repo
        assert repo not in repos and repo.parent.parent == root / "kaggle" / "tmp"
        repos.append(repo)
        head = REAL_RUN(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        assert head.stdout.strip() == first
        status = REAL_RUN(
            ["git", "-C", str(repo), "status", "--porcelain", "--ignored"], capture_output=True, text=True, check=True
        )
        assert status.stdout == "", (attempt, status.stdout)
        assert (repo / "pyproject.toml").read_text() == "[project]\nname = 'world2'\n"
        config = (repo / ".git" / "config").read_text()
        assert "credential" not in config
        (repo / "pyproject.toml").write_text("# changed by an earlier run\n")
        (repo / "stale.py").write_text("# left by an earlier run\n")
    assert not (home / ".git-credentials").exists()


# --- the dataset's COMMIT file ------------------------------------------------------------------------------------


def test_source_dataset_names_the_commit_it_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """COMMIT is the commit that was archived, even when WORLD2_COMMIT (which the manifests honour) says otherwise,
    the archive names it too, and a kernel takes the dataset as it is made and records that commit."""
    from world2.kaggle import cli

    isolate_git(tmp_path, monkeypatch)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_bytes(PYPROJECT)
    REAL_RUN(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    REAL_RUN(["git", "-C", str(repo), "add", "pyproject.toml"], check=True)
    REAL_RUN(["git", "-C", str(repo), "commit", "-qm", "one"], check=True)
    head = REAL_RUN(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    script = render(tmp_path, monkeypatch, commit=head.stdout.strip())
    monkeypatch.setenv("WORLD2_COMMIT", OTHER)
    monkeypatch.setattr(cli, "repo_root", lambda: repo)
    uploads: list[tuple[Path, str]] = []
    monkeypatch.setattr(cli, "dataset_version", lambda folder, slug, *_a, **_k: uploads.append((folder, slug)))
    build = tmp_path / "build"
    tgz = cli.src_dataset("tester", build=build)
    assert (build / "COMMIT").read_text() == head.stdout
    assert uploads == [(build, "world2-src")]
    with tarfile.open(tgz) as t:
        assert "world2/pyproject.toml" in t.getnames()
        assert {m.pax_headers.get("comment") for m in t.getmembers()} == {head.stdout.strip()}
    root = kaggle_root(tmp_path)
    shutil.copytree(build, root / "kaggle" / "input" / "datasets" / "tester" / "world2-src")
    run = run_kernel(script, root, monkeypatch, capfd)
    assert run.handed_over and run.recorded_commit == head.stdout.strip(), (run.exit_code, run.error, run.out)
    assert source_tree(run) == {"world2/pyproject.toml": PYPROJECT}


# --- the git URL ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("account", "stage", "expected"),
    [
        (None, None, GIT_URL),
        ("https://git.example.invalid/account/world2", None, "https://git.example.invalid/account/world2"),
        (
            "https://git.example.invalid/account/world2",
            "https://git.example.invalid/stage/world2",
            "https://git.example.invalid/stage/world2",
        ),
    ],
    ids=["default", "account-file", "stage-file-over-account-file"],
)
def test_git_url_comes_from_the_account_file_then_the_stage_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, account: str | None, stage: str | None, expected: str
) -> None:
    """`git_url` in configs/kaggle/kaggle.yaml (the file the runbook names) reaches the kernel, a stage file
    overrides it, and without either the kernel gets the built-in URL."""
    from world2.kaggle import cli

    real = cli.repo_root()
    fake = tmp_path / "repo"
    shutil.copytree(real / "kaggle" / "templates", fake / "kaggle" / "templates")
    (fake / "configs" / "kaggle").mkdir(parents=True)
    (fake / "configs" / "kaggle" / "kaggle.yaml").write_text(
        "user: tester\n" + (f"git_url: {account}\n" if account else "")
    )
    if stage:
        (fake / "configs" / "kaggle" / "rollouts.yaml").write_text(f"git_url: {stage}\n")
    monkeypatch.setattr(cli, "repo_root", lambda: fake)
    monkeypatch.setenv("WORLD2_COMMIT", RENDERED)
    monkeypatch.delenv("WORLD2_KAGGLE_USER", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    assert cli.stage_kaggle_config("rollouts").get("git_url", GIT_URL) == expected
    folder = cli.render_kernel("rollouts", "simroom", source="git", out_root=tmp_path / "kernels")
    assert f'GIT_URL = "{expected}"' in (folder / "run.py").read_text()
