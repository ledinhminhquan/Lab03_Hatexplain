"""Build the submission archive ``[Group-ID].zip`` that the assignment asks for (its section 4; rulings R-P54,
R-P61(f) and R-P63 of the phase-2 plan).

The archive is ``<out>/[<group id>].zip`` (``<out>/<group id>.zip`` with ``--no-brackets``); ``<out>`` defaults to
the repository's ``dist/``, which git ignores. It holds:

- ``code/``: ``git archive`` of HEAD, beside three files that the packaging writes:
  - ``code/SUBMISSION_INFO.txt``, in Vietnamese and English (``submission_info``): HEAD's full hash, date, subject and
    branch (a commit cannot hold its own hash), the build date, the archive's layout, the video, the data sources with
    the README sections that download them (``README_SECTIONS``), and a note that ``HISTORY.txt`` lists every commit;
  - ``code/HISTORY.txt``: ``git log --format='%H %ad %s' --date=iso-strict HEAD``, oldest first;
  - with ``--with-bundle``, ``code/history.bundle``: a git bundle of HEAD's history (about 125 MB at the final commit:
    it holds the history of the copies in ``results/``), so that ``git clone history.bundle`` resolves every commit of
    this repository that the report names;
- the report PDF at the root, ``HateXplain_Lab03_report.pdf``;
- the video at the root: the file of ``--video-file``, or else ``VIDEO_LINK.txt``, which holds the link of
  ``--video-url`` (or says that the video is pending: only ``--allow-pending`` builds without a video).

Every file comes from HEAD (``git archive``, ``git cat-file``), never from the working tree; the repository is the git
checkout that holds the current folder.

Each refusal prints one line on stderr that says what to do, writes nothing and exits with code 1:

- a group id with a character other than an ASCII letter, a digit, ``-`` or ``_``;
- no video, unless ``--allow-pending`` (the video is a team item); a ``--video-url`` that is not a web link (``http://``
  or ``https://``, a host, no blank: a link that does not open costs the grade); a ``--video-file`` that is not a
  file;
- a current folder outside a git checkout;
- an archive that exists, unless ``--force``;
- a working tree that differs from HEAD (``git status --porcelain`` lists a tracked file);
- a stale PDF (``check_pdf``): the last commit of ``report/HateXplain_Lab03_report.pdf`` does not contain the last
  commit of a file that the PDF is built from (``report_sources``), as ``git merge-base --is-ancestor`` decides (not the
  commit dates, which can tie); the message names the newest such file. A HEAD without the PDF is refused too;
- a pending item of HEAD, unless ``--allow-pending``: a ``\\pending{...}`` of its report, or a team marker ("nhóm
  điền") of its README.md, report/README.md or docs/video/*.md (ruling RL-7), as ``scripts/report_tables.py
  --list-pending`` reads them; the message counts them by kind (BERT results, team). A ``\\pending{`` whose brace is
  not closed on its line is refused, whatever ``--allow-pending`` says, since nothing can count it; so is a ``.tex``
  file of the report or a team file that is not UTF-8 text.

The output: the archive's path, its size in MB and its number of files; with ``--allow-pending``, the count of the
pending items let through and the lack of a video; and a warning on stderr when the archive is over
``MOODLE_LIMIT_MB``, since Moodle's upload limit may refuse it.

Usage, from the repository: ``python scripts/package_submission.py --group-id ID [--no-brackets]
[--video-url URL | --video-file PATH] [--with-bundle] [--allow-pending] [--out DIR] [--force]``.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from hxrepro import paths
from hxrepro.cli import tolerant_console
from hxrepro.data import davidson, download, glove

PDF = "report/HateXplain_Lab03_report.pdf"
PDF_NAME = "HateXplain_Lab03_report.pdf"
CODE_DIR = "code"
INFO_FILE = "SUBMISSION_INFO.txt"
HISTORY_FILE = "HISTORY.txt"
BUNDLE_FILE = "history.bundle"
VIDEO_LINK_FILE = "VIDEO_LINK.txt"
#: What the PDF is built from: these files, every other .cls, .sty or .bst file under report/, and everything under
#: these folders (report/README.md is not a source).
SOURCE_FILES = ("report/main.tex", "report/references.bib", "report/ieeelite.bst")
SOURCE_SUFFIXES = (".cls", ".sty", ".bst")
SOURCE_DIRS = ("report/sections/", "report/generated/", "report/figures/")
#: Over this size (in MB of 10^6 bytes), Moodle's upload limit may refuse the archive.
MOODLE_LIMIT_MB = 100
GROUP_ID = re.compile(r"[A-Za-z0-9_-]+")
#: The sections of the README whose steps download the data (its headings).
README_SECTIONS = ("Dữ liệu", "Dataset mới: Davidson 2017 và đánh giá chéo")
VIDEO_LABEL = "Video của nhóm / The team's video:"


class Refusal(Exception):
    """A check that failed; its message is the line that says what to do."""


class Commit(NamedTuple):
    """HEAD: its full hash, author date (ISO 8601), subject, and branch (None when HEAD is detached)."""

    hash: str
    date: str
    subject: str
    branch: str | None


class Built(NamedTuple):
    """The archive written: its path, size in bytes and number of files; the summary of the pending items that
    ``--allow-pending`` let through (None if none) and whether it holds no video."""

    path: Path
    size: int
    files: int
    pending: str | None
    no_video: bool


# --- git --------------------------------------------------------------------------------------------------------------

def _run_git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), "--no-optional-locks", *args], capture_output=True)


def _git(repo: Path, *args: str) -> bytes:
    """The output of a git command that must succeed."""
    done = _run_git(repo, *args)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.decode('utf8', 'replace').strip()}")
    return done.stdout


def _text(repo: Path, *args: str) -> str:
    return _git(repo, *args).decode("utf8")


def repository(folder: Path) -> Path:
    """The top folder of the git checkout that holds ``folder``."""
    try:
        done = _run_git(folder, "rev-parse", "--show-toplevel")
    except OSError as err:  # no git program: nothing below could run either
        raise Refusal("this needs the git program, and it cannot be run here: install git, then run this again") \
            from err
    if done.returncode:
        raise Refusal(f"{folder} is not inside a git checkout: run this from the repository's folder")
    return Path(done.stdout.decode("utf8").strip())


def head_commit(repo: Path) -> Commit:
    """HEAD of ``repo``: its hash, author date and subject as ``HISTORY.txt`` gives them, and its branch."""
    full_hash, date, subject = _text(repo, "log", "-1", "--format=%H%n%ad%n%s", "--date=iso-strict",
                                     "HEAD").split("\n")[:3]
    branch = _run_git(repo, "symbolic-ref", "--short", "-q", "HEAD").stdout.decode("utf8").strip()
    return Commit(full_hash, date, subject, branch or None)


def _is_ancestor(repo: Path, commit: str, descendant: str) -> bool:
    """Whether ``descendant`` contains ``commit`` (``git merge-base --is-ancestor``; a commit contains itself)."""
    done = _run_git(repo, "merge-base", "--is-ancestor", commit, descendant)
    if done.returncode not in (0, 1):
        raise RuntimeError(f"git merge-base --is-ancestor: {done.stderr.decode('utf8', 'replace').strip()}")
    return done.returncode == 0


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


# --- checks -----------------------------------------------------------------------------------------------------------

def check_clean(repo: Path) -> None:
    """Refuse a working tree in which ``git status --porcelain`` lists a tracked file (untracked files do not count)."""
    changed = _text(repo, "status", "--porcelain", "--untracked-files=no").splitlines()
    if changed:
        raise Refusal(f"the working tree differs from HEAD ({_count(len(changed), 'tracked file')}, the first "
                      f"{changed[0][3:]}): commit or stash the changes, then run this again")


def report_sources(files: Iterable[str]) -> list[str]:
    """The paths of ``files`` that the PDF is built from, sorted: ``SOURCE_FILES``, every ``SOURCE_SUFFIXES`` file
    under report/ and every file under ``SOURCE_DIRS``."""
    return sorted(path for path in files if path in SOURCE_FILES or path.startswith(SOURCE_DIRS)
                  or (path.startswith("report/") and path.endswith(SOURCE_SUFFIXES)))


def check_pdf(repo: Path, head: str) -> None:
    """Refuse a HEAD without the PDF, or a PDF whose last commit does not contain the last commit of each of its
    sources (``report_sources`` of HEAD's files). The message names the newest stale source: the one whose last commit
    comes first in ``git rev-list --topo-order`` (children before parents; dates play no part)."""
    if _run_git(repo, "cat-file", "-e", f"{head}:{PDF}").returncode:  # rev-list would give the commit that removed it
        raise Refusal(f"{PDF} is not in HEAD: compile the report (report/README.md) and commit the PDF")
    pdf_commit = _text(repo, "rev-list", "-1", head, "--", PDF).strip()
    sources = report_sources(_text(repo, "ls-tree", "-r", "-z", "--name-only", head, "report/").split("\0"))

    def last_commit(path: str) -> str:
        return _text(repo, "rev-list", "-1", head, "--", path).strip()

    def in_pdf_commit(commit: str) -> bool:
        return _is_ancestor(repo, commit, pdf_commit)

    with ThreadPoolExecutor() as pool:  # one git process per file, in parallel: a git process starts slowly
        last = dict(zip(sources, pool.map(last_commit, sources), strict=True))
        commits = sorted(set(last.values()))
        contained = dict(zip(commits, pool.map(in_pdf_commit, commits), strict=True))
    stale = [path for path in sources if not contained[last[path]]]
    if stale:
        order = {commit: i for i, commit in enumerate(_text(repo, "rev-list", "--topo-order", head).split())}
        newest = min(stale, key=lambda path: (order[last[path]], path))
        others = f" (and {_count(len(stale) - 1, 'other source')})" if len(stale) > 1 else ""
        raise Refusal(f"the report PDF is stale: {newest}{others} changed in {last[newest][:7]}, which the PDF's "
                      f"last commit {pdf_commit[:7]} does not contain: recompile the report (report/README.md) and "
                      "commit the PDF")


@cache
def _report_tables():
    """``scripts/report_tables.py`` (its ``list_pending`` and ``pending_lines``), loaded once from this script's
    folder under a name of its own, registered only while it runs."""
    name = "_package_submission_report_tables"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name("report_tables.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


def _is_utf8(path: Path) -> bool:
    try:
        path.read_bytes().decode("utf8")
    except UnicodeDecodeError:
        return False
    return True


def pending_items(repo: Path, head: str) -> tuple[list, list]:
    """The pending items of ``head`` (never of the working tree), as ``scripts/report_tables.py --list-pending`` lists
    them: the ``\\pending{...}`` of its report (``list_pending`` of its ``.tex`` files) and the team markers of its
    other files (``team_markers`` of README.md, report/README.md and docs/video/*.md: ``TEAM_FILES``; ruling RL-7), read
    from the ``.md`` files of ``head`` (all of them; ``team_markers`` alone picks the ones of ``TEAM_FILES``, whose
    patterns all name ``.md`` files, as a test pins) and the ``.tex`` files of its report, written to a temporary
    folder. A ``\\pending{`` whose brace is not closed on its line is a ``Refusal``, and so is a file of either kind
    that is not UTF-8 text."""
    tables = _report_tables()
    files = _text(repo, "ls-tree", "-r", "-z", "--name-only", head).split("\0")
    wanted = [path for path in files if path.endswith(".md") or (path.startswith("report/") and path.endswith(".tex"))]
    with tempfile.TemporaryDirectory(prefix="package_submission_") as tmp:
        report = Path(tmp) / "report"
        report.mkdir()
        if wanted:  # the paths as they are, no pathspec magic or glob of git's
            tar = _git(repo, "--literal-pathspecs", "archive", "--format=tar", head, "--", *wanted)
            with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
                for member in archive.getmembers():
                    if member.isfile():
                        target = Path(tmp, member.name)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.extractfile(member).read())
        try:
            return tables.list_pending(report), tables.team_markers(Path(tmp))
        except UnicodeDecodeError as err:  # a file read that is not UTF-8: its own remedy, not the brace's
            read = [*report.rglob("*.tex"), *(path for pattern in tables.TEAM_FILES
                                              for path in Path(tmp).glob(pattern))]
            bad = sorted({path.relative_to(tmp).as_posix() for path in read if path.is_file() and not _is_utf8(path)})
            raise Refusal(f"HEAD's {', '.join(bad) or 'report/ or a team file'} is not UTF-8 text: save it as UTF-8, "
                          "commit the fix, then run this again") from err
        except ValueError as err:  # "<file>:<line>: \pending{ without its closing brace on the same line"
            raise Refusal(f"HEAD's report/{err}: close it on that line, commit the fix, then run this again") from err


# --- contents ---------------------------------------------------------------------------------------------------------

def submission_info(archive_name: str, head: Commit, built_at: str, *, bundle: bool, video_url: str | None,
                    video_file: str | None, pending: str | None) -> str:
    """``code/SUBMISSION_INFO.txt``: in Vietnamese, then in English. ``pending``: the summary of the pending items
    that ``--allow-pending`` let through, if any; with it or without a video, the file says that the archive is a dry
    run, not the submission."""
    code = f"{CODE_DIR}/"
    rows = [(code, f"mã nguồn; {code}README.md hướng dẫn cài đặt và chạy",
             f"the code; {code}README.md explains how to install and run it"),
            (code + INFO_FILE, "tệp này", "this file"),
            (code + HISTORY_FILE, "mọi commit của nhánh (hash, ngày, tiêu đề), cũ nhất trước",
             "every commit of the branch (hash, date, subject), oldest first")]
    if bundle:
        rows.append((code + BUNDLE_FILE, f"git bundle của toàn bộ lịch sử đó (git clone {BUNDLE_FILE})",
                     f"a git bundle of that whole history (git clone {BUNDLE_FILE})"))
    rows.append((PDF_NAME, "báo cáo (mẫu hội nghị IEEE)", "the report (IEEE conference template)"))
    rows.append((video_file, "video", "the video") if video_file else
                (VIDEO_LINK_FILE, "link của video", "the video's link"))
    width = max(len(row[0]) for row in rows) + 3
    layout_vi = [f"  {name:<{width}}{vi}" for name, vi, _ in rows]
    layout_en = [f"  {name:<{width}}{en}" for name, _, en in rows]
    no_video = not (video_url or video_file)
    if video_file:
        video_vi, video_en = f"tệp {video_file} ở gốc tệp nén", f"the file {video_file} at the archive's root"
    else:
        video_vi, video_en = video_url or "chưa có (mục của nhóm)", video_url or "not given yet (a team item)"
    hatexplain = [download.BASE_URL + name for name in download.SHA256]
    sources = [f"  HateXplain (Mathew et al., AAAI 2021): {hatexplain[0]}",
               *(f"  {'':38} {url}" for url in hatexplain[1:]),
               f"  Davidson et al. (ICWSM 2017):          {davidson.URL}",
               f"  GloVe 840B:                            {glove.URL}"]
    data, davidson_section = README_SECTIONS
    vietnamese = [
        "== Tiếng Việt ==",
        "",
        f"Thư mục {code} của {archive_name} là bản git archive của commit dưới đây, cùng các tệp mà bước",
        "đóng gói (scripts/package_submission.py) thêm vào. Một commit không thể chứa hash của chính nó, nên tệp này",
        "ghi commit đó.",
        "",
        f"Commit: {head.hash}",
        f"Ngày của commit: {head.date}",
        f"Tiêu đề của commit: {head.subject}",
        f"Nhánh: {head.branch or '(HEAD tách rời, không ở nhánh nào)'}",
        f"Ngày đóng gói: {built_at}",
        "",
        f"Bố cục của {archive_name}:",
        *layout_vi,
        "",
        f"Video: {video_vi}",
        "",
        f"Dữ liệu không nằm trong tệp nén. Các bước của {code}README.md tải chúng từ nguồn công khai đã ghim:",
        f'mục "{data}" (hx data; GloVe: hx data --glove) và',
        f'mục "{davidson_section}" (tệp CSV của Davidson et al., tải tay một lần).',
        *sources,
        "",
        f"Lịch sử: {code}{HISTORY_FILE} liệt kê mọi commit của nhánh kèm ngày, nên mỗi commit của repo này mà báo cáo",
        "nêu đều tra được ngày.",
        *([f"{code}{BUNDLE_FILE} chứa lịch sử đó: git clone {BUNDLE_FILE} tra được từng commit ấy."] if bundle else []),
    ]
    english = [
        "== English ==",
        "",
        f"The folder {code} of {archive_name} is the git archive of the commit below, with the files that the",
        "packaging step (scripts/package_submission.py) adds. A commit cannot hold its own hash, so this file",
        "records it.",
        "",
        f"Commit: {head.hash}",
        f"Commit date: {head.date}",
        f"Commit subject: {head.subject}",
        f"Branch: {head.branch or '(detached HEAD, on no branch)'}",
        f"Built: {built_at}",
        "",
        f"Layout of {archive_name}:",
        *layout_en,
        "",
        f"Video: {video_en}",
        "",
        f"The data are not in the archive: the steps of {code}README.md download them from their pinned public",
        f'sources, in section "{data}" (data: hx data, and hx data --glove for GloVe) and',
        f'in section "{davidson_section}" (the new dataset; its CSV file is downloaded by hand once).',
        *sources,
        "",
        f"History: {code}{HISTORY_FILE} lists every commit of the branch with its date, so that each commit of this",
        "repository that the report names can be dated.",
        *([f"{code}{BUNDLE_FILE} holds that history: git clone {BUNDLE_FILE} resolves each of those commits."] if bundle
          else []),
    ]
    missing = [(f"còn mục chờ: {pending}", f"still pending: {pending}")] if pending else []
    if no_video:
        missing.append(("chưa có video", "no video"))
    if missing:  # a dry run: say so where a reader of the archive looks first
        vietnamese += ["", "Bản chạy thử (--allow-pending), không phải bản nộp:", *_items(vi for vi, _ in missing)]
        english += ["", "A dry run (--allow-pending), not the submission:", *_items(en for _, en in missing)]
    return "\n".join([f"{archive_name}: SUBMISSION_INFO", "", *vietnamese, "", *english]) + "\n"


def _items(texts: Iterable[str]) -> list[str]:
    """``texts`` as a list: a dash before each, a semicolon after each but the last, which ends with a full stop."""
    texts = list(texts)
    return [f"  - {text}{';' if i < len(texts) - 1 else '.'}" for i, text in enumerate(texts)]


def web_link(url: str) -> bool:
    """Whether ``url`` is a web link: an ``http://`` or ``https://`` address (in any case) with a host and no blank."""
    try:
        parts = urlsplit(url)
    except ValueError:  # e.g. a "[" of an IPv6 host left open
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.hostname) and not any(c.isspace() for c in url)


def video_link(video_url: str | None) -> str:
    """``VIDEO_LINK.txt``: the link, or the note that the video is pending."""
    return f"{VIDEO_LABEL}\n{video_url or '[pending: team] chưa có link video / no video link yet'}\n"


def write_bundle(repo: Path, head: Commit, path: Path) -> None:
    """A git bundle of HEAD's history at ``path``, with HEAD's branch, so that ``git clone`` checks the branch out."""
    _git(repo, "bundle", "create", str(path), "HEAD", *([f"refs/heads/{head.branch}"] if head.branch else []))
    heads = dict(reversed(line.split(" ", 1)) for line in _text(repo, "bundle", "list-heads", str(path)).splitlines())
    if heads.get("HEAD") != head.hash:
        raise RuntimeError("HEAD moved while the archive was being built: run this again")


def write_archive(target: Path, repo: Path, head: Commit, *, info: str, with_bundle: bool, video_url: str | None,
                  video_file: Path | None) -> None:
    """The archive at ``target``: ``git archive`` of HEAD under ``code/``, then the files that the packaging adds."""
    _git(repo, "archive", "--format=zip", f"--prefix={CODE_DIR}/", "-o", str(target), head.hash)
    with zipfile.ZipFile(target, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{CODE_DIR}/{INFO_FILE}", info.encode("utf8"))
        zf.writestr(f"{CODE_DIR}/{HISTORY_FILE}",
                    _git(repo, "log", "--reverse", "--format=%H %ad %s", "--date=iso-strict", head.hash))
        if with_bundle:
            with tempfile.TemporaryDirectory(prefix="package_submission_") as tmp:
                bundle = Path(tmp) / BUNDLE_FILE
                write_bundle(repo, head, bundle)
                zf.write(bundle, f"{CODE_DIR}/{BUNDLE_FILE}", compress_type=zipfile.ZIP_STORED)  # already packed
        zf.writestr(PDF_NAME, _git(repo, "cat-file", "blob", f"{head.hash}:{PDF}"))
        if video_file is not None:
            zf.write(video_file, video_file.name, compress_type=zipfile.ZIP_STORED)  # a video does not compress
        else:
            zf.writestr(VIDEO_LINK_FILE, video_link(video_url).encode("utf8"))


# --- the command ------------------------------------------------------------------------------------------------------

def package(folder: Path, group_id: str, *, no_brackets: bool = False, video_url: str | None = None,
            video_file: Path | None = None, with_bundle: bool = False, allow_pending: bool = False,
            out: Path | None = None, force: bool = False) -> Built:
    """Check, then write the archive of the checkout that holds ``folder``; ``Refusal`` (nothing written) when a check
    fails. The checks are the module's refusals, in that order."""
    if not GROUP_ID.fullmatch(group_id):
        raise Refusal(f"--group-id {group_id!r} holds a character other than an ASCII letter, a digit, '-' or '_': "
                      "give the group's id with those only")
    video_url = (video_url or "").strip() or None
    if video_url is None and video_file is None and not allow_pending:
        raise Refusal("no video: give --video-url URL or --video-file PATH (or --allow-pending, for a dry run "
                      "without it)")
    if video_url is not None and not web_link(video_url):
        raise Refusal(f"--video-url {video_url!r} is not a web link: give the video's whole address, which starts "
                      "with https:// (or http://)")
    if video_file is not None and not video_file.is_file():
        raise Refusal(f"--video-file {video_file} is not a file: give the path of the video")
    repo = repository(folder)
    # Absolute: git runs at the repository's top (git -C) and would read a relative path from there, while Python
    # reads it from the current folder.
    out = (Path(out) if out is not None else repo / "dist").absolute()
    archive = out / (f"{group_id}.zip" if no_brackets else f"[{group_id}].zip")
    if archive.exists() and not force:
        raise Refusal(f"{archive} exists: pass --force to replace it")
    head = head_commit(repo)
    check_clean(repo)
    check_pdf(repo, head.hash)
    items, markers = pending_items(repo, head.hash)
    pending = _report_tables().pending_lines(items, markers=markers)[-1] if items or markers else None
    if pending and not allow_pending:
        raise Refusal(f"HEAD has {pending}: fill them in and commit (python scripts/report_tables.py --list-pending "
                      "lists them), or pass --allow-pending for a dry run")
    info = submission_info(archive.name, head, datetime.now().astimezone().isoformat(timespec="seconds"),
                           bundle=with_bundle, video_url=video_url,
                           video_file=video_file.name if video_file is not None else None, pending=pending)
    out.mkdir(parents=True, exist_ok=True)
    paths.write_atomic_with(archive, lambda tmp: write_archive(tmp, repo, head, info=info, with_bundle=with_bundle,
                                                               video_url=video_url, video_file=video_file))
    with zipfile.ZipFile(archive) as zf:
        files = sum(not entry.is_dir() for entry in zf.infolist())
    return Built(archive, archive.stat().st_size, files, pending, video_url is None and video_file is None)


def main(argv: Sequence[str] | None = None) -> int:
    tolerant_console()
    parser = argparse.ArgumentParser(description="Build the submission archive [Group-ID].zip from HEAD: code/ "
                                                 "(git archive, SUBMISSION_INFO.txt, HISTORY.txt), the report PDF and "
                                                 "the video.")
    parser.add_argument("--group-id", required=True,
                        help="the group's id: ASCII letters, digits, '-' and '_' only")
    parser.add_argument("--no-brackets", action="store_true",
                        help="name the archive ID.zip instead of [ID].zip")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--video-url", help="the video's link, written to VIDEO_LINK.txt at the archive's root")
    video.add_argument("--video-file", type=Path, help="the video file, put at the archive's root")
    parser.add_argument("--with-bundle", action="store_true",
                        help="add code/history.bundle, a git bundle of HEAD's history (about 125 MB at the final "
                             "commit: it holds the history of the copies in results/)")
    parser.add_argument("--allow-pending", action="store_true",
                        help="build although HEAD has pending items (the report's, or team markers of the READMEs "
                             "and video materials) or no video is given (a dry run)")
    parser.add_argument("--out", type=Path, help="the output folder (default: the repository's dist/)")
    parser.add_argument("--force", action="store_true", help="replace an archive that exists")
    args = parser.parse_args(argv)
    try:
        built = package(Path.cwd(), args.group_id, no_brackets=args.no_brackets, video_url=args.video_url,
                        video_file=args.video_file, with_bundle=args.with_bundle,
                        allow_pending=args.allow_pending, out=args.out, force=args.force)
    except Refusal as refusal:
        print(f"package_submission.py: error: {refusal}", file=sys.stderr)
        return 1
    print(f"wrote {built.path}: {built.size / 1e6:.1f} MB, {_count(built.files, 'file')}")
    if built.pending:
        print(f"--allow-pending let {built.pending} through: this archive is a dry run, not the submission")
    if built.no_video:
        print(f"--allow-pending: no video; {VIDEO_LINK_FILE} says that it is pending")
    if built.size > MOODLE_LIMIT_MB * 1e6:
        print(f"warning: the archive is over {MOODLE_LIMIT_MB} MB: Moodle's upload limit may refuse it; prefer a "
              "video link (--video-url) to a video file", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
