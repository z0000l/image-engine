"""Compare versions.lock.json with upstream. Reads from the network, downloads nothing.

  python -m model_update.check [--json] [--all] [--engine-dir DIR]

Only weight-file changes count as an update: a new revision that only touches README or LICENSE is
reported as docs-only.
"""

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from . import ENGINE_DIR, dump_json, read_lock
from .inventory import is_weight
from .net import GITHUB_MFLUX, HF_API, PYPI_MFLUX, NetworkError, get_json

UNCHANGED, DOCS_ONLY, WEIGHTS_CHANGED, UNKNOWN, ERROR, LOCAL = (
    "unchanged", "docs-only", "weights-changed", "unknown-source", "error", "local")
HIGHLIGHT = re.compile(r"\b(?:moss|qwen\s*3\.?5|lora|edit)\b", re.IGNORECASE)


def tree(repo: str, revision: str, fetch) -> dict:
    data = fetch(f"{HF_API}/{repo}/revision/{revision}?blobs=true")
    files = {}
    for sibling in data.get("siblings", []):
        lfs = sibling.get("lfs") or {}
        files[sibling["rfilename"]] = dict(sha256=lfs.get("sha256"), blob=sibling.get("blobId"),
                                           size=lfs.get("size", sibling.get("size")))
    return files


def diff_weights(local: dict, remote: dict, *, mirror: bool, tracked=None, old=None) -> list[dict]:
    """Weight files that differ between what we have (sha256, size) and an upstream tree.

    Without a sha256 on both sides the Git blob ids of the locked and the new revision decide; a file that only
    its size could vouch for is reported as "unverified".
    """
    names = set(tracked if tracked is not None else local)
    if mirror:
        names |= set(remote)
    changes = []
    for name in sorted(n for n in names if is_weight(n)):
        mine, theirs = local.get(name), remote.get(name)
        if theirs is None:
            if mine is not None:
                changes.append(dict(file=name, change="removed", size=0))
            continue
        size = theirs["size"] or 0
        if mine is None:
            changes.append(dict(file=name, change="added", size=size))
        elif mine.get("sha256") and theirs.get("sha256"):
            if mine["sha256"] != theirs["sha256"]:
                changes.append(dict(file=name, change="modified", size=size))
        else:
            before = (old or {}).get(name) or {}
            if before.get("blob") and theirs.get("blob"):
                if before["blob"] != theirs["blob"]:
                    changes.append(dict(file=name, change="modified", size=size))
            elif mine.get("size") != theirs.get("size"):
                changes.append(dict(file=name, change="modified", size=size))
            else:
                changes.append(dict(file=name, change="unverified", size=size))
    return changes


def diff_docs(old: dict, new: dict) -> list[str]:
    return sorted(name for name in set(old) | set(new)
                  if not is_weight(name) and (old.get(name) or {}).get("blob") != (new.get(name) or {}).get("blob"))


def result(name, entry, **fields) -> dict:
    base = dict(component=name, scope=entry.get("scope"), repo=entry.get("repo"),
                locked_revision=entry.get("revision"), upstream_revision=None, upstream_modified=None,
                status=None, weights=[], download_bytes=0, docs=[], unverified=[],
                notes=list(entry.get("flags", [])), error=None)
    base.update(fields)
    return base


def check_repo(name, entry, local_files, fetch, *, include_nonweights=False) -> dict:
    """local_files is None when we have no copy: compare upstream's locked revision with its head."""
    repo, revision = entry.get("repo"), entry.get("revision")
    if not repo:
        return result(name, entry, status=UNKNOWN)
    try:
        info = fetch(f"{HF_API}/{repo}")
        head = info["sha"]
        report = result(name, entry, upstream_revision=head, upstream_modified=info.get("lastModified"))
        if revision == head:
            report["status"] = UNCHANGED
            return report
        new = tree(repo, head, fetch)
        old = tree(repo, revision, fetch) if revision else None
        if local_files is None:
            if old is None:
                return dict(report, status=UNKNOWN, notes=report["notes"] + ["locked revision unknown"])
            local_files = old
        changes = diff_weights(local_files, new, mirror=entry.get("mirror", True),
                               tracked=None if entry.get("mirror", True) else list(local_files), old=old)
        weights = [item for item in changes if item["change"] != "unverified"]
        unverified = [item["file"] for item in changes if item["change"] == "unverified"]
        report.update(weights=weights, download_bytes=sum(item["size"] for item in weights),
                      docs=diff_docs(old, new) if old is not None else [], unverified=unverified)
        if include_nonweights and weights and entry.get("mirror", True):
            report["download_bytes"] += sum(new[file]["size"] or 0 for file in report["docs"] if file in new)
        if weights:
            report["status"] = WEIGHTS_CHANGED
        elif unverified:
            report["status"] = UNKNOWN
            report["notes"].append("only the size could be compared for: " + ", ".join(unverified))
        elif revision is None:
            report["status"] = UNCHANGED
            report["notes"].append(f"revision unknown, weights match upstream head {head[:7]}")
        else:
            report["status"] = DOCS_ONLY
        return report
    except (NetworkError, KeyError, TypeError) as exc:
        return result(name, entry, status=ERROR, error=str(exc) or type(exc).__name__)


def check_weights(name, entry, fetch) -> list[dict]:
    if not entry.get("present", True):
        return [result(name, entry, status=ERROR, error="component missing on disk")]
    if entry["kind"] == "local":
        return [result(name, entry, status=LOCAL, notes=[f"built locally by {entry.get('source')}"])]
    if entry["kind"] != "hf":
        return [result(name, entry, status=UNKNOWN)]
    reports = [check_repo(name, entry, entry.get("files", {}), fetch)]
    upstream = entry.get("upstream")
    if upstream and upstream.get("repo"):
        original = dict(scope=entry.get("scope"), repo=upstream["repo"], revision=upstream.get("revision"),
                        mirror=True, flags=["original weights: a change here needs a new mflux conversion"])
        reports.append(check_repo(f"{name}.upstream", original, None, fetch))
    return reports


def first_line(message: str) -> str:
    return message.splitlines()[0] if message else ""


def commits_since(since: str, fetch, per_page=100, max_pages=20, *, until=None) -> tuple[list, str | None]:
    """All main-branch commits since a date, page by page. A failing later page keeps what was read."""
    commits = []
    for page in range(1, max_pages + 1):
        try:
            end = f"&until={until}" if until else ""
            batch = fetch(f"{GITHUB_MFLUX}/commits?sha=main&since={since}{end}&per_page={per_page}&page={page}")
        except NetworkError as exc:
            if page == 1:
                raise
            return commits, f"stopped at page {page}: {exc}"
        commits.extend(batch)
        if len(batch) < per_page:
            return commits, None
    return commits, f"stopped after {max_pages} pages"


def check_mflux(entry, fetch) -> dict:
    report = dict(component="mflux", scope="moss", locked_version=entry.get("version"),
                  locked_commit=entry.get("commit"), latest_version=None, since=None, commits=[], partial=None,
                  status=None, error=None)
    try:
        pypi = fetch(PYPI_MFLUX)
        report["latest_version"] = pypi["info"]["version"]
        if entry.get("commit"):
            detail = fetch(f"{GITHUB_MFLUX}/commits/{entry['commit']}")
            since = detail["commit"]["committer"]["date"]
        else:
            uploads = [item["upload_time_iso_8601"] for item in pypi["releases"].get(entry["version"], [])]
            since = min(uploads) if uploads else None
        report["since"] = since
        if since:
            commits, report["partial"] = commits_since(since, fetch)
            report["commits"] = [
                dict(sha=item["sha"], date=item["commit"]["committer"]["date"],
                     title=first_line(item["commit"]["message"]),
                     highlight=bool(HIGHLIGHT.search(first_line(item["commit"]["message"]))))
                for item in commits if item["sha"] != entry.get("commit")
            ]
        if report["latest_version"] != entry.get("version") and not entry.get("commit"):
            report["status"] = "newer-release"
        else:
            report["status"] = "new-commits" if report["commits"] else UNCHANGED
    except (NetworkError, KeyError, TypeError) as exc:
        report.update(status=ERROR, error=str(exc) or type(exc).__name__)
    return report


def run_check(lock: dict, fetch=get_json, include_smoke=False) -> dict:
    components = lock["components"]
    reports = []
    for name in sorted(components):
        entry = components[name]
        if entry.get("kind") in ("python", "python-package"):
            continue
        if entry.get("scope") == "smoke" and not include_smoke:
            continue
        reports.extend(check_weights(name, entry, fetch))
    mflux = check_mflux(components["mflux"], fetch) if "mflux" in components else None
    return dict(components=reports, mflux=mflux)


def timestamp(value):
    if not value:
        return None
    date = datetime.fromisoformat(value)
    return date if date.tzinfo else date.replace(tzinfo=timezone.utc)


def iso(value):
    date = timestamp(value)
    return date.isoformat() if date else None


def upload_date(pypi, version):
    return min((timestamp(upload["upload_time_iso_8601"]) for upload in pypi["releases"].get(version, [])
                if not upload.get("yanked")), default=None)


def release_highlights(since, until, fetch):
    titles = []
    try:
        commits, partial = commits_since(quote(since.isoformat(), safe=""), fetch,
                                        until=quote(until.isoformat(), safe=""))
        for item in commits:
            commit = item["commit"]
            date = timestamp(commit["committer"]["date"])
            if since < date <= until:
                titles.append((date, first_line(commit["message"])))
    except (NetworkError, KeyError, TypeError, ValueError):
        partial = True
    try:
        releases = fetch(f"{GITHUB_MFLUX}/releases?per_page=100")
        for release in releases:
            date = timestamp(release.get("published_at"))
            if date and since < date <= until:
                titles.append((date, release.get("name") or release.get("tag_name") or ""))
    except (NetworkError, KeyError, TypeError, ValueError):
        partial = True
    highlights = dict.fromkeys(title for _, title in sorted(titles, reverse=True) if HIGHLIGHT.search(title))
    return list(highlights)[:6], bool(partial)


def app_check(lock: dict, fetch=get_json) -> dict:
    """Check only the app's supported targets, pinning each result to its checked release/revision."""
    entries = lock["components"]
    target = dict(engine=None, moss_weights=None, dmd8=None)
    errors, highlights, download_bytes = [], [], 0
    engine = entries["mflux"]
    pypi = None
    try:
        pypi = fetch(PYPI_MFLUX)
        latest = pypi["info"]["version"]
        published = upload_date(pypi, latest)
    except (NetworkError, KeyError, TypeError, ValueError):
        errors.append("Cannot connect to PyPI")
        pypi = None
    if pypi is not None:
        since = timestamp(engine.get("date"))
        if since is None and engine.get("commit"):
            try:
                detail = fetch(f"{GITHUB_MFLUX}/commits/{engine['commit']}")
                since = timestamp(detail["commit"]["committer"]["date"])
            except (NetworkError, KeyError, TypeError, ValueError):
                errors.append("Cannot connect to GitHub")
        elif since is None:
            since = upload_date(pypi, engine["version"])
        if since and published and published > since and (engine.get("commit") or engine["version"] != latest):
            target["engine"] = dict(label=latest, version=latest, date=published.isoformat(), spec=f"mflux=={latest}")
            highlights, partial = release_highlights(since, published, fetch)
            if partial:
                errors.append("Cannot connect to GitHub")
    for name, key, label in (("moss", "moss_weights", "SFT 8-bit"), ("moss-dmd8", "dmd8", "dmd8")):
        entry = entries.get(name)
        if not entry or not entry.get("present", True):
            continue
        item = check_repo(name, entry, entry["files"], fetch, include_nonweights=True)
        if item["status"] == ERROR and "Cannot connect to Hugging Face" not in errors:
            errors.append("Cannot connect to Hugging Face")
        if item["status"] == WEIGHTS_CHANGED:
            target[key] = dict(label=label, revision=item["upstream_revision"], date=iso(item["upstream_modified"]))
            download_bytes += item["download_bytes"]
    return dict(checked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                update=any(target.values()), target=target, highlights=highlights, download_bytes=download_bytes,
                errors=errors)


def gb(size) -> str:
    return f"{size / 1e9:.2f} GB"


def short(revision) -> str:
    return revision[:7] if revision else "?"


def format_report(report: dict) -> str:
    lines = []
    for item in report["components"]:
        status, where = item["status"], item["repo"] or "(no repo recorded)"
        if status == ERROR:
            detail = f"error: {item['error']}"
        elif status == WEIGHTS_CHANGED:
            files = ", ".join(f"{w['file']} ({w['change']})" for w in item["weights"])
            detail = f"{where} {short(item['locked_revision'])} -> {short(item['upstream_revision'])}: " \
                     f"{len(item['weights'])} file(s), {gb(item['download_bytes'])} to download: {files}"
        elif status == DOCS_ONLY:
            detail = f"{where} {short(item['locked_revision'])} -> {short(item['upstream_revision'])}, " \
                     f"no update (changed: {', '.join(item['docs']) or 'non-weight files'})"
        else:
            detail = f"{where} @ {short(item['locked_revision'])}"
        lines.append(f"{item['component']:<28} {status:<16} {detail}")
        lines.extend(f"{'':<28} note: {note}" for note in item["notes"])
    mflux = report.get("mflux")
    if mflux:
        if mflux["status"] == ERROR:
            lines.append(f"{'mflux':<28} {ERROR:<16} error: {mflux['error']}")
        else:
            locked = mflux["locked_version"] + (f" ({short(mflux['locked_commit'])})" if mflux["locked_commit"] else "")
            lines.append(f"{'mflux':<28} {mflux['status']:<16} locked {locked}; PyPI latest "
                         f"{mflux['latest_version']}; {len(mflux['commits'])} commit(s) on main since "
                         f"{mflux['since'] or '?'}")
            if mflux.get("partial"):
                lines.append(f"{'':<28} note: commit list is incomplete ({mflux['partial']})")
            for commit in mflux["commits"]:
                mark = "*" if commit["highlight"] else " "
                lines.append(f"{'':<28} {mark} {commit['sha'][:8]} {commit['date'][:10]} {commit['title']}")
            if any(commit["highlight"] for commit in mflux["commits"]):
                lines.append(f"{'':<28} (* mentions MOSS, Qwen3.5, LoRA or Edit)")
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--jsonl" in argv:
        from .app import main as app_main

        return app_main("check", argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-dir", type=Path, default=ENGINE_DIR, help="directory with versions.lock.json")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="machine-readable output")
    output.add_argument("--jsonl", action="store_true", help="app update check")
    parser.add_argument("--all", action="store_true", help="also check the smoke-only models (Anima, Z-Image)")
    args = parser.parse_args(argv)
    report = run_check(read_lock(args.engine_dir), include_smoke=args.all)
    print(dump_json(report) if args.json else format_report(report), end="" if args.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
