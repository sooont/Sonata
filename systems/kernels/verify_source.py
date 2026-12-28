"""Verify the pinned source tree even if the tarball prefix changes."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path


def source_digest(path,revision):
    """Ignore archive timestamps, owner and root name. Verify every payload."""
    result = hashlib.sha256()
    records = {}
    with tarfile.open(path, "r:gz") as package:
        if package.pax_headers.get("comment") != revision:
            raise ValueError("expected the pinned GitHub revision in the archive")
        root = None
        for member in package:
            parts = member.name.split("/")
            if root is None:
                root = parts[0]
            if parts[0] != root or not root.startswith("llama.cpp-") or set(parts) & {"", ".", ".."}:
                raise ValueError("unexpected archive path")
            if member.isdir():
                continue
            relative = "/".join(parts[1:])
            if not member.isfile() or not relative or relative in records:
                raise ValueError("unexpected archive member")
            with package.extractfile(member) as stream:
                content = hashlib.sha256(stream.read()).hexdigest()
            records[relative] = f"{member.mode & 0o111:o} {member.size} {content}"
    for filename, entry in sorted(records.items()):
        result.update(filename.encode("utf-8") + b"\x00" + entry.encode("ascii") + b"\n")
    return len(records), result.hexdigest()


def verify(archive, patch, manifest):
    m = json.loads(manifest.read_text())
    revision = m["llama_cpp_commit"]
    if revision != "525dba5653262812d0a607e9ef1d81a9c74a2fee":
        raise ValueError("unexpected revision")
    expected = (m["upstream_file_count"],m["upstream_tree_sha256"])
    if source_digest(archive,revision) != expected:
        raise ValueError("source tree checksum mismatch")
    if hashlib.sha256(patch.read_bytes()).hexdigest() != m["patch_sha256"]:
        raise ValueError("patch checksum mismatch")
    print("Verified",expected[0],"source files and patch for",revision)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: verify_source.py ARCHIVE PATCH MANIFEST")
    verify(*map(Path,sys.argv[1:]))
