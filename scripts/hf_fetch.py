#!/usr/bin/env python3
"""Fetch training text from a Hugging Face dataset into a directory that `swarmllm data add` takes.

    scripts/hf_fetch.py roneneldan/TinyStories --max-bytes 200M --out corpus/tinystories
    swarmllm data add corpus/tinystories          # (with the owner's key) - records where the text came from

What it does (docs/DESIGN.md, "Where the training text comes from"):
  * asks the Hub for the dataset's license, revision (commit) and files, and PRINTS the license: check it before you train on the text, and before you publish a model made from it
  * downloads one or more files over HTTPS (Range requests: --max-bytes takes only the first part of a big file, and never cuts a document in half)
  * plain text and .jsonl / .jsonl.gz come as they are or are converted; .parquet needs the `pyarrow` package (pip install pyarrow) and reads only the row groups it needs
  * writes the text into --out, one file per source file, documents separated by a line "<|endoftext|>" (TinyStories already has them), and a hidden file `.source.json` that says
    where every byte came from (dataset, revision, license, url, sha256 of each file): `swarmllm data add` stores it in the swarm (`swarmllm data sources`)

It runs on the OWNER's machine: the swarm has no TLS client yet, and the corpus is the owner's to change anyway. Python 3.6 or later, standard library only.
Gated datasets need a token (--token, or $HF_TOKEN). --endpoint (or $HF_ENDPOINT) names another hub: a mirror, or a test server.
"""
import argparse
import gzip
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TOOL = "scripts/hf_fetch.py 1"
SEPARATOR = "<|endoftext|>"
OPEN_LICENSES = set("""mit apache-2.0 bsd-2-clause bsd-3-clause isc unlicense cc0-1.0 pddl odbl odc-by cc-by-3.0 cc-by-4.0 cc-by-sa-3.0 cc-by-sa-4.0 mpl-2.0 openrail
                       cdla-permissive-1.0 cdla-permissive-2.0 cdla-sharing-1.0 wtfpl""".split())
SHARE_ALIKE = ("sa", "sharing", "odbl")   # licenses whose terms reach what is made from the text: worth a second look before a model is published


def die(msg):
    sys.stderr.write("hf_fetch: %s\n" % msg)
    sys.exit(1)


def size_arg(s):
    m = re.fullmatch(r"\s*([0-9.]+)\s*([kKmMgG]?)[bB]?\s*", s or "")
    if not m:
        raise argparse.ArgumentTypeError("not a size: %r (examples: 500K, 200M, 2G)" % s)
    return int(float(m.group(1)) * {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}[m.group(2).lower()])


def human(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or u == "TB":
            return ("%d %s" % (n, u)) if u == "B" else ("%.1f %s" % (n, u))
        n /= 1000.0


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """A redirect to another host (the Hub sends big files to its CDN) must not carry the token along."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            new.headers = {k: v for k, v in new.headers.items() if k.lower() != "authorization"}
            new.unredirected_hdrs = {k: v for k, v in new.unredirected_hdrs.items() if k.lower() != "authorization"}
        return new


class Hub:
    def __init__(self, endpoint, token):
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.opener = urllib.request.build_opener(_SameHostAuth())

    def open(self, url, headers=None, tries=4):
        h = {"User-Agent": "swarmllm-hf-fetch/1"}
        if self.token:
            h["Authorization"] = "Bearer " + self.token
        h.update(headers or {})
        last = None
        for attempt in range(tries):
            try:
                return self.opener.open(urllib.request.Request(url, headers=h), timeout=60)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    die("the Hub refused (%d): this dataset is probably gated - accept its terms on its page at %s, then pass --token (or set HF_TOKEN)" % (e.code, self.endpoint))
                if e.code == 404:
                    die("not found: %s" % url)
                if e.code == 416:       # a range past the end of the file
                    raise
                last = e
            except (urllib.error.URLError, OSError) as e:
                last = e
            time.sleep(2 ** attempt)
        die("cannot reach %s: %s" % (url, last))

    def json(self, path):
        with self.open(self.endpoint + path) as r:
            return json.loads(r.read().decode("utf-8")), r.headers

    def info(self, dataset, revision):
        path = "/api/datasets/%s" % dataset if revision == "main" else "/api/datasets/%s/revision/%s" % (dataset, urllib.parse.quote(revision, safe=""))
        d, _ = self.json(path)
        card = d.get("cardData") or {}
        lic = card.get("license")
        if isinstance(lic, list):
            lic = ", ".join(lic)
        if not lic:
            for t in d.get("tags", []):
                if t.startswith("license:"):
                    lic = t[len("license:"):]
        return {"sha": d.get("sha", ""), "license": lic or "", "gated": bool(d.get("gated")), "private": bool(d.get("private"))}

    def files(self, dataset, revision):
        url = "%s/api/datasets/%s/tree/%s?recursive=true&expand=false" % (self.endpoint, dataset, urllib.parse.quote(revision, safe=""))
        out = []
        while url:
            with self.open(url) as r:
                out += [e for e in json.loads(r.read().decode("utf-8")) if e.get("type") == "file"]
                m = re.search(r'<([^>]+)>\s*;\s*rel="next"', r.headers.get("Link", ""))
                url = m.group(1) if m else None
        return out

    def file_url(self, dataset, revision, path):
        return "%s/datasets/%s/resolve/%s/%s" % (self.endpoint, dataset, urllib.parse.quote(revision, safe=""), urllib.parse.quote(path))


class HttpFile:
    """A read-only file over HTTP Range requests, for pyarrow: only the parts of a parquet file that are needed are fetched."""
    BLOCK = 8 << 20

    def __init__(self, hub, url, size):
        self.hub, self.url, self.size, self.pos, self.closed = hub, url, size, 0, False
        self.cache_start, self.cache = 0, b""

    def readable(self): return True
    def seekable(self): return True
    def writable(self): return False
    def tell(self): return self.pos
    def close(self): self.closed = True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if not (self.cache_start <= self.pos and self.pos + n <= self.cache_start + len(self.cache)):
            start, length = self.pos, max(n, self.BLOCK)
            end = min(self.size, start + length) - 1
            for attempt in range(4):
                try:
                    with self.hub.open(self.url, {"Range": "bytes=%d-%d" % (start, end)}) as r:
                        self.cache, self.cache_start = r.read(), start      # (read() without a size raises IncompleteRead on a short body)
                    break
                except (OSError, http.client.HTTPException):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        off = self.pos - self.cache_start
        data = self.cache[off:off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def count_separators(path):
    n, carry = 0, b""
    sep = SEPARATOR.encode()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            blk = carry + blk
            n += blk.count(sep)
            carry = blk[-(len(sep) - 1):]
    return n


def trim_to_document(path):
    """A partial download ends somewhere inside a document: cut the file after the last complete one (the last separator line; else the last newline)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        tail_start = max(0, size - (4 << 20))
        f.seek(tail_start)
        tail = f.read()
    sep = (SEPARATOR + "\n").encode()
    i = tail.rfind(sep)
    cut = i + len(sep) if i >= 0 else (tail.rfind(b"\n") + 1 if tail.rfind(b"\n") >= 0 else len(tail))
    with open(path, "r+b") as f:
        f.truncate(tail_start + cut)


def fetch_plain(hub, url, out_path, max_bytes, label):
    """Download url (a text file) to out_path, at most max_bytes (a Range request; resumes after a broken connection). Returns True if only a part was taken."""
    got, partial, attempts = 0, False, 0
    with open(out_path, "wb") as out:
        while True:
            headers = {}
            if max_bytes:
                headers["Range"] = "bytes=%d-%d" % (got, max_bytes - 1)
            elif got:
                headers["Range"] = "bytes=%d-" % got
            try:
                with hub.open(url, headers) as r:
                    if got and r.status != 206:
                        die("the server does not support resuming %s" % label)
                    expect = int(r.headers.get("Content-Length", "-1")); this = 0
                    while True:
                        blk = r.read(1 << 20)
                        if not blk:
                            break
                        this += len(blk)
                        if max_bytes and got + len(blk) >= max_bytes:     # (a server that ignores Range sends the whole file: stop at max_bytes)
                            out.write(blk[:max_bytes - got])
                            got = max_bytes
                            partial = True
                            break
                        out.write(blk)
                        got += len(blk)
                        if (got >> 24) != ((got - len(blk)) >> 24):
                            sys.stderr.write("    %s: %s\n" % (label, human(got)))
                    if not partial and expect >= 0 and this < expect:     # http.client does not complain when the body ends early and is read in pieces: we do
                        raise OSError("the connection closed after %d of %d bytes" % (this, expect))
                break
            except urllib.error.HTTPError as e:
                if e.code == 416:       # asked for more than the file has: we have all of it
                    break
                raise
            except (OSError, urllib.error.URLError, http.client.HTTPException) as e:     # (IncompleteRead: the server closed the connection before the end)
                attempts += 1
                if attempts > 4:
                    die("download of %s failed: %s" % (label, e))
                sys.stderr.write("    %s: connection lost at %s (%s), resuming\n" % (label, human(got), e))
                time.sleep(2 ** attempts)
    if partial:
        trim_to_document(out_path)
    return partial


def write_documents(out, docs, max_bytes):
    """Write documents (str) one after the other, each followed by the separator line; stop once max_bytes is reached (a document is never cut). Returns (bytes, documents, stopped_early)."""
    total, n = 0, 0
    for d in docs:
        b = (d.strip("\n") + "\n" + SEPARATOR + "\n").encode("utf-8")
        if max_bytes and total + len(b) > max_bytes and n > 0:
            return total, n, True
        out.write(b)
        total += len(b)
        n += 1
    return total, n, False


def fetch_parquet(hub, url, size, out_path, max_bytes, column):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        die("reading parquet files needs the pyarrow package (pip install pyarrow). Or take a plain text / .jsonl file of the dataset (--list shows them).")
    pf = pq.ParquetFile(HttpFile(hub, url, size))
    if column not in pf.schema.names:
        die("the parquet file has no column %r (it has %s): use --text-column" % (column, ", ".join(pf.schema.names)))

    def docs():
        for g in range(pf.num_row_groups):
            for t in pf.read_row_group(g, columns=[column]).column(0).to_pylist():
                if t:
                    yield t
    with open(out_path, "wb") as out:
        return write_documents(out, docs(), max_bytes)


def fetch_jsonl(hub, url, out_path, max_bytes, column, gz):
    with hub.open(url) as r:
        stream = gzip.GzipFile(fileobj=r) if gz else r

        def docs():
            for line in stream:
                line = line.strip()
                if line:
                    t = json.loads(line.decode("utf-8")).get(column)
                    if t:
                        yield t
        with open(out_path, "wb") as out:
            return write_documents(out, docs(), max_bytes)


def choose_files(files):
    """No --file given: one text file of the training split if there is one, else a jsonl, else a parquet file."""
    paths = sorted(f["path"] for f in files)
    low = lambda p: p.lower()
    for kinds in ((".txt",), (".jsonl.gz", ".jsonl", ".json.gz"), (".parquet",)):
        cand = [p for p in paths if low(p).endswith(kinds) and "train" in low(p)] or [p for p in paths if low(p).endswith(kinds) and "valid" not in low(p) and "test" not in low(p) and "readme" not in low(p)]
        if cand:
            return [cand[0]]
    return []


def main():
    ap = argparse.ArgumentParser(description="Fetch training text from a Hugging Face dataset (see the top of this file).")
    ap.add_argument("dataset", help="the dataset's id on the Hub, e.g. roneneldan/TinyStories")
    ap.add_argument("--file", action="append", default=[], help="a file of the dataset repository to fetch (repeatable; default: one training file, chosen for you)")
    ap.add_argument("--out", help="the directory to put the text in (default: corpus/<dataset>)")
    ap.add_argument("--max-bytes", type=size_arg, default=0, help="take about this much text in all (e.g. 200M); documents are never cut in half. Default: everything")
    ap.add_argument("--revision", default="main", help="a branch, tag or commit of the dataset (default main)")
    ap.add_argument("--text-column", default="text", help="the column / JSON field that holds the text of a document (parquet, jsonl; default text)")
    ap.add_argument("--list", action="store_true", help="only show the dataset's license and files, fetch nothing")
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"), help="the Hub (default https://huggingface.co, or $HF_ENDPOINT)")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""), help="an access token, for gated datasets (default $HF_TOKEN)")
    args = ap.parse_args()
    try:
        return run(args)
    except (OSError, EOFError, ValueError, http.client.HTTPException) as e:
        die("%s: %s" % (type(e).__name__, e))


def run(args):

    hub = Hub(args.endpoint, args.token)
    info = hub.info(args.dataset, args.revision)
    files = hub.files(args.dataset, args.revision)
    by_path = {f["path"]: f for f in files}
    lic = info["license"]
    print("dataset   %s   revision %s" % (args.dataset, info["sha"][:12] or args.revision))
    print("license   %s" % (lic or "NOT STATED on the dataset card"))
    if not lic or lic.lower() not in OPEN_LICENSES:
        print("          ^ not one of the common open licenses: read the dataset card (%s/datasets/%s) before you train on this text" % (args.endpoint, args.dataset))
    elif any(s in lic.lower() for s in SHARE_ALIKE):
        print("          ^ a share-alike license: its terms may reach what is made from the text (a trained model); the owner decides what to publish")
    if args.list:
        for f in sorted(files, key=lambda f: f["path"]):
            print("  %12s  %s" % (human(f.get("size", 0)), f["path"]))
        return 0
    chosen = args.file or choose_files(files)
    if not chosen:
        die("no text, jsonl or parquet file found in the dataset: --list shows its files, --file names one")
    for p in chosen:
        if p not in by_path:
            die("the dataset has no file %r (--list shows them)" % p)
    out_dir = args.out or os.path.join("corpus", args.dataset.replace("/", "_"))
    os.makedirs(out_dir, exist_ok=True)
    print("fetching  %s   into %s%s" % (", ".join(chosen), out_dir, ("   (about %s of text)" % human(args.max_bytes)) if args.max_bytes else ""))

    rec_files, total, docs_total, partial_any, left = [], 0, 0, False, args.max_bytes
    for p in chosen:
        f = by_path[p]
        url = hub.file_url(args.dataset, args.revision if args.revision == "main" else args.revision, p)
        low = p.lower()
        name = os.path.basename(p)
        if low.endswith(".parquet"):
            name = re.sub(r"\.parquet$", ".txt", name)
        elif low.endswith((".jsonl.gz", ".json.gz")):
            name = re.sub(r"\.json(l)?\.gz$", ".txt", name)
        elif low.endswith(".jsonl"):
            name = re.sub(r"\.jsonl$", ".txt", name)
        out_path = os.path.join(out_dir, name)
        if args.max_bytes and left <= 0:
            break
        sys.stderr.write("  %s (%s)\n" % (p, human(f.get("size", 0))))
        if low.endswith(".parquet"):
            _, ndocs, part = fetch_parquet(hub, url, f.get("size", 0), out_path, left, args.text_column)
        elif low.endswith((".jsonl.gz", ".json.gz")):
            _, ndocs, part = fetch_jsonl(hub, url, out_path, left, args.text_column, True)
        elif low.endswith(".jsonl"):
            _, ndocs, part = fetch_jsonl(hub, url, out_path, left, args.text_column, False)
        else:
            part = fetch_plain(hub, url, out_path, left, p)
            ndocs = count_separators(out_path)
        nbytes = os.path.getsize(out_path)
        total += nbytes
        docs_total += ndocs
        partial_any = partial_any or part
        left = max(0, left - nbytes) if args.max_bytes else 0
        rec_files.append({"name": name, "source_path": p, "text_bytes": nbytes, "documents": ndocs, "sha256": sha256_file(out_path)})
        print("  %-40s %10s  %s documents%s" % (name, human(nbytes), format(ndocs, ","), "  (the first part of the file)" if part else ""))
    record = {"kind": "huggingface", "dataset": args.dataset, "revision": info["sha"] or args.revision, "license": lic, "url": "%s/datasets/%s" % (args.endpoint, args.dataset),
              "files": rec_files, "text_bytes": total, "documents": docs_total, "partial": partial_any, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": TOOL}
    with open(os.path.join(out_dir, ".source.json"), "w") as f:
        json.dump(record, f, indent=1)
    print("done: %s of text in %s (and .source.json: the provenance)" % (human(total), out_dir))
    print("next: swarmllm data add %s        # the owner's key signs it; the source is recorded: swarmllm data sources" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
