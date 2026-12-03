#!/usr/bin/env python3
"""Interleave several texts into one file, in the proportions asked for.

    scripts/mix_text.py --out mix.txt  DIR_OR_FILE:SIZE  DIR_OR_FILE:SIZE ...        e.g.   stories/:150M  web/:64M

From every part (a file, or a directory: its files that do not start with a dot, in name order) it takes SIZE bytes from the beginning; blocks of the parts alternate (each block ends at a line end), so that
any stretch of the result has all of them in about the proportions of their sizes. Meant for a tokenizer that must know several kinds of text (docs/DESIGN.md, "Where the training text comes from");
the standard library only."""
import argparse
import os
import sys


def parse_size(s):
    s = s.strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    return int(float(s[:-1]) * mult[s[-1]]) if s and s[-1] in mult else int(s)


def files_of(path):
    if os.path.isdir(path):
        return sorted(os.path.join(path, f) for f in os.listdir(path) if not f.startswith(".") and os.path.isfile(os.path.join(path, f)))
    return [path]


class Part:
    def __init__(self, spec):
        path, _, size = spec.rpartition(":")
        if not path or not size:
            sys.exit("mix_text: expected DIR_OR_FILE:SIZE, got %r" % spec)
        self.name, self.want, self.got, self.files, self.fh = path, parse_size(size), 0, files_of(path), None
        if not self.files:
            sys.exit("mix_text: %s holds no text" % path)

    def read(self, n):   # up to n bytes, ended at a line end; b"" when the part is used up
        n = min(n, self.want - self.got)
        out = b""
        while n > 0:
            if self.fh is None:
                if not self.files:
                    break
                self.fh = open(self.files.pop(0), "rb")
            blk = self.fh.read(n)
            if not blk:
                self.fh.close(); self.fh = None
                continue
            out += blk; n -= len(blk)
        if out and self.got + len(out) < self.want and self.fh is not None:
            out += self.fh.readline()
        self.got += len(out)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the file to write")
    ap.add_argument("--round", default="4M", help="bytes of one round (every part gives its share of it); default 4M")
    ap.add_argument("parts", nargs="+", help="DIR_OR_FILE:SIZE")
    a = ap.parse_args()
    parts = [Part(p) for p in a.parts]
    total, rnd = sum(p.want for p in parts), parse_size(a.round)
    with open(a.out, "wb") as out:
        while any(p.got < p.want for p in parts):
            moved = 0
            for p in parts:
                b = p.read(max(1, rnd * p.want // total))
                out.write(b); moved += len(b)
            if moved == 0:   # every part that is left is used up
                break
    print("mix: " + ", ".join("%.0f MB of %s" % (p.got / 1e6, p.name) for p in parts) + "  ->  %s" % a.out)


if __name__ == "__main__":
    main()
