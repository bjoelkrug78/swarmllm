#!/usr/bin/env python3
"""An independent, naive implementation of the tokenizer in src/bpe.hpp, to check it against: the same pieces, the same merges (ties between pairs: the smaller pair of ids), the same encoding.
    bpe_ref.py train FILE VOCAB > tokenizer.bpe      bpe_ref.py encode TOKENIZER FILE      (Python 3.6+, standard library only)"""
import collections
import sys

EOT = b"<|endoftext|>"


def cls(c):
    if (97 <= c <= 122) or (65 <= c <= 90) or c >= 0x80 or c == 95:
        return 1
    if 48 <= c <= 57:
        return 2
    if c in b" \n\t\r\f\v":
        return 0
    return 3


def pieces(t):
    n, i, out = len(t), 0, []
    def run(k):
        c = cls(t[k])
        while k < n and cls(t[k]) == c:
            k += 1
        return k
    while i < n:
        if t[i] == 32 and i + 1 < n and cls(t[i + 1]) != 0:
            k = run(i + 1)
        elif cls(t[i]) == 0:
            k = run(i)
            if k < n and t[k - 1] == 32 and k - 1 > i:
                k -= 1
        else:
            k = run(i)
        out.append(t[i:k])
        i = k
    return out


def split_eot(text):
    return text.split(EOT)


def train(text, vocab_size, min_count=2):
    counts = collections.Counter()
    for part in split_eot(text):
        for p in pieces(part):
            counts[p] += 1
    words = {tuple(p): n for p, n in counts.items()}
    merges = []
    while len(merges) < max(0, vocab_size - 257):
        pc = collections.Counter()
        for w, n in words.items():
            for a, b in zip(w, w[1:]):
                pc[(a, b)] += n
        if not pc:
            break
        (a, b), best = min(pc.items(), key=lambda kv: (-kv[1], kv[0]))
        if best < min_count:
            break
        new_id = 256 + len(merges)
        merges.append((a, b))
        nw = {}
        for w, n in words.items():
            out, k = [], 0
            while k < len(w):
                if k + 1 < len(w) and w[k] == a and w[k + 1] == b:
                    out.append(new_id)
                    k += 2
                else:
                    out.append(w[k])
                    k += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + n
        words = nw
    return merges


def serialize(merges):
    return "swarmllm-bpe 1\n%d\n" % len(merges) + "".join("%d %d\n" % m for m in merges)


def encode(merges, text):
    rank = {m: i for i, m in enumerate(merges)}
    ids = []
    parts = text.split(EOT)
    for pi, part in enumerate(parts):
        for p in pieces(part):
            t = list(p)
            while len(t) > 1:
                best = None
                for a, b in zip(t, t[1:]):
                    r = rank.get((a, b))
                    if r is not None and (best is None or r < best):
                        best = r
                if best is None:
                    break
                a, b = merges[best]
                out, k = [], 0
                while k < len(t):
                    if k + 1 < len(t) and t[k] == a and t[k + 1] == b:
                        out.append(256 + best)
                        k += 2
                    else:
                        out.append(t[k])
                        k += 1
                t = out
            ids += t
        if pi + 1 < len(parts):
            ids.append(256 + len(merges))
    return ids


if __name__ == "__main__":
    if sys.argv[1] == "train":
        sys.stdout.write(serialize(train(open(sys.argv[2], "rb").read(), int(sys.argv[3]))))
    elif sys.argv[1] == "encode":
        lines = open(sys.argv[2]).read().split("\n")
        merges = [tuple(int(x) for x in l.split()) for l in lines[2:2 + int(lines[1])]]
        print(" ".join(str(i) for i in encode(merges, open(sys.argv[3], "rb").read())))
