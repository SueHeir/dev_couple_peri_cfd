#!/usr/bin/env python3
"""Compare main vs branch outputs produced by run.sh/resume.sh/b2.sh on one host.

usage: compare.py <host_dir>  (holds out_main, out_branch[, out_branch_resume], out_b2_main, out_b2_branch)
Prints, per results CSV, IDENT or the (row kind, column) pairs that differ, and
per MPI test binary/np the rc on each tree.
"""
import glob, os, re, sys

d = sys.argv[1]
def res(tree):
    out = {}
    for sub in (tree, tree + "_resume"):
        for f in glob.glob(os.path.join(d, sub, "results_*.csv")):
            out[os.path.basename(f)] = f
    return out
def mpi(tree):
    out = {}
    for sub in (tree, tree + "_resume"):
        p = os.path.join(d, sub, "SUMMARY.txt")
        if os.path.exists(p):
            for m in re.finditer(r"^MPITEST (\S+) np=(\d) rc=(\d+)", open(p).read(), re.M):
                out[(m[1], int(m[2]))] = int(m[3])
    return out
B, M = res("out_branch"), res("out_main")
for name in sorted(set(B) | set(M)):
    if name not in B or name not in M:
        print(f"MISSING {name} branch={name in B} main={name in M}"); continue
    a, b = open(B[name]).read().splitlines(), open(M[name]).read().splitlines()
    if a == b:
        print(f"IDENT {name} ({len(a)} lines)"); continue
    cols = set()
    for x, y in zip(a, b):
        if x != y:
            xs, ys = x.split(","), y.split(",")
            cols |= {(xs[1] if len(xs) > 1 else "", i) for i, (p, q) in enumerate(zip(xs, ys)) if p != q}
    print(f"DIFF  {name} lines={len(a)}/{len(b)} differing (kind,col)={sorted(cols)}")
mb, mm = mpi("out_branch"), mpi("out_main")
for k in sorted(set(mb) | set(mm)):
    print(f"MPITEST {k[0]} np={k[1]} branch_rc={mb.get(k, '-')} main_rc={mm.get(k, '-')}")
for t in ("b2_branch", "b2_main"):
    p = os.path.join(d, f"out_{t}", "b2_raw.txt")
    if os.path.exists(p):
        print(f"B2RAW {t} lines={len(open(p).read().splitlines())}")
pa, pb = (os.path.join(d, f"out_b2_{t}", "b2_raw.txt") for t in ("branch", "main"))
if os.path.exists(pa) and os.path.exists(pb):
    print("B2RAW", "IDENT" if open(pa).read() == open(pb).read() else "DIFF")
