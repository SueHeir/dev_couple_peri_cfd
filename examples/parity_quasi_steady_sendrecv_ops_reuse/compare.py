#!/usr/bin/env python3
"""Compare main vs branch outputs written by run.sh on one host.

usage: compare.py <host_dir>  (holds out_main and out_branch)
Prints, per bench stdout, IDENT or the (row tag, column) pairs that differ;
per QS_DIGEST key the digest on each tree; and per MPI test/np the rc on each tree.
"""
import os, re, sys

d = sys.argv[1]
def rd(tree, name):
    p = os.path.join(d, tree, name)
    return open(p).read() if os.path.exists(p) else None
for feat in ("default", "mpi-routing"):
    n = f"bench_qs_{feat}.out"
    a, b = rd("out_branch", n), rd("out_main", n)
    if a is None or b is None:
        print(f"MISSING {n}"); continue
    a, b = a.splitlines(), b.splitlines()
    if a == b:
        print(f"IDENT {n} ({len(a)} lines)"); continue
    cols = set()
    for x, y in zip(a, b):
        if x != y:
            xs, ys = x.split(","), y.split(",")
            cols |= {(xs[0], i) for i, (p, q) in enumerate(zip(xs, ys)) if p != q}
    print(f"DIFF  {n} lines={len(a)}/{len(b)} differing (tag,col)={sorted(cols)}")
def summ(tree):
    s = rd(tree, "SUMMARY.txt") or ""
    dig = {}
    for m in re.finditer(r"^QS_DIGEST np=(\d) rank=(\d+) case=(\S+) step=(\d) cells=(\d+) (.*) digest=(\S+)", s, re.M):
        dig[(int(m[1]), int(m[2]), m[3], int(m[4]))] = (m[7], m[6])
    rc = {(m[1], int(m[2])): int(m[3]) for m in re.finditer(r"^MPITEST (\S+) np=(\d) rc=(\d+)", s, re.M)}
    return dig, rc
(db, rb), (dm, rm) = summ("out_branch"), summ("out_main")
same = 0
for k in sorted(set(db) | set(dm)):
    x, y = db.get(k), dm.get(k)
    ok = x is not None and x == y
    same += ok
    print(f"QS_DIGEST np={k[0]} rank={k[1]} case={k[2]} step={k[3]} {'IDENT' if ok else 'DIFF'} branch={x} main={y}")
print(f"QS_DIGEST identical {same}/{len(set(db) | set(dm))}")
for k in sorted(set(rb) | set(rm)):
    print(f"MPITEST {k[0]} np={k[1]} branch_rc={rb.get(k, '-')} main_rc={rm.get(k, '-')}")
