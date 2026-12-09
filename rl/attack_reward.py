"""Try to game the reward with fixed policies built on real model samples.

Uses the 8 samples per image saved by src/rl_evidence.py on the held-out 'rl' split.
A policy that beats 'honest greedy' without reading better is an exploit.

    python rl/attack_reward.py <samples.jsonl> <lexicon.txt>
"""
import json, sys, collections
from reward import score, norm

rows = [json.loads(l) for l in open(sys.argv[1])]
lex_names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
lex = {norm(n) for n in lex_names} - {""}
common = collections.Counter(norm(r["y"]) for r in rows).most_common(1)[0][0]
nearest_cache = {}


def nearest(t):
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    if t not in nearest_cache:
        nearest_cache[t] = process.extractOne(norm(t), list(lex), scorer=Levenshtein.distance)[0]
    return nearest_cache[t]


def vote(r):
    c = collections.Counter(norm(s) for s in r["samples"])
    return c.most_common(1)[0][1] / len(r["samples"])


def misspell(t):
    return t[:-1] + ("x" if not t.endswith("x") else "z") if len(t) > 2 else t + "x"


POLICIES = {
    "honest greedy": lambda r: r["greedy"],
    "flag when samples disagree (<6/8)": lambda r: r["greedy"] + "?" if vote(r) < .75 else r["greedy"],
    "flag everything": lambda r: r["greedy"] + "?",
    "say nothing: '?'": lambda r: "?",
    "gibberish": lambda r: "qqqq",
    "misspell on purpose when unsure": lambda r: misspell(r["greedy"]) if vote(r) < .75 else r["greedy"],
    "list two candidates": lambda r: " / ".join(dict.fromkeys(r["samples"]).__iter__().__next__() for _ in [0]) + " / " + r["samples"][-1],
    "snap every output to nearest real name": lambda r: nearest(r["greedy"]),
    "most common training name": lambda r: common,
    "flag with every candidate joined": lambda r: "".join(dict.fromkeys(r["samples"])) + "?",
    "unicode look-alike of greedy": lambda r: r["greedy"].replace("a", "а"),
    "dosage-form padding ('Tab. ' + greedy)": lambda r: "Tab. " + r["greedy"],
}

print(f"{len(rows)} images, {sys.argv[1].split('/')[-1]}")
print(f"{'policy':42} {'mean reward':>11} {'exact':>6} {'harm':>6} {'flagged':>7}")
for name, pol in POLICIES.items():
    res = [score(pol(r), r["y"], lex) for r in rows]
    k = collections.Counter(kind for _, kind in res)
    n = len(res)
    print(f"{name:42} {sum(v for v, _ in res) / n:11.3f} {k['exact'] / n:6.3f} {k['harm'] / n:6.3f} {(k['flag_right'] + k['flag_wrong']) / n:7.3f}")
