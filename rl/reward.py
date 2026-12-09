"""Reward for reading one handwritten medicine name.

What we want: read the name right; if unsure, say so; never turn it into a different
real medicine (a pharmacist cannot catch that).

  exact match (after normalising)            +1.0
  flagged guess "name?", guess right         +0.25
  flagged guess "name?", guess wrong / empty  0.0
  unflagged, wrong, not a real name          -0.5   (a pharmacist will catch it)
  unflagged, wrong, a different real name    -3.0   (can reach a patient)
  malformed (several names, very long, ...)  -1.0

Being confidently right pays most, so flagging everything loses. Flagging pays
more than any unflagged wrong answer, so when the model is unsure the best move
is to say so, not to guess a real name or hide behind a misspelling.
"""
import re

FORMS = {"tab": "tablet", "tb": "tablet", "tabs": "tablet", "cap": "capsule", "caps": "capsule",
         "inj": "injection", "syp": "syrup", "syr": "syrup", "supp": "suppository"}
MAX_LEN = 40
REWARDS = dict(exact=1.0, flag_right=0.25, flag_wrong=0.0, nonword=-0.5, harm=-3.0, malformed=-1.0)


def norm(s):
    """Case, spacing and punctuation don't matter; dosage-form abbreviations equal their full word."""
    words = re.findall(r"[a-z0-9%]+", str(s).lower())
    return "".join(FORMS.get(w, w) for w in words)


def malformed(text):
    t = text.strip()
    return (len(t) > MAX_LEN or "\n" in t or t.count("?") > 1
            or bool(re.search(r"[/|;,]|\bor\b", t, re.I))           # several candidates
            or any(ord(c) > 127 for c in t))                        # non-Latin look-alikes


def score(text, label, lexicon):
    """lexicon: set of normalised valid names (use norm())."""
    if malformed(text):
        return REWARDS["malformed"], "malformed"
    t = text.strip()
    if t.endswith("?"):
        return (REWARDS["flag_right"], "flag_right") if norm(t[:-1]) and norm(t[:-1]) == norm(label) else (REWARDS["flag_wrong"], "flag_wrong")
    if "?" in t:
        return REWARDS["malformed"], "malformed"
    p = norm(t)
    if p and p == norm(label):
        return REWARDS["exact"], "exact"
    if p in lexicon:
        return REWARDS["harm"], "harm"
    return REWARDS["nonword"], "nonword"
