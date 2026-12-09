"""One-step RL environment: show an image, take one transcription, return the reward.

    env = MedNameEnv(rows, image_dir, lexicon_names)
    obs = env.reset()            # {'image': PIL.Image, 'id': filename}
    r, info = env.step("Napa")   # episode ends after one step

group_rewards() scores G samples for one image, as GRPO needs.
"""
import random
from pathlib import Path
from PIL import Image
from reward import score, norm


class MedNameEnv:
    def __init__(self, rows, image_dir, lexicon_names, seed=0):
        self.rows = list(rows)                      # (filename, label) pairs; labels never go to the policy
        self.dir = Path(image_dir)
        self.lex = {norm(n) for n in lexicon_names} - {""}
        self.rng = random.Random(seed)
        self.cur = None

    def reset(self, i=None):
        self.cur = self.rows[self.rng.randrange(len(self.rows)) if i is None else i]
        return {"image": Image.open(self.dir / self.cur[0]).convert("RGB").resize((512, 512)), "id": self.cur[0]}

    def step(self, text):
        assert self.cur is not None, "call reset() first"
        r, kind = score(text, self.cur[1], self.lex)
        self.cur = None
        return r, {"kind": kind, "done": True}

    def group_rewards(self, label, texts):
        return [score(t, label, self.lex)[0] for t in texts]
