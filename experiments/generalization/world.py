"""Vectorized MPE2 1.2.0 default physics, discrete controls, 25 simultaneous cycles.
Index 0 is the adversary. The two allied players act as one controller in Adversary.
"""

import numpy as np

DIRECTIONS = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)], float)
DIMENSIONS = {
    "push": ((8, 5), (19, 5)),
    "tag": ((12, 5), (10, 5)),
    "adversary": ((8, 5), (20, 25)),
}


def distance(x):
    return np.sqrt(np.sum(x * x, axis=-1))


class World:
    def __init__(self, name, n, rng):
        self.name = name
        self.n = n
        self.players = 3 if name == "adversary" else 2
        self.goal = None if name == "tag" else rng.integers(2, size=n)
        self.pos = rng.uniform(-1, 1, (n, self.players, 2))
        self.vel = np.zeros_like(self.pos)
        lim = 0.9 if name == "tag" else 1.0
        self.landmarks = rng.uniform(-lim, lim, (n, 2, 2))
        if name != "tag":
            self.target = self.landmarks[np.arange(n), self.goal]
        if name == "push":
            self.colors = np.full((n, 3), 0.25)
            self.colors[np.arange(n), 1 + self.goal] += 0.5
            self.marks = np.broadcast_to([0.1, 0.9, 0.1, 0.1, 0.1, 0.9], (n, 6))

    def observe(self):
        p, v = self.pos, self.vel
        marks = [
            (self.landmarks - p[:, j, None, :]).reshape(self.n, 4)
            for j in range(self.players)
        ]
        relative = p[:, 1] - p[:, 0]
        if self.name == "tag":
            a = [v[:, 0], p[:, 0], marks[0], relative, v[:, 1]]
            b = [v[:, 1], p[:, 1], marks[1], -relative]
        elif self.name == "push":
            a = [v[:, 0], marks[0], relative]
            b = [
                v[:, 1],
                self.target - p[:, 1],
                self.colors,
                marks[1],
                self.marks,
                -relative,
            ]
        else:
            a = [marks[0], relative, p[:, 2] - p[:, 0]]
            b = []
            for i in (1, 2):
                b.extend(
                    [
                        self.target - p[:, i],
                        marks[i],
                        p[:, 0] - p[:, i],
                        p[:, 3 - i] - p[:, i],
                    ]
                )
        return np.column_stack(a).astype(np.float32), np.column_stack(b).astype(
            np.float32
        )

    def step(self, a, b):
        if self.name == "adversary":
            f = DIRECTIONS[np.stack([a, b // 5, b % 5], axis=1)] * 5.0
        else:
            tag = self.name == "tag"
            f = (
                DIRECTIONS[np.stack([a, b], axis=1)]
                * np.array([3.0, 4.0] if tag else [5.0, 5.0])[None, :, None]
            )

            def contact(delta, r):
                d = distance(delta)
                penetration = 0.001 * np.logaddexp(0.0, (r - d) * 1000.0)
                return (100 * delta / d.clip(1e-15)[:, None]) * penetration[:, None]

            force = contact(self.pos[:, 0] - self.pos[:, 1], 0.125 if tag else 0.1)
            f[:, 0] += force
            f[:, 1] -= force
            if tag:
                for i in (0, 1):
                    for j in (0, 1):
                        f[:, i] += contact(
                            self.pos[:, i] - self.landmarks[:, j],
                            (0.075, 0.05)[i] + 0.2,
                        )
        self.pos += self.vel * 0.1
        self.vel *= 0.75
        self.vel += f * 0.1
        if self.name == "tag":
            speed = distance(self.vel)
            cap = np.array([1.0, 1.3])
            self.vel = np.where(
                (speed > cap)[:, :, None],
                self.vel / speed.clip(1e-15)[:, :, None] * cap[None, :, None],
                self.vel,
            )
            hits = 10.0 * (distance(self.pos[:, 0] - self.pos[:, 1]) < 0.125)
            x = np.abs(self.pos[:, 1])
            boundary = np.where(
                x < 1, np.maximum(0, (x - 0.9) * 10), np.minimum(10, np.exp(2 * x - 2))
            ).sum(1)
            return np.stack([hits, -hits - boundary], 1)
        dist = distance(self.pos - self.target[:, None, :])
        adv = dist[:, 0]
        near = dist[:, 1:].min(1)
        if self.name == "push":
            return np.stack([near - adv, -near], 1)
        return np.stack([-adv, adv - near], 1)


def utility(name, rewards):
    """Zero-sum objective for adversary. Retain native reward pairs for reporting."""
    if name == "tag":
        return -rewards[:, 1] / 10
    if name == "push":
        return rewards[:, 0] / 2
    return -rewards[:, 1] / 2
