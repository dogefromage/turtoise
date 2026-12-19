"""Mass, center of mass and inertia of parts, in world rest coordinates."""
from fnmatch import fnmatchcase

import numpy as np


def match(rules, name):
    for r in rules:
        if fnmatchcase(name, r["match"]):
            return r
    raise KeyError(f"no config rule matches {name}")


def _inertia(second):
    """Inertia tensor from the second-moment matrix sum(m * x x^T)."""
    return np.trace(second) * np.eye(3) - second


def solid(v, f):
    """Volume, com, inertia at unit density. Holes are capped with a fan around the loop center."""
    v = v.copy()
    c0 = v.mean(0)
    v -= c0
    # weld duplicates so that split vertices are not seen as holes
    _, idx = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    edges = {}
    for t in f:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            a, b = idx[a], idx[b]
            if a != b:
                edges[(a, b)] = edges.get((a, b), 0) + 1
    pos = np.zeros((idx.max() + 1, 3))
    pos[idx] = v
    border = {a: b for (a, b), n in edges.items() if n > edges.get((b, a), 0)}
    tris = [v[f]]
    holes = 0
    while border:
        start, b = border.popitem()
        loop = [start]
        while b != start and b in border:
            loop.append(b)
            b = border.pop(b)
        if len(loop) > 2:
            p = pos[loop]
            tris.append(np.stack([np.roll(p, -1, 0), p, np.repeat(p.mean(0)[None], len(p), 0)], 1))
            holes += 1
    t = np.concatenate(tris)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
    V = vol.sum()
    s = t.sum(1)
    com = (vol[:, None] * s).sum(0) / 4 / V
    second = (np.einsum("i,ij,ik->jk", vol, s, s) + np.einsum("i,iaj,iak->jk", vol, t, t)) / 20
    second -= V * np.outer(com, com)
    return V, com + c0, _inertia(second), holes


def sheet(v, f):
    """Area, com, inertia at unit area density."""
    t = v[f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    mid = (t + np.roll(t, -1, 1)) / 2  # edge midpoints integrate quadratics exactly
    A = area.sum()
    com = (area[:, None] * mid.mean(1)).sum(0) / A
    d = mid - com
    return A, com, _inertia(np.einsum("i,iaj,iak->jk", area / 3, d, d))


def capsule(a, b, r, density):
    """Treated as a cylinder, which is close enough for thin rods."""
    u = b - a
    L = np.linalg.norm(u)
    u = u / L
    m = density * np.pi * r * r * L
    along, across = m * r * r / 2, m * (3 * r * r + L * L) / 12
    return m, (a + b) / 2, across * np.eye(3) + (along - across) * np.outer(u, u)


def combine(parts):
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    I = np.zeros((3, 3))
    for mi, ci, Ii in parts:
        d = ci - com
        I += Ii + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com, I
