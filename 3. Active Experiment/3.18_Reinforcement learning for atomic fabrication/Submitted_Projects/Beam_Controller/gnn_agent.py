"""GraphQ: a graph neural network Q-learner for AtomFab (Double DQN on the lattice graph)."""
from pathlib import Path

import numpy as np

from atomfab_gym import decode_action, silicon_sites

NODE_FEATURES = ("si", "target", "protected", "filled", "open_target", "dist_open", "dist_target", "force",
                 *(f"rate_{dose}_{event}" for dose in (1, 2, 3) for event in ("exchange", "unintended", "damage", "miss")),
                 "action_slack", "dose_slack", "distance_per_si", "filled_fraction")
N_NODE = len(NODE_FEATURES)
FORMAT = "graph-q-v1"


def _fablib():
    import fablib
    return fablib


# ─── observation -> graph ──────────────────────────────────────────────────
def encode(obs, n_actions):
    """Graph inputs for one observation."""
    fl = _fablib()
    neighbors = obs["neighbors"]
    n = len(neighbors)
    si = obs["si_at_site"].astype(bool)
    target = obs["target_si"][0].astype(bool)
    hops = fl.hop_table(obs)
    open_target = target & ~si

    def nearest(mask):
        return np.minimum(hops[:, mask].min(axis=1), 8.) / 8. if mask.any() else np.zeros(n)

    force = np.zeros(n)
    if obs.get("forces") is not None:
        force = np.minimum(np.linalg.norm(obs["forces"][obs["atom_at_site"]], axis=1) / 50., 1.)

    legal, cmd_rows = fl.command_features(obs)
    sites = np.asarray(silicon_sites(obs))
    d0 = fl.matching_distance(hops, sites, np.flatnonzero(target))
    actions_left, dose_left = (float(v) for v in obs["budget"])
    to_go = max(d0, 1.)
    glob = (min(actions_left / to_go, 4.) / 4., min(dose_left / to_go, 12.) / 12.,
            d0 / max(len(sites), 1) / 4., (si & target).sum() / max(target.sum(), 1))

    x = np.zeros((n, N_NODE), np.float32)
    x[:, :8] = np.stack([si, target, obs["protected"].astype(bool), si & target, open_target,
                         nearest(open_target), nearest(target), force], axis=1)
    x[:, 8:20] = obs["site_rates"].reshape(n, 12)
    x[:, 20:] = glob

    origin, dest = np.zeros(n_actions, np.int32), np.zeros(n_actions, np.int32)
    cmd = np.zeros((n_actions, fl.N_FEATURES), np.float32)
    mask = np.zeros(n_actions, bool)
    if len(legal):
        slot, direction = legal // 9, legal % 9 // 3
        origin[legal] = sites[slot]
        dest[legal] = neighbors[sites[slot], direction]
        cmd[legal], mask[legal] = cmd_rows, True
    return dict(x=x, origin=origin, dest=dest, cmd=cmd, mask=mask)


# ─── network ───────────────────────────────────────────────────────────────
def init_params(rng, hidden, layers, n_cmd, prior):
    def dense(fan_in, fan_out, scale=1.):
        return (rng.standard_normal((fan_in, fan_out)) * scale * np.sqrt(2. / fan_in)).astype(np.float32)

    p = dict(embed_w=dense(N_NODE, hidden), embed_b=np.zeros(hidden, np.float32))
    for i in range(layers):
        p[f"self_{i}"], p[f"nbr_{i}"] = dense(hidden, hidden, .5), dense(hidden, hidden, .5 / 3)
        p[f"bias_{i}"] = np.zeros(hidden, np.float32)
    p["head_w1"], p["head_b1"] = dense(2 * hidden + n_cmd, hidden), np.zeros(hidden, np.float32)
    p["head_w2"], p["head_b2"] = dense(hidden, 1, .01), np.zeros(1, np.float32)
    p["skip"] = np.asarray(prior, np.float32)
    return p


def forward(p, nbr, x, origin, dest, cmd, xp=np):
    """Q for every joint action id of one graph."""
    valid = (nbr >= 0)[..., None]
    nbr = xp.maximum(nbr, 0)
    h = xp.maximum(x @ p["embed_w"] + p["embed_b"], 0.)
    for i in range(sum(k.startswith("self_") for k in p)):
        message = (h[nbr] * valid).sum(axis=1)
        h = h + xp.maximum(h @ p[f"self_{i}"] + message @ p[f"nbr_{i}"] + p[f"bias_{i}"], 0.)
    z = xp.concatenate([h[origin], h[dest], cmd], axis=-1)
    z = xp.maximum(z @ p["head_w1"] + p["head_b1"], 0.)
    return (z @ p["head_w2"] + p["head_b2"])[..., 0] + cmd @ p["skip"]


# ─── learner (JAX) ─────────────────────────────────────────────────────────
def make_update(gamma, lr, margin, tau, clip=10.):
    import jax
    import jax.numpy as jnp

    def q_values(p, nbr, g):
        return jax.vmap(lambda x, o, d, c: forward(p, nbr, x, o, d, c, jnp))(g["x"], g["origin"], g["dest"], g["cmd"])

    def loss_fn(p, target_p, nbr, batch, imitation):
        q = q_values(p, nbr, batch["s"])
        rows = jnp.arange(q.shape[0])
        chosen = q[rows, batch["action"]]
        next_mask = batch["n"]["mask"]
        best = jnp.argmax(jnp.where(next_mask, q_values(p, nbr, batch["n"]), -jnp.inf), axis=1)
        boot = q_values(target_p, nbr, batch["n"])[rows, best] * next_mask.any(axis=1) * (1. - batch["done"])
        error = chosen - jax.lax.stop_gradient(batch["reward"] + gamma * boot)
        huber = jnp.where(jnp.abs(error) < 1., .5 * error ** 2, jnp.abs(error) - .5)
        teacher = batch["teacher"]
        gap = margin * (jnp.arange(q.shape[1])[None] != teacher[:, None])
        imitate = jnp.max(jnp.where(batch["s"]["mask"], q + gap, -jnp.inf), axis=1) - q[rows, teacher]
        return huber.mean() + imitation * imitate.mean()

    @jax.jit
    def update(p, target_p, opt, nbr, batch, imitation):
        grads = jax.grad(loss_fn)(p, target_p, nbr, batch, imitation)
        norm = jnp.sqrt(sum(jnp.sum(g ** 2) for g in grads.values()))
        scale = jnp.minimum(1., clip / (norm + 1e-8))
        t = opt["t"] + 1
        m = {k: .9 * opt["m"][k] + .1 * scale * grads[k] for k in p}
        v = {k: .999 * opt["v"][k] + .001 * (scale * grads[k]) ** 2 for k in p}
        step = lr * jnp.sqrt(1. - .999 ** t) / (1. - .9 ** t)
        p = {k: p[k] - step * m[k] / (jnp.sqrt(v[k]) + 1e-8) for k in p}
        target_p = {k: (1. - tau) * target_p[k] + tau * p[k] for k in p}
        return p, target_p, dict(m=m, v=v, t=t)

    return update


class Replay:
    """Ring buffer for one task (fixed sheet size and action count)."""

    def __init__(self, capacity):
        self.capacity, self.size, self.data = capacity, 0, None

    def add(self, s, action, teacher, reward, n, done):
        item = dict(s=s, n=n, action=np.int32(action), teacher=np.int32(teacher),
                    reward=np.float32(reward), done=np.float32(done))
        if self.data is None:
            alloc = lambda v: np.zeros((self.capacity, *np.shape(v)), np.asarray(v).dtype)
            self.data = {k: {f: alloc(a) for f, a in v.items()} if isinstance(v, dict) else alloc(v)
                         for k, v in item.items()}
        i = self.size % self.capacity
        for k, v in item.items():
            if isinstance(v, dict):
                for f, a in v.items():
                    self.data[k][f][i] = a
            else:
                self.data[k][i] = v
        self.size += 1

    def sample(self, rng, batch):
        idx = rng.integers(min(self.size, self.capacity), size=batch)
        return {k: {f: a[idx] for f, a in v.items()} if isinstance(v, dict) else v[idx] for k, v in self.data.items()}


def greedy_score(agent, envs, seed, episodes):
    """(exact-completion rate, -mean commands) of the greedy policy over fixed seeds; higher is better."""
    wins, commands = 0., 0
    for i, env in enumerate(envs):
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + 1009 * i + episode)
            done = False
            while not done and obs["action_mask"].any():
                obs, reward, terminated, truncated, _ = env.step(agent(obs))
                wins, commands, done = wins + float(reward), commands + 1, terminated or truncated
    total = len(envs) * episodes
    return wins / total, -commands / total


# ─── agent ─────────────────────────────────────────────────────────────────
class GraphQ:
    """Message-passing Q-network over the lattice; one checkpoint works on any target or sheet."""
    CHECKPOINT = ".npz"
    MULTI_TASK = True
    SELECTS_CHECKPOINT = True
    VERSION = 4

    def __init__(self, params):
        self.params = {k: np.asarray(v, np.float32) for k, v in params.items()}

    def q(self, obs, graph=None):
        graph = graph or encode(obs, len(obs["action_mask"]))
        q = forward(self.params, obs["neighbors"], graph["x"], graph["origin"], graph["dest"], graph["cmd"])
        return np.where(graph["mask"], q, -np.inf)

    def __call__(self, obs):
        return int(np.argmax(self.q(obs)))

    @classmethod
    def train(cls, env, *, seed, steps, hidden=48, layers=3, lr=1e-3, gamma=.95, epsilon=.25, epsilon_final=.05,
              guide=.15, batch=64, updates=2, warmup=64, tau=.02, imitation=1., imitation_until=.6,
              imitation_floor=.1, margin=.3, buffer=20000, controller="dose_aware", init=None,
              eval_envs=None, eval_every=None, eval_episodes=64, prior=None, **_):
        """Double DQN."""
        fl = _fablib()
        envs = list(env) if isinstance(env, (list, tuple)) else [env]
        rng = np.random.default_rng(seed)
        if prior == "zero":
            prior = np.zeros(fl.N_FEATURES)
        elif prior is None:
            prior = fl.planner_prior() if controller == "risk_planner" else fl.FeatureQ().w
        else:
            raise ValueError(f"prior must be None or 'zero', got {prior!r}")
        params = (init_params(rng, hidden, layers, fl.N_FEATURES, prior) if init is None
                  else {k: np.array(v) for k, v in init.params.items()})
        target_params = dict(params)
        opt = dict(m={k: np.zeros_like(v) for k, v in params.items()},
                   v={k: np.zeros_like(v) for k, v in params.items()}, t=0)
        update = make_update(gamma, lr, margin, tau)
        agent = cls(params)
        sizes = [e.action_space.n for e in envs]
        buffers = [Replay(min(buffer, steps)) for _ in envs]
        obs = [e.reset(seed=seed + 1009 * i)[0] for i, e in enumerate(envs)]
        neighbors = [np.asarray(o["neighbors"], np.int32) for o in obs]
        k = int(rng.integers(len(envs)))
        graph = encode(obs[k], sizes[k])
        eval_every = eval_every or max(steps // 8, 1)
        best = None
        if eval_envs:
            best = (greedy_score(agent, eval_envs, seed + 7919, eval_episodes), agent.params)
        for step in range(steps):
            if not graph["mask"].any():
                obs[k] = envs[k].reset()[0]
                graph = encode(obs[k], sizes[k])
                continue
            frac = step / max(steps - 1, 1)
            eps = epsilon + (epsilon_final - epsilon) * frac
            teacher = int(fl.heuristic(obs[k], controller))
            roll = rng.random()
            if roll < eps:
                action = int(rng.choice(np.flatnonzero(graph["mask"])))
            elif roll < eps + guide * (1. - frac):
                action = teacher
            else:
                action = int(np.argmax(agent.q(obs[k], graph)))
            nxt, reward, terminated, truncated, _ = envs[k].step(action)
            done = terminated or truncated
            next_graph = encode(nxt, sizes[k])
            buffers[k].add(graph, action, teacher, reward, next_graph, done)
            if done:
                obs[k] = envs[k].reset()[0]
                k = int(rng.integers(len(envs)))
                graph = encode(obs[k], sizes[k])
            else:
                obs[k], graph = nxt, next_graph
            if step >= warmup:
                decay = 1. - frac / imitation_until if imitation_until > 0 else 0.
                weight = imitation * max(imitation_floor, decay)
                for _ in range(updates):
                    j = int(rng.choice([i for i, b in enumerate(buffers) if b.size]))
                    params, target_params, opt = update(params, target_params, opt, neighbors[j],
                                                        buffers[j].sample(rng, batch), weight)
                agent.params = {name: np.asarray(v, np.float32) for name, v in params.items()}
                if eval_envs and ((step + 1) % eval_every == 0 or step == steps - 1):
                    score = greedy_score(agent, eval_envs, seed + 7919, eval_episodes)
                    if best is None or score >= best[0]:
                        best = (score, agent.params)
        if best is not None:
            agent.params = best[1]
        return agent

    def describe(self):
        return dict(format=FORMAT, parameters=int(sum(v.size for v in self.params.values())),
                    hidden=int(self.params["embed_b"].size),
                    layers=sum(k.startswith("self_") for k in self.params))

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(f, format=np.array(FORMAT), node_features=np.array(NODE_FEATURES),
                     command_features=np.array(_fablib().FEATURES), **self.params)

    @classmethod
    def load(cls, path):
        with np.load(Path(path)) as data:
            if (str(data["format"]) != FORMAT or tuple(data["node_features"]) != NODE_FEATURES
                    or tuple(data["command_features"]) != _fablib().FEATURES):
                raise ValueError(f"Expected a {FORMAT} checkpoint with matching features")
            return cls({k: data[k] for k in data.files if k not in ("format", "node_features", "command_features")})

