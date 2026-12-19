"""Toy simulation of when repeated queries can dominate a single query
(arXiv:2612.29194, Han, Lyu, Xu & Zhou, submitted 17 Dec 2026).

World: n binary questions.  Querying question i returns +1 with probability
p_i = (1 + mu_i) / 2, independently each time; mu_i in [-1, 1] is the unknown
response mean.  Outcomes y have mean theta, and the only assumption is
average competence mu . theta > 0 (the single-query baseline beats random
guessing on average).  A procedure dominates the baseline iff its mean
prediction psi(mu) equals c(mu) * mu for a common factor
1 <= c(mu) <= 1 / ||mu||_inf (Proposition 2.5).  The oracle factor is
1 / ||mu||_inf; the deficit eta = 1 - ||mu||_inf * c(mu) is the fraction of
the oracle's advantage over random guessing that is not captured.

Implemented exactly (binomial expectations, no Monte Carlo except where
noted):

* D_K(u) = 2 * sum_{w<=u} C(K, w) / C(K, u) - 1 for u <= (K-1)/2, symmetric
  (eq. 3.5).  E[sign(2u-K)] = mu * E[D_K(u)] for u ~ Bin(K, p): E[D_K] is the
  amplification factor of a K-query majority vote on one question.
* Algorithm 1 / Theorem 3.1: under odd caps k_i the uniformly optimal
  dominating procedure has c*(mu) = E[min_j D_{k_j}(u_j)] and scores f*_i(u)
  from eq. (3.9) (equal caps: eq. 3.7).
* Baselines that do NOT dominate in general: separate majority votes, the
  plug-in rule xbar / ||xbar||_inf, majority-or-random (optimal only at
  K = 3, 5), and tempered majority alpha*majority + (1-alpha)*sample mean.
* Algorithm 2 for budgets B = 2n + r (1 <= r <= n), factor
  1 + (r / (n 2^n)) (3/2)^{r-1} Q(mu), Q = prod_j (1 - mu_j^2) (Prop. 4.1);
  no dominating procedure improves on the baseline for B <= 2n.
* Algorithm 3 two-stage allocation under a total budget B (inverse-squared
  empirical-gap weights), evaluated by exact enumeration of the first stage.
* Local limit F_tau(h) = E[(sigma_tau Z - |h|)_+] / tau,
  sigma_tau = 2 sqrt(1 - tau^2) (Theorem 4.3), and the even-cap factors
  c_pm(mu) = 1 + Q(mu) (3/8 +- mu_1 mu_2 / 8) at n = 2, k = (4, 4)
  (Remark 3.3: no uniformly optimal rule).
"""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np


# --------------------------------------------------------------------------
# Binomial basics
# --------------------------------------------------------------------------

def binom_pmf(k: int, p: float) -> np.ndarray:
    """P(u = 0..k) for u ~ Bin(k, p), via log-gamma (stable for large k)."""
    if p <= 0.0:
        out = np.zeros(k + 1)
        out[0] = 1.0
        return out
    if p >= 1.0:
        out = np.zeros(k + 1)
        out[k] = 1.0
        return out
    # anchor at the mode (single log-gamma) and recur outward with cumprod,
    # so large k neither underflows nor needs a Python loop over u
    mode = min(k, int((k + 1) * p))
    logpmf_mode = (
        math.lgamma(k + 1)
        - math.lgamma(mode + 1)
        - math.lgamma(k - mode + 1)
        + mode * math.log(p)
        + (k - mode) * math.log1p(-p)
    )
    pmf = np.empty(k + 1)
    pmf[mode] = math.exp(logpmf_mode)
    if mode < k:
        u = np.arange(mode, k, dtype=float)
        ratios = (k - u) / (u + 1.0) * (p / (1.0 - p))
        pmf[mode + 1 :] = pmf[mode] * np.cumprod(ratios)
    if mode > 0:
        u = np.arange(mode, 0, -1, dtype=float)
        ratios = u / (k - u + 1.0) * ((1.0 - p) / p)
        pmf[mode - 1 :: -1] = pmf[mode] * np.cumprod(ratios)
    return pmf / pmf.sum()


@functools.lru_cache(maxsize=None)
def d_values(k: int) -> np.ndarray:
    """D_k(m) for minority counts m = 0..(k-1)/2 (odd k), eq. (3.5).

    D_k(m) = 2 * S(m) - 1 with S(m) = sum_{w<=m} C(k, w) / C(k, m), computed
    by S(m+1) = S(m) * (m+1)/(k-m) + 1, so it is O(k) and stable for k in
    the thousands.  D_k(0) = 1 and D_k is strictly increasing in m for
    k >= 3: closer votes allow larger amplification.
    """
    assert k % 2 == 1 and k >= 1
    ell = (k - 1) // 2
    out = np.empty(ell + 1)
    s = 1.0
    out[0] = 1.0
    for m in range(ell):
        s = s * (m + 1) / (k - m) + 1.0
        out[m + 1] = 2.0 * s - 1.0
    return out


def minority_dist(k: int, mu: float) -> np.ndarray:
    """P(min(u, k-u) = m), m = 0..(k-1)/2, u ~ Bin(k, (1+mu)/2)."""
    pmf = binom_pmf(k, (1.0 + mu) / 2.0)
    ell = (k - 1) // 2
    return pmf[: ell + 1] + pmf[k : k - ell - 1 : -1]


def majority_factor(k: int, mu: float) -> float:
    """E[D_k(u)]: amplification of a k-query majority vote on one question."""
    return float(minority_dist(k, mu) @ d_values(k))


# --------------------------------------------------------------------------
# Optimal dominating rule under odd caps (Algorithm 1, Theorem 3.1)
# --------------------------------------------------------------------------

def c_star(mu, caps) -> float:
    """c*(mu) = E[min_j D_{k_j}(u_j)] exactly, via the survival integral
    E[X] = 1 + int_1^inf prod_j P(D_{k_j} > t) dt (X >= 1), piecewise
    constant between the sorted distinct D values."""
    mu = list(mu)
    caps = list(caps)
    assert len(mu) == len(caps) and all(k % 2 == 1 for k in caps)
    per_q = []
    thresholds = [1.0]
    for m_i, k in zip(mu, caps):
        d = d_values(k)
        dist = minority_dist(k, m_i)
        suffix = np.concatenate([np.cumsum(dist[::-1])[::-1], [0.0]])
        # P(D > t) for t in [d[m], d[m+1]) equals suffix[m+1]
        per_q.append((d, suffix))
        thresholds.extend(d[1:].tolist())
    ts = np.unique(np.array(thresholds))
    # survival of the minimum on each interval [ts[s], ts[s+1])
    surv = np.ones(len(ts) - 1)
    for d, suffix in per_q:
        idx = np.searchsorted(d, ts[:-1], side="right")  # first m with d[m] > t
        surv *= suffix[np.minimum(idx, len(d))]
    return float(1.0 + np.sum(np.diff(ts) * surv))


def f_star(counts, caps) -> np.ndarray:
    """Optimal scores f*_i(u) from eq. (3.9).  counts[i] = #positive of caps[i]."""
    counts = list(counts)
    caps = list(caps)
    n = len(caps)
    xbar = np.array([(2 * u - k) / k for u, k in zip(counts, caps)])
    m = [min(u, k - u) for u, k in zip(counts, caps)]
    d = [d_values(k) for k in caps]
    d_star = min(d[j][m[j]] for j in range(n))
    out = np.empty(n)
    for i in range(n):
        k = caps[i]
        # v_i = max{v <= m_i : D_{k_i}(v) <= D*}
        v = int(np.searchsorted(d[i], d_star + 1e-12, side="right") - 1)
        v = max(0, min(v, m[i]))
        ratio = math.comb(k, v) / math.comb(k, m[i])
        bracket = 1.0 + d[i][v] - 2.0 * d_star * (1.0 - v / k)
        out[i] = d_star * xbar[i] + math.copysign(1.0, xbar[i]) * ((-1) ** (m[i] - v)) * ratio * bracket
    return out


def deficit(mu, c: float) -> float:
    """eta = 1 - ||mu||_inf * c."""
    return 1.0 - max(abs(x) for x in mu) * c


def accuracy(mu, theta, psi) -> float:
    """Expected average accuracy 1/2 + theta . psi / (2n)."""
    n = len(mu)
    return 0.5 + float(np.dot(theta, psi)) / (2 * n)


# --------------------------------------------------------------------------
# Mean predictions psi(mu) of competing rules (equal odd cap K unless noted)
# --------------------------------------------------------------------------

def psi_baseline(mu):
    return np.array(mu, dtype=float)


def psi_oracle(mu):
    mu = np.array(mu, dtype=float)
    return mu / np.max(np.abs(mu))


def psi_majority(mu, caps):
    return np.array([m * majority_factor(k, m) for m, k in zip(mu, caps)])


def psi_tempered(mu, caps, alpha: float):
    """alpha * majority + (1 - alpha) * sample mean, per question."""
    return alpha * psi_majority(mu, caps) + (1 - alpha) * np.array(mu, dtype=float)


def _enumerate_counts(mu, caps):
    """Yield (counts, probability) over the full count grid."""
    pmfs = [binom_pmf(k, (1.0 + m) / 2.0) for m, k in zip(mu, caps)]
    for counts in itertools.product(*[range(k + 1) for k in caps]):
        prob = 1.0
        for j, u in enumerate(counts):
            prob *= pmfs[j][u]
        yield counts, prob


def psi_plugin(mu, caps):
    """Plug-in rule xbar / ||xbar||_inf, exact by enumeration (small grids)."""
    psi = np.zeros(len(mu))
    for counts, prob in _enumerate_counts(mu, caps):
        xbar = np.array([(2 * u - k) / k for u, k in zip(counts, caps)])
        psi += prob * xbar / np.max(np.abs(xbar))
    return psi


def psi_majority_or_random(mu, caps):
    """Majority on questions attaining the largest vote margin, one uniformly
    random observed response (mean xbar_i) on the rest.  Equal caps."""
    assert len(set(caps)) == 1
    psi = np.zeros(len(mu))
    for counts, prob in _enumerate_counts(mu, caps):
        xbar = np.array([(2 * u - k) / k for u, k in zip(counts, caps)])
        top = np.max(np.abs(xbar))
        f = np.where(np.abs(xbar) >= top - 1e-12, np.sign(xbar), xbar)
        psi += prob * f
    return psi


def psi_optimal_enum(mu, caps):
    """E[f*(u)] by enumeration; should equal c*(mu) * mu (Theorem 3.1)."""
    psi = np.zeros(len(mu))
    for counts, prob in _enumerate_counts(mu, caps):
        psi += prob * f_star(counts, caps)
    return psi


def ratio_spread(mu, psi) -> float:
    """max_i psi_i/mu_i - min_i psi_i/mu_i over mu_i != 0.  Zero iff psi is a
    common multiple of mu (necessary for dominance, Proposition 2.5)."""
    ratios = [p / m for m, p in zip(mu, psi) if abs(m) > 1e-12]
    return max(ratios) - min(ratios)


def worst_theta_gain(mu, psi, grid: int = 201) -> float:
    """min over theta in a grid on [-1,1]^n with mu.theta >= 0.002 of the
    accuracy gain theta.(psi-mu)/(2n) over the baseline.  Negative means the
    rule can underperform the baseline despite average competence."""
    mu = np.array(mu, dtype=float)
    delta = np.array(psi, dtype=float) - mu
    n = len(mu)
    axis = np.linspace(-1, 1, grid)
    best = math.inf
    for theta in itertools.product(axis, repeat=n):
        theta = np.array(theta)
        if mu @ theta >= 0.002:
            best = min(best, float(theta @ delta) / (2 * n))
    return best


# --------------------------------------------------------------------------
# Algorithm 2: budget B = 2n + r (Proposition 4.1)
# --------------------------------------------------------------------------

def alg2_factor(mu, r: int) -> float:
    n = len(mu)
    q = math.prod(1.0 - m * m for m in mu)
    return 1.0 + (r / (n * 2**n)) * (1.5 ** (r - 1)) * q


def psi_alg2_enum(mu, r: int):
    """Exact E[prediction] of Algorithm 2 by enumerating the random subset S
    and all responses (small n)."""
    n = len(mu)
    psi = np.zeros(n)
    subsets = list(itertools.combinations(range(n), r))
    for subset in subsets:
        s = set(subset)
        # responses: 2 per outside question, 3 per inside question
        ranges = [range(3) if j in s else range(2) for j in range(n)]
        # encode each question's responses as counts of +1 among its draws,
        # but the first response matters outside S / on fallback, so
        # enumerate sign tuples directly
        sign_ranges = [
            list(itertools.product([-1, 1], repeat=3 if j in s else 2)) for j in range(n)
        ]
        for signs in itertools.product(*sign_ranges):
            prob = 1.0 / len(subsets)
            for j in range(n):
                p = (1.0 + mu[j]) / 2.0
                for x in signs[j]:
                    prob *= p if x == 1 else 1.0 - p
            outside = [j for j in range(n) if j not in s]
            check = all(signs[j][0] != signs[j][1] for j in outside)
            f = np.empty(n)
            for j in outside:
                f[j] = signs[j][0]
            inside = sorted(s)
            if check:
                counts = [sum(1 for x in signs[j] if x == 1) for j in inside]
                f_inside = f_star(counts, [3] * r)
                for j, val in zip(inside, f_inside):
                    f[j] = val
            else:
                for j in inside:
                    f[j] = signs[j][0]
            psi += prob * f
    return psi


# --------------------------------------------------------------------------
# Algorithm 3: two-stage allocation under total budget B
# --------------------------------------------------------------------------

def two_stage_params(n: int, budget: int):
    """(L_B, lambda_B) from eq. (4.6)."""
    if n == 2 or budget < 9 * n * n:
        return 0, 1.0
    raw = math.sqrt(budget) / n
    L = int(raw)
    if L % 2 == 0:
        L -= 1
    L = max(L, 1)
    lam2 = min(1.0, math.log(math.log(budget)) / L)
    return L, math.sqrt(lam2)


def allocate_caps(gaps, budget: int, L: int, lam: float):
    """Second-stage odd caps from empirical gaps (Algorithm 3, step 8)."""
    n = len(gaps)
    T = (budget - n * L - 3 * n) // 2
    w = np.array([1.0 / (lam * lam + g * g) for g in gaps])
    w = w / w.sum()
    raw = T * w
    t = np.floor(raw).astype(int)
    remainder = T - int(t.sum())
    order = np.argsort(-(raw - t), kind="stable")
    for j in order[:remainder]:
        t[j] += 1
    return [3 + 2 * int(x) for x in t]


def two_stage_c(mu, budget: int):
    """E[c*_{k_hat}(mu)] over the first stage, exact by enumerating first-stage
    counts aggregated by |xbar| pattern.  Returns (expected c, expected caps)."""
    n = len(mu)
    L, lam = two_stage_params(n, budget)
    if L == 0:
        gaps = [0.0] * n
        caps = allocate_caps(gaps, budget, 0, lam)
        return c_star(mu, caps), np.array(caps, dtype=float)
    # distribution of |xbar_i| for each question
    abs_dists = []
    for m_i in mu:
        pmf = binom_pmf(L, (1.0 + m_i) / 2.0)
        dist = {}
        for u in range(L + 1):
            a = abs(2 * u - L) / L
            dist[a] = dist.get(a, 0.0) + pmf[u]
        abs_dists.append(sorted(dist.items()))
    total_c = 0.0
    total_caps = np.zeros(n)
    for combo in itertools.product(*abs_dists):
        prob = math.prod(p for _, p in combo)
        if prob < 1e-15:
            continue
        abs_means = [a for a, _ in combo]
        top = max(abs_means)
        gaps = [top - a for a in abs_means]
        caps = allocate_caps(gaps, budget, L, lam)
        total_c += prob * c_star(mu, caps)
        total_caps += prob * np.array(caps, dtype=float)
    return total_c, total_caps


def equal_caps(n: int, budget: int):
    """Largest odd K with nK <= budget, for every question."""
    K = budget // n
    if K % 2 == 0:
        K -= 1
    return [max(K, 1)] * n


# --------------------------------------------------------------------------
# Local limit and even caps
# --------------------------------------------------------------------------

def f_tau(tau: float, h: float) -> float:
    """F_tau(h) = E[(sigma Z - |h|)_+] / tau, sigma = 2 sqrt(1 - tau^2)."""
    sigma = 2.0 * math.sqrt(1.0 - tau * tau)
    a = abs(h) / sigma
    phi = math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)
    tail = 0.5 * math.erfc(a / math.sqrt(2))
    return (sigma * phi - abs(h) * tail) / tau


def even_cap_factors(mu):
    """c_+, c_- at n = 2, k = (4, 4) (Remark 3.3)."""
    q = (1 - mu[0] ** 2) * (1 - mu[1] ** 2)
    return 1 + q * (3 / 8 + mu[0] * mu[1] / 8), 1 + q * (3 / 8 - mu[0] * mu[1] / 8)
