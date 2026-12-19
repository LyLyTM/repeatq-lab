"""Benchmarks for repeatq-lab: 15 tables, all exact binomial expectations
(no Monte Carlo).  Run: python3 benchmarks/bench_repeatq.py"""

import math
import time

import numpy as np

from repeatq_lab.core import (
    accuracy,
    alg2_factor,
    c_star,
    d_values,
    deficit,
    equal_caps,
    even_cap_factors,
    f_star,
    f_tau,
    majority_factor,
    psi_baseline,
    psi_majority,
    psi_majority_or_random,
    psi_oracle,
    psi_plugin,
    psi_tempered,
    ratio_spread,
    two_stage_c,
    worst_theta_gain,
)


def table(title):
    print(f"\n## {title}")


def main():
    t0 = time.time()

    table("1. Example 1 of the paper: mu=(0.8,0.4) (yes-prob 0.9/0.7), accuracy vs K")
    mu = [0.8, 0.4]
    for theta in [(1, 1), (1, -1)]:
        print(f"theta={theta} baseline={accuracy(mu, theta, psi_baseline(mu)):.4f} "
              f"oracle={accuracy(mu, theta, psi_oracle(mu)):.4f}")
        for k in (1, 3, 5, 9, 21, 101):
            maj = accuracy(mu, theta, psi_majority(mu, [k, k]))
            opt = accuracy(mu, theta, c_star(mu, [k, k]) * np.array(mu))
            print(f"  K={k:4d} majority={maj:.4f} optimal-dominating={opt:.4f}")

    table("2. c*(mu) and deficit eta vs K, n=2 configurations")
    for mu in [(0.8, 0.4), (0.6, 0.6), (0.6, 0.2), (0.3, 0.3), (0.9, 0.85)]:
        row = []
        for k in (3, 5, 9, 21, 101):
            c = c_star(list(mu), [k, k])
            row.append(f"K{k}: c={c:.4f} eta={deficit(mu, c):.4f}")
        print(f"mu={mu} oracle-c={1/max(abs(x) for x in mu):.4f} " + " | ".join(row))

    table("3. Non-dominating rules: ratio spread psi_i/mu_i and worst-theta gain (mu=(0.6,0.2))")
    mu = [0.6, 0.2]
    for k in (3, 5, 7, 11):
        for name, psi in [
            ("majority", psi_majority(mu, [k, k])),
            ("plug-in", psi_plugin(mu, [k, k])),
            ("maj-or-random", psi_majority_or_random(mu, [k, k])),
            ("tempered a=0.5", psi_tempered(mu, [k, k], 0.5)),
            ("optimal", c_star(mu, [k, k]) * np.array(mu)),
        ]:
            print(f"K={k:2d} {name:15s} spread={ratio_spread(mu, psi):.4f} "
                  f"worst-theta gain={worst_theta_gain(mu, psi):+.5f}")

    table("4. f* scores vs sample mean and plug-in, n=2 positive majorities")
    for k, counts in [(5, (3, 4)), (7, (3, 5)), (7, (4, 5)), (11, (6, 7)), (11, (6, 10))]:
        f = f_star(list(counts), [k, k])
        xbar = [(2 * u - k) / k for u in counts]
        plugin = xbar[0] / max(abs(x) for x in xbar)
        print(f"K={k:2d} counts={counts} f*_small={f[0]:+.4f} xbar={xbar[0]:+.4f} plug-in={plugin:+.4f}")

    table("5. Majority-or-random vs optimal: c implied per coordinate (mu=(0.6,0.2))")
    mu = [0.6, 0.2]
    for k in (3, 5, 7, 9, 11, 15):
        psi = psi_majority_or_random(mu, [k, k])
        print(f"K={k:2d} ratios={psi[0]/mu[0]:.4f}/{psi[1]/mu[1]:.4f} c*={c_star(mu, [k, k]):.4f}")

    table("6. Collection size: c*-1 decays exponentially in n (Remark 3.2), mu_i=0.5")
    for k in (3, 5, 9, 21):
        row = []
        for n in (2, 5, 10, 20, 50):
            c = c_star([0.5] * n, [k] * n)
            bound = (d_values(k)[-1] - 1) * (1 - 2 ** (1 - k)) ** n
            row.append(f"n{n}: {c-1:.2e} (bound {bound:.2e})")
        print(f"K={k:2d} " + " | ".join(row))

    table("7. One near-deterministic question strangles the whole collection (n=3, K=21)")
    for m1 in (0.5, 0.8, 0.95, 0.99, 0.999, 1.0):
        mu = [m1, 0.5, 0.5]
        c = c_star(mu, [21] * 3)
        print(f"mu1={m1:.3f} c*={c:.5f} eta={deficit(mu, c):.4f} "
              f"P(unanimous q1)={((1+m1)/2)**21 + ((1-m1)/2)**21:.4f}")

    table("8. Unequal caps: where should a fixed budget go? mu=(0.6,0.55,0.2), sum caps=63")
    mu = [0.6, 0.55, 0.2]
    for caps in [(21, 21, 21), (41, 11, 11), (11, 41, 11), (11, 11, 41),
                 (31, 31, 1), (61, 1, 1), (3, 3, 57)]:
        c = c_star(mu, list(caps))
        print(f"caps={caps} c*={c:.4f} eta={deficit(mu, c):.4f}")

    table("9. Algorithm 2 budgets B=2n+r vs equal odd caps (which give c=1 below 3n)")
    for mu in [(0.8, 0.4), (0.6, 0.6, 0.6), (0.5, 0.5, 0.5, 0.5)]:
        n = len(mu)
        for r in range(1, n + 1):
            print(f"n={n} mu={mu} B={2*n+r} alg2 c={alg2_factor(list(mu), r):.5f} "
                  f"equal-caps c={c_star(list(mu), equal_caps(n, 2*n+r)):.5f}")

    table("10. Even caps n=2 k=(4,4): c+ and c- cross, no uniform optimum (Remark 3.3)")
    for mu in [(0.6, 0.4), (0.6, -0.4), (0.3, 0.3), (0.9, 0.1), (0.5, 0.0)]:
        cp, cm = even_cap_factors(mu)
        print(f"mu={mu} c+={cp:.4f} c-={cm:.4f} gap={abs(cp-cm):.4f} "
              f"odd-cap (5,5) c*={c_star(list(mu), [5, 5]):.4f}")

    table("11. Figure 3 reproduction: max |sqrt(B) eta - F_0.6(h)|, h grid 0..4 step 0.02")
    for budget in (50, 202, 802, 3202):
        k = budget // 2
        gaps = []
        for h in np.arange(0, 4.0001, 0.02):
            mu = [0.6 + h / (2 * math.sqrt(budget)), 0.6 - h / (2 * math.sqrt(budget))]
            gaps.append(abs(math.sqrt(budget) * deficit(mu, c_star(mu, [k, k])) - f_tau(0.6, h)))
        print(f"B={budget:5d} K={k:5d} max gap={max(gaps):.4f} (paper: 0.078/0.022/0.008 for B=50/202/802)")

    table("12. Figure 4a: two-stage vs equal caps, mu=(0.6,0.6,0.2), scaled deficit sqrt(B) eta")
    for budget in (100, 300, 1000, 3000, 10000):
        mu = [0.6, 0.6, 0.2]
        c_two, caps = two_stage_c(mu, budget)
        c_eq = c_star(mu, equal_caps(3, budget))
        print(f"B={budget:6d} two-stage={math.sqrt(budget)*deficit(mu, c_two):.4f} "
              f"equal={math.sqrt(budget)*deficit(mu, c_eq):.4f} E[caps]={np.round(caps, 1)}")

    table("13. Figure 4b: closer third question mu=(0.6,0.6,0.5)")
    for budget in (100, 300, 1000, 3000, 10000):
        mu = [0.6, 0.6, 0.5]
        c_two, caps = two_stage_c(mu, budget)
        c_eq = c_star(mu, equal_caps(3, budget))
        print(f"B={budget:6d} two-stage={math.sqrt(budget)*deficit(mu, c_two):.4f} "
              f"equal={math.sqrt(budget)*deficit(mu, c_eq):.4f} E[caps]={np.round(caps, 1)}")

    table("14. Worst-case deficit over mu grid with ||mu||_inf >= kappa, equal caps")
    for kappa in (0.3, 0.6):
        for n, budget in [(2, 100), (2, 1000), (5, 500), (5, 5000), (10, 1000)]:
            caps = equal_caps(n, budget)
            worst = 0.0
            # worst case is near ties at the max; scan tie configurations
            for level in np.linspace(kappa, 0.95, 14):
                for tied in range(1, n + 1):
                    mu = [level] * tied + [0.1] * (n - tied)
                    worst = max(worst, deficit(mu, c_star(mu, caps)))
            r = min(1 - kappa, math.sqrt(1 - kappa**2) / kappa * math.sqrt(n / budget))
            print(f"kappa={kappa} n={n:2d} B={budget:5d} worst eta={worst:.4f} "
                  f"rate r={r:.4f} ratio={worst/r:.2f}")

    table("15. Subcollections: separate factors per group vs one factor for all (K=9)")
    mu = [0.8, 0.75, 0.3, 0.25]
    c_all = c_star(mu, [9] * 4)
    c_g1 = c_star(mu[:2], [9] * 2)
    c_g2 = c_star(mu[2:], [9] * 2)
    print(f"mu={mu} c_all={c_all:.4f} c_group(0.8,0.75)={c_g1:.4f} c_group(0.3,0.25)={c_g2:.4f}")
    for theta in [(1, 1, 1, 1), (1, 1, -1, -1)]:
        psi_all = c_all * np.array(mu)
        psi_grp = np.array([c_g1 * mu[0], c_g1 * mu[1], c_g2 * mu[2], c_g2 * mu[3]])
        print(f"theta={theta} acc one-factor={accuracy(mu, theta, psi_all):.4f} "
              f"acc per-group={accuracy(mu, theta, psi_grp):.4f} "
              f"baseline={accuracy(mu, theta, psi_baseline(mu)):.4f}")
    # majority amplification reference
    print("majority factor E[D_K] at mu=0.6:", {k: round(majority_factor(k, 0.6), 4) for k in (3, 5, 9, 21, 101)})

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
