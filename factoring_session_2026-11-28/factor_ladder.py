"""
Factor ladder: count how many steps each method needs as numbers get
about 1,000x bigger per rung.

Methods:
  1. trial_wheel  - test divisors up to sqrt(n), skipping with the mod-30 wheel
  2. fermat_4n    - your "doubling twice" walk: find x with x^2 - 4n a perfect square
  3. hart         - Hart's one-line method: round up sqrt(k*n) and use the leftover
  4. monte_carlo  - Pollard's rho, "A Monte Carlo method for factorization" (1975):
                    a pseudo-random walk x -> x^2 + 1 (mod n) until it loops
  5. your_method  - empty slot for your own rule (fill it in and rerun)

Run:  python factor_ladder.py
"""
from math import isqrt, gcd

LADDER = [
    ("221", 221),                       # 13 x 17
    ("2,021", 2021),                    # 43 x 47
    ("14,189 (far apart)", 14189),      # 7 x 2027
    ("2,021,027", 2021027),             # 1009 x 2003
    ("2,000,312,869", 2000312869),      # 31627 x 63247
    ("2,000,009,000,009", 2000009000009),  # 1000003 x 2000003
    ("2,024,359 (uneven)", 2024359),        # 337 x 6007
    ("1,997,831,029 (uneven)", 1997831029), # 12347 x 161807
]

WHEEL = [1, 7, 11, 13, 17, 19, 23, 29]   # the 8 spots primes can sit on mod 30


def ceil_sqrt(m):
    r = isqrt(m)
    return r if r * r == m else r + 1


def trial_wheel(n):
    steps = 0
    for p in (2, 3, 5):
        steps += 1
        if n % p == 0:
            return p, n // p, steps
    base = 0
    while True:
        for w in WHEEL:
            d = base + w
            if d < 7:
                continue
            if d * d > n:
                return 1, n, steps
            steps += 1
            if n % d == 0:
                return d, n // d, steps
        base += 30


SQUARE_ENDINGS = {0, 1, 4, 5, 6, 9}   # squares never end in 2, 3, 7, 8


def fermat_4n(n):
    N = 4 * n
    x = ceil_sqrt(N)
    steps = 0
    while True:
        steps += 1
        r = x * x - N
        if r % 10 in SQUARE_ENDINGS:      # last-digit filter
            y = isqrt(r)
            if y * y == r:
                return (x - y) // 2, (x + y) // 2, steps
        x += 1


def hart(n, limit=10_000_000):
    for k in range(1, limit):
        s = ceil_sqrt(n * k)
        m = (s * s) % n
        t = isqrt(m)
        if t * t == m:
            g = gcd(s - t, n)
            if 1 < g < n:
                return g, n // g, k
    return None, None, limit


def monte_carlo(n, c=1):
    """Pollard's rho. The walk x -> x^2 + c (mod n) must eventually loop.
    A slow and a fast walker (Floyd's cycle check) meet once the loop is
    found on the hidden mod-p clock, and gcd(x - y, n) exposes p."""
    if n % 2 == 0:
        return 2, n // 2, 1
    x = y = 2
    d = 1
    steps = 0
    while d == 1:
        x = (x * x + c) % n
        y = (y * y + c) % n
        y = (y * y + c) % n
        steps += 1
        d = gcd(abs(x - y), n)
    if d == n:                      # walk looped without splitting: restart
        a, b, more = monte_carlo(n, c + 1)
        return a, b, steps + more
    return d, n // d, steps


def your_method(n):
    """Put your own steps here. Return (factor1, factor2, steps).
    Return (None, None, 0) until it's written."""
    return None, None, 0


METHODS = [("trial + wheel", trial_wheel),
           ("fermat 4n", fermat_4n),
           ("hart", hart),
           ("monte carlo", monte_carlo),
           ("your method", your_method)]


if __name__ == "__main__":
    for label, n in LADDER:
        print(f"\n{label}  (sqrt ~ {isqrt(n):,})")
        for name, fn in METHODS:
            a, b, steps = fn(n)
            if a is None:
                print(f"  {name:14s} not written yet")
            else:
                a, b = sorted((a, b))
                print(f"  {name:14s} {a:,} x {b:,}   steps = {steps:,}")
