# Lean statement of the factoring session

`Session.lean` states what was presented in the conversation, in plain
Lean 4 with no libraries. It has two parts:

1. **Ideas from the conversation**: n = NP and NP = −n, the mean of the
   opposites, doubling twice (4n), twin primes, 6k ± 1, digital roots of
   primes, last digits of squares, cubes mod 9, mirror roots on a prime
   clock, two answers on a composite clock, and mod-3 sorting.
2. **Digit rules proposed for 2,021,027**: the digital-root rule for the
   mean, the "84" rule for the gap, and the 8/4 rule for the factor ratio.

Every proof is `sorry`. Nothing is proved and no result is aimed for:
the file only says precisely what each claim means. Running it shows
whether the statements are well formed, and Lean will list each one as
using `sorry`. Deciding which claims are true is a separate step.

The file has not been run through Lean yet.

## Running on Windows

Install Lean with elan (PowerShell):

```
curl -O --location https://elan.lean-lang.org/elan-init.ps1
powershell -ExecutionPolicy Bypass -f elan-init.ps1
```

Open a new terminal, then:

```
lean Session.lean
```

Expected output: one "declaration uses 'sorry'" warning per claim and no
errors.
