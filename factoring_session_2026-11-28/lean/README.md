# Lean proofs for the factoring session

Two files:

- **FactoringFacts.lean** — plain Lean 4, no libraries. Checks the specific
  numbers (221, 2021, 2,021,027, the four roots of 16 mod 221) and general
  facts: squares never end in 2/3/7/8, cubes land on 0/1/8 mod 9, numbers
  not divisible by 2 or 3 sit at 6k ± 1, and the mod-3 sorting rule.
- **MathlibFacts.lean** — needs Mathlib. Proves the general identities
  (Fermat, the 4n trick, twin primes), that every prime past 3 is 6k ± 1,
  and that a prime clock only has the mirror pair of square roots.

**Status:** these were written but not yet compiled. The Lean download
servers were blocked from the session they were written in. Every number
in them was double-checked in Python, but Lean itself still needs to
accept the proofs. If a proof fails, the error message says which line.

## Running on Windows

1. Install Lean with elan (in PowerShell):
   ```
   curl -O --location https://elan.lean-lang.org/elan-init.ps1
   powershell -ExecutionPolicy Bypass -f elan-init.ps1
   ```
   Then open a new terminal.

2. Plain file:
   ```
   lean FactoringFacts.lean
   ```
   No output means every theorem was accepted.

3. Mathlib file (one-time setup, downloads about 5 GB of cache):
   ```
   lake new session_proofs math
   cd session_proofs
   lake exe cache get
   ```
   Copy `MathlibFacts.lean` into `session_proofs/SessionProofs/`, then:
   ```
   lake env lean SessionProofs/MathlibFacts.lean
   ```

## What Lean can't check here

Lean proves answers are correct, not that a method is fast. Step counts,
and P vs NP itself, are outside what these files prove.
