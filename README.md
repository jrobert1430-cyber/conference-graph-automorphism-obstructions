# Exact Prime- and Composite-Automorphism Obstructions for the Six Smallest Open Conference Graph Orders

**Author:** Josh Roberts  
**License:** Dual Apache-2.0 (verification code) / CC-BY-4.0 (manuscript and documentation)  
**Manuscript:** [`paper/main.tex`](paper/main.tex) / [`paper/main.pdf`](paper/main.pdf) (`math.CO`)

## Summary

Following the constructions of conference graphs at $v = 65$ (Gritsenko, 2021), $v = 85$ (Verma, Oct 2026, `arXiv:2610.08893`), and $v \in \{117, 153, 185\}$ (Oct 2026), the six smallest open conference graph orders are $v \in \{145, 205, 221, 245, 261, 265\}$. Using five exact spectral, cyclotomic, and modular criteria (C1)–(C5), we prove in 100% exact integer arithmetic:

1. **Prime classification ($v \le 265$):** All 30 primes $11 \le p \le 145$ are impossible on `srg(145, 72, 35, 36)` (leaving only $p \in \{2, 3, 5, 7\}$, with $p = 7$ uniquely forced to $(f_C, w) = (6, 20)$ and $C_{\mathrm{Fix}} \cong C_6$); for symmetric $C_{146}$, only $p \in \{2, 3, 5, 7, 73\}$ survive.
2. **Composite exclusions on $C_{146}$:** No $C_{35}$, $C_{49}$, $C_7 \times C_7$ ($7^2 \nmid |\operatorname{Aut}(C_{146})|$), $C_{25}$, or $C_{73q}$ ($q \ge 3$ odd prime).
3. **Exact $C_{73}$ normalizer bound:** Every $C_{73}$-invariant $C_{146}$ has $D = -A$, admits no orbit-swapping normalizer element, and (via exact `int64` meet-in-the-middle across $43{,}758^2$ pairs at $d = 4$ and $792 \times 2{,}704{,}156$ pairs at $d = 3$) admits no multiplier subgroup $|H| \ge 3$, proving $|N_{\operatorname{Aut}(C_{146})}(C_{73})| \mid 146$.
4. **Block-circulant exclusions:** $\mathbb{F}_8 \rtimes C_7$ on $2 + 18 \times 8$ is impossible, and $\mathbb{F}_9 \rtimes C_8$ on $2 + 16 \times 9$ admits no fixed blocks.

## Reproducible Verification

```bash
python3 verify.py
```

Requires Python 3, SymPy, and NumPy (`int64` exact integer arithmetic only, runtime ~14 s, exit code 0).

## AI-Assistance Disclosure

In preparing this research note and verification suite, the author used custom locally trained reasoning models and an automated verification harness developed by the author, alongside general-purpose large language model assistants (Gemini and Claude), to assist with literature cross-checking, proof structuring, and exact-integer verification scripting. Every algebraic proof, prime classification, and exhaustive `int64` search is deterministically verified by `verify.py`; no LLM or external service is required to verify any result.
