# Numerical Methods Root Finder

A professional Python implementation of **5 root-finding algorithms** with iteration tables, graph plots, error tracking, and CSV exports.

---

## Algorithms Implemented

| Method | Convergence | Requires |
|--------|-------------|----------|
| Bisection | Linear | f(a)·f(b) < 0 |
| False Position (Regula Falsi) | Linear (faster) | f(a)·f(b) < 0 |
| Newton-Raphson | Quadratic | f(x) and f'(x) |
| Secant | Superlinear (~1.618) | Two initial points |
| Fixed Point Iteration | Linear | x = g(x) form |

---

## Project Structure

```
numerical/
├── solver.py          # Main program — all 5 methods
├── output/            # Auto-generated on run
│   ├── bisection.csv
│   ├── bisection.png
│   ├── false_position.csv
│   ├── false_position.png
│   ├── newton_raphson.csv
│   ├── newton_raphson.png
│   ├── secant.csv
│   ├── secant.png
│   ├── fixed_point.csv
│   ├── fixed_point.png
│   ├── convergence_comparison.png
│   └── summary.csv
└── README.md
```

---

## How to Run

```bash
pip install numpy sympy matplotlib tabulate
python solver.py
```

---

## Demo Function

The solver runs on:

```
f(x) = x³ − x − 2
```

True root: **x ≈ 1.52137971**

To use your own function, edit these lines in `solver.py`:

```python
expr   = x_sym**3 - x_sym - 2          # your f(x)
d_expr = sp.diff(expr, x_sym)          # auto-computed f'(x)
g_expr = (x_sym + 2) ** sp.Rational(1, 3)  # g(x) for fixed point
```

---

## Output Files

### CSVs (one per method)
Each CSV contains a full iteration table with:
- Current estimate(s)
- f(x) value
- Absolute error
- Relative error (%)

### Plots (one per method + comparison)
- f(x) curve
- Root marked in red
- Iteration points marked in orange
- `convergence_comparison.png` — all 5 methods on one log-scale error plot

### Summary
`summary.csv` — side-by-side comparison of all methods: root found, iterations taken, final error, convergence status.

---

## Convergence Results (Demo)

| Method | Root | Iterations | Final Error |
|--------|------|-----------|-------------|
| Bisection | 1.52138042 | 20 | 9.54e-07 |
| False Position | 1.52137946 | 12 | 6.03e-07 |
| Newton-Raphson | 1.52137971 | **3** | 1.00e-07 |
| Secant | 1.52137971 | 7 | ~0 |
| Fixed Point | 1.52137968 | 7 | 1.64e-07 |

Newton-Raphson converges fastest (quadratic convergence), Bisection is slowest but most reliable.

---

## One-Line Summary (for vivas)

> This project implements five root-finding algorithms in Python — Bisection, False Position, Newton-Raphson, Secant, and Fixed Point Iteration — with full iteration tables, absolute/relative error tracking, graph plots per method, a convergence comparison chart, and CSV exports for all results.
