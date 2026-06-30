"""
Numerical Methods Root-Finding Solver
======================================
Implements 5 root-finding algorithms:
  1. Bisection Method
  2. False Position (Regula Falsi)
  3. Newton-Raphson Method
  4. Secant Method
  5. Fixed Point Iteration

Features:
  - Accepts any mathematical function via sympy
  - Iteration tables (CSV export)
  - Graph plotting (PNG export)
  - Absolute & relative error tracking
  - Configurable stopping criteria (tolerance + max iterations)
  - Step-by-step console output
"""

import os
import csv
import math
import sympy as sp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tabulate import tabulate

# ─────────────────────────────────────────
#  Config
# ─────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOLERANCE   = 1e-6
MAX_ITER    = 100
PLOT_POINTS = 500          # resolution for graph curves

# ─────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────

def _rel_error(new, old):
    """Relative approximate error (%)."""
    return abs((new - old) / new) * 100 if new != 0 else float("inf")


def _save_csv(filename: str, headers: list, rows: list):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  ✓ CSV  → {path}")


def _print_table(headers: list, rows: list, title: str):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")
    print(tabulate(rows, headers=headers, floatfmt=".8f", tablefmt="simple"))


def _plot(f_np, roots: list, x_range: tuple, title: str, filename: str,
          extra_points: list = None):
    """
    Plot f(x) over x_range, mark roots, and optionally mark iteration points.
    extra_points: list of (x, y, label) tuples
    """
    x_lo, x_hi = x_range
    xs = np.linspace(x_lo, x_hi, PLOT_POINTS)

    # Safely evaluate — replace infinities/nans
    ys = []
    for xv in xs:
        try:
            val = f_np(xv)
            ys.append(val if math.isfinite(val) else np.nan)
        except Exception:
            ys.append(np.nan)
    ys = np.array(ys)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, ys, color="#2C7BB6", linewidth=2, label="f(x)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")

    for r in roots:
        ax.axvline(r, color="#D7191C", linewidth=1.2, linestyle=":", alpha=0.7)
        ax.scatter([r], [0], color="#D7191C", zorder=5, s=60,
                   label=f"Root ≈ {r:.6f}")

    if extra_points:
        ep_x = [p[0] for p in extra_points]
        ep_y = [p[1] for p in extra_points]
        ax.scatter(ep_x, ep_y, color="#F7941D", zorder=4, s=25,
                   alpha=0.6, label="Iterations")

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.4f"))

    path = os.path.join(OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


# ─────────────────────────────────────────
#  1. Bisection Method
# ─────────────────────────────────────────

def bisection(f, a: float, b: float, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    Bisection Method
    ────────────────
    Repeatedly halves the interval [a, b] where f(a)*f(b) < 0.
    Guaranteed to converge but slow (linear convergence).

    Returns: (root, rows, headers)
    """
    print("\n" + "═"*65)
    print("  METHOD: Bisection")
    print("═"*65)

    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")

    headers = ["Iter", "a", "b", "c (midpoint)", "f(c)", "Abs Error", "Rel Error (%)"]
    rows    = []
    c_old   = None

    for i in range(1, max_iter + 1):
        c    = (a + b) / 2
        fc   = f(c)
        ae   = abs(c - c_old) if c_old is not None else float("inf")
        re   = _rel_error(c, c_old) if c_old is not None else float("inf")

        rows.append([i, a, b, c, fc, ae, re])

        print(f"  Iter {i:3d} | a={a:.6f}  b={b:.6f}  c={c:.6f}  "
              f"f(c)={fc:.6f}  err={ae:.2e}")

        if ae < tol and i > 1:
            print(f"\n  ✓ Converged at iteration {i}  |  Root ≈ {c:.8f}")
            break

        if f(a) * fc < 0:
            b = c
        else:
            a = c
        c_old = c
    else:
        print(f"  ! Max iterations reached. Best estimate: {c:.8f}")

    return c, rows, headers


# ─────────────────────────────────────────
#  2. False Position (Regula Falsi)
# ─────────────────────────────────────────

def false_position(f, a: float, b: float, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    False Position Method (Regula Falsi)
    ─────────────────────────────────────
    Like bisection but uses a weighted midpoint (linear interpolation)
    instead of the arithmetic midpoint. Faster than bisection in practice.

    Returns: (root, rows, headers)
    """
    print("\n" + "═"*65)
    print("  METHOD: False Position (Regula Falsi)")
    print("═"*65)

    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")

    headers = ["Iter", "a", "b", "c", "f(c)", "Abs Error", "Rel Error (%)"]
    rows    = []
    c_old   = None

    for i in range(1, max_iter + 1):
        fa, fb = f(a), f(b)
        c  = b - fb * (b - a) / (fb - fa)
        fc = f(c)
        ae = abs(c - c_old) if c_old is not None else float("inf")
        re = _rel_error(c, c_old) if c_old is not None else float("inf")

        rows.append([i, a, b, c, fc, ae, re])
        print(f"  Iter {i:3d} | c={c:.6f}  f(c)={fc:.6f}  err={ae:.2e}")

        if ae < tol and i > 1:
            print(f"\n  ✓ Converged at iteration {i}  |  Root ≈ {c:.8f}")
            break

        if f(a) * fc < 0:
            b = c
        else:
            a = c
        c_old = c
    else:
        print(f"  ! Max iterations reached. Best estimate: {c:.8f}")

    return c, rows, headers


# ─────────────────────────────────────────
#  3. Newton-Raphson Method
# ─────────────────────────────────────────

def newton_raphson(f, df, x0: float, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    Newton-Raphson Method
    ──────────────────────
    Uses the tangent line at each point to jump to the next estimate.
    Quadratic convergence — very fast near the root.
    Requires the derivative f'(x).

    Returns: (root, rows, headers)
    """
    print("\n" + "═"*65)
    print("  METHOD: Newton-Raphson")
    print("═"*65)

    headers = ["Iter", "x_n", "f(x_n)", "f'(x_n)", "x_{n+1}", "Abs Error", "Rel Error (%)"]
    rows    = []
    x       = x0

    for i in range(1, max_iter + 1):
        fx  = f(x)
        dfx = df(x)

        if dfx == 0:
            raise ZeroDivisionError(f"Derivative is zero at x={x}. Choose a different x0.")

        x_new = x - fx / dfx
        ae    = abs(x_new - x)
        re    = _rel_error(x_new, x)

        rows.append([i, x, fx, dfx, x_new, ae, re])
        print(f"  Iter {i:3d} | x={x:.6f}  f(x)={fx:.6f}  f'(x)={dfx:.6f}  "
              f"x_new={x_new:.6f}  err={ae:.2e}")

        x = x_new
        if ae < tol:
            print(f"\n  ✓ Converged at iteration {i}  |  Root ≈ {x:.8f}")
            break
    else:
        print(f"  ! Max iterations reached. Best estimate: {x:.8f}")

    return x, rows, headers


# ─────────────────────────────────────────
#  4. Secant Method
# ─────────────────────────────────────────

def secant(f, x0: float, x1: float, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    Secant Method
    ──────────────
    Approximates the derivative using two previous points — no
    analytical derivative required. Superlinear convergence (~1.618).

    Returns: (root, rows, headers)
    """
    print("\n" + "═"*65)
    print("  METHOD: Secant")
    print("═"*65)

    headers = ["Iter", "x_{n-1}", "x_n", "f(x_{n-1})", "f(x_n)", "x_{n+1}", "Abs Error", "Rel Error (%)"]
    rows    = []

    for i in range(1, max_iter + 1):
        f0, f1 = f(x0), f(x1)
        if f1 - f0 == 0:
            raise ZeroDivisionError("Division by zero in secant step.")

        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        ae = abs(x2 - x1)
        re = _rel_error(x2, x1)

        rows.append([i, x0, x1, f0, f1, x2, ae, re])
        print(f"  Iter {i:3d} | x0={x0:.6f}  x1={x1:.6f}  x2={x2:.6f}  err={ae:.2e}")

        x0, x1 = x1, x2
        if ae < tol:
            print(f"\n  ✓ Converged at iteration {i}  |  Root ≈ {x2:.8f}")
            break
    else:
        print(f"  ! Max iterations reached. Best estimate: {x2:.8f}")

    return x2, rows, headers


# ─────────────────────────────────────────
#  5. Fixed Point Iteration
# ─────────────────────────────────────────

def fixed_point(g, x0: float, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    Fixed Point Iteration
    ──────────────────────
    Rewrites f(x)=0 as x = g(x) and iterates x_{n+1} = g(x_n).
    Converges if |g'(x)| < 1 near the root.

    Returns: (root, rows, headers)
    """
    print("\n" + "═"*65)
    print("  METHOD: Fixed Point Iteration")
    print("═"*65)

    headers = ["Iter", "x_n", "g(x_n)", "Abs Error", "Rel Error (%)"]
    rows    = []
    x       = x0

    for i in range(1, max_iter + 1):
        x_new = g(x)
        ae    = abs(x_new - x)
        re    = _rel_error(x_new, x)

        rows.append([i, x, x_new, ae, re])
        print(f"  Iter {i:3d} | x={x:.6f}  g(x)={x_new:.6f}  err={ae:.2e}")

        x = x_new
        if ae < tol:
            print(f"\n  ✓ Converged at iteration {i}  |  Root ≈ {x:.8f}")
            break
    else:
        print(f"  ! Max iterations reached. Best estimate: {x:.8f}")

    return x, rows, headers


# ─────────────────────────────────────────
#  Convergence Comparison Plot
# ─────────────────────────────────────────

def plot_convergence(results: dict, filename="convergence_comparison.png"):
    """
    Plot absolute error vs iteration for all methods on one axes.
    results: {method_name: [row, ...]} where row[-2] is abs error.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = ["#2C7BB6", "#D7191C", "#1A9641", "#F7941D", "#762A83"]

    for (name, rows), color in zip(results.items(), colors):
        errors = []
        for row in rows:
            ae = row[-2]
            if ae != float("inf") and ae > 0:
                errors.append(ae)
        if errors:
            ax.semilogy(range(1, len(errors) + 1), errors,
                        marker="o", markersize=4, linewidth=1.8,
                        label=name, color=color)

    ax.set_title("Convergence Comparison — Absolute Error per Iteration",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Absolute Error (log scale)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    path = os.path.join(OUTPUT_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ Plot → {path}")


# ─────────────────────────────────────────
#  Summary CSV
# ─────────────────────────────────────────

def export_summary(summary_rows: list):
    headers = ["Method", "Root", "Iterations", "Final Abs Error", "Converged"]
    _save_csv("summary.csv", headers, summary_rows)

    print("\n" + "═"*65)
    print("  SUMMARY")
    print("═"*65)
    print(tabulate(summary_rows, headers=headers, floatfmt=".8f", tablefmt="simple"))


# ─────────────────────────────────────────
#  MAIN — Demo with f(x) = x³ - x - 2
# ─────────────────────────────────────────

def main():
    # ── Define function symbolically ────────────────────────────────────────
    x_sym  = sp.Symbol("x")
    expr   = x_sym**3 - x_sym - 2          # f(x) = x³ - x - 2  (root ≈ 1.5214)
    d_expr = sp.diff(expr, x_sym)          # f'(x) = 3x² - 1
    g_expr = (x_sym + 2) ** sp.Rational(1, 3)  # g(x) = (x+2)^(1/3) for fixed point

    # Convert to fast numeric lambdas
    f  = sp.lambdify(x_sym, expr,   "math")
    df = sp.lambdify(x_sym, d_expr, "math")
    g  = sp.lambdify(x_sym, g_expr, "math")

    print("\n" + "█"*65)
    print("  NUMERICAL METHODS ROOT FINDER")
    print(f"  f(x)  = {expr}")
    print(f"  f'(x) = {d_expr}")
    print(f"  g(x)  = {g_expr}  [for Fixed Point]")
    print("█"*65)

    x_range = (0, 3)
    summary = []
    conv_data = {}

    # ── 1. Bisection ────────────────────────────────────────────────────────
    root, rows, hdrs = bisection(f, a=1.0, b=2.0)
    _print_table(hdrs, rows, "Bisection — Iteration Table")
    _save_csv("bisection.csv", hdrs, rows)
    _plot(f, [root], x_range, "Bisection Method  |  f(x) = x³ − x − 2",
          "bisection.png",
          extra_points=[(r[3], r[4]) for r in rows])
    summary.append(["Bisection", root, len(rows), rows[-1][-2],
                    "Yes" if rows[-1][-2] < TOLERANCE else "No"])
    conv_data["Bisection"] = rows

    # ── 2. False Position ───────────────────────────────────────────────────
    root, rows, hdrs = false_position(f, a=1.0, b=2.0)
    _print_table(hdrs, rows, "False Position — Iteration Table")
    _save_csv("false_position.csv", hdrs, rows)
    _plot(f, [root], x_range, "False Position  |  f(x) = x³ − x − 2",
          "false_position.png",
          extra_points=[(r[2], r[3]) for r in rows])
    summary.append(["False Position", root, len(rows), rows[-1][-2],
                    "Yes" if rows[-1][-2] < TOLERANCE else "No"])
    conv_data["False Position"] = rows

    # ── 3. Newton-Raphson ───────────────────────────────────────────────────
    root, rows, hdrs = newton_raphson(f, df, x0=1.5)
    _print_table(hdrs, rows, "Newton-Raphson — Iteration Table")
    _save_csv("newton_raphson.csv", hdrs, rows)
    _plot(f, [root], x_range, "Newton-Raphson  |  f(x) = x³ − x − 2",
          "newton_raphson.png",
          extra_points=[(r[1], r[2]) for r in rows])
    summary.append(["Newton-Raphson", root, len(rows), rows[-1][-2],
                    "Yes" if rows[-1][-2] < TOLERANCE else "No"])
    conv_data["Newton-Raphson"] = rows

    # ── 4. Secant ───────────────────────────────────────────────────────────
    root, rows, hdrs = secant(f, x0=1.0, x1=2.0)
    _print_table(hdrs, rows, "Secant — Iteration Table")
    _save_csv("secant.csv", hdrs, rows)
    _plot(f, [root], x_range, "Secant Method  |  f(x) = x³ − x − 2",
          "secant.png",
          extra_points=[(r[1], f(r[1])) for r in rows])
    summary.append(["Secant", root, len(rows), rows[-1][-2],
                    "Yes" if rows[-1][-2] < TOLERANCE else "No"])
    conv_data["Secant"] = rows

    # ── 5. Fixed Point ──────────────────────────────────────────────────────
    root, rows, hdrs = fixed_point(g, x0=1.5)
    _print_table(hdrs, rows, "Fixed Point — Iteration Table")
    _save_csv("fixed_point.csv", hdrs, rows)
    _plot(f, [root], x_range, "Fixed Point Iteration  |  f(x) = x³ − x − 2",
          "fixed_point.png",
          extra_points=[(r[0], f(r[0])) for r in rows])
    summary.append(["Fixed Point", root, len(rows), rows[-1][-2],
                    "Yes" if rows[-1][-2] < TOLERANCE else "No"])
    conv_data["Fixed Point"] = rows

    # ── Convergence comparison ──────────────────────────────────────────────
    print("\n── Generating convergence comparison plot ───")
    plot_convergence(conv_data)

    # ── Summary ─────────────────────────────────────────────────────────────
    export_summary(summary)

    print(f"\n✓ All done. Results saved to: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
