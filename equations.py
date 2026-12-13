"""Random linear equation and linear system generator with step-by-step solver."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from fractions import Fraction

SINGLE_VARIABLES = ("x", "x", "x", "y", "n", "t", "k")
SYSTEM_VARIABLES = ("x", "y", "z", "w", "v")
MIN_VARS = 1
MAX_VARS = 5
MAX_ABS_VALUE = 99
MAX_SOLUTION = 15


@dataclass(frozen=True)
class SolutionStep:
    """A single pedagogical step in solving a linear equation or system."""

    title: str
    expression: str
    explanation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "expression": self.expression,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class LinearProblem:
    """A generated 1..5 variable linear equation/system with integer solution and steps."""

    num_vars: int
    variables: list[str]
    equations: list[str]
    solutions: dict[str, int]
    steps: list[SolutionStep]
    verification: str


def _non_zero_randint(low: int, high: int, exclude: tuple[int, ...] = (0,)) -> int:
    while True:
        val = random.randint(low, high)
        if val not in exclude:
            return val


def _fmt_var_term(coeff: int, var: str, leading: bool = True) -> str:
    if coeff == 0:
        return ""
    if leading:
        if coeff == 1:
            return var
        if coeff == -1:
            return f"-{var}"
        return f"{coeff}{var}"
    if coeff == 1:
        return f"+ {var}"
    if coeff == -1:
        return f"- {var}"
    if coeff > 0:
        return f"+ {coeff}{var}"
    return f"- {abs(coeff)}{var}"


def _fmt_const_tail(const: int) -> str:
    if const > 0:
        return f" + {const}"
    if const < 0:
        return f" - {abs(const)}"
    return ""


def _fmt_linear_expr(a: int, b: int, var: str) -> str:
    if a == 0:
        return str(b)
    return f"{_fmt_var_term(a, var, leading=True)}{_fmt_const_tail(b)}"


def _fmt_fraction(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _fmt_fraction_term(coeff: Fraction, var: str, leading: bool = True) -> str:
    if coeff == 0:
        return ""
    if coeff.denominator == 1:
        return _fmt_var_term(coeff.numerator, var, leading=leading)
    abs_c = abs(coeff)
    mag = f"({abs_c.numerator}/{abs_c.denominator}){var}"
    if leading:
        return f"-{mag}" if coeff < 0 else mag
    return f"- {mag}" if coeff < 0 else f"+ {mag}"


def _fmt_row_equation(row: list[Fraction], variables: list[str]) -> str:
    parts: list[str] = []
    for coeff, var in zip(row[:-1], variables):
        if coeff == 0:
            continue
        parts.append(_fmt_fraction_term(coeff, var, leading=(len(parts) == 0)))
    lhs = " ".join(parts) if parts else "0"
    rhs = _fmt_fraction(row[-1])
    return f"{lhs} = {rhs}"


def _move_const_step(
    coeff_x: int, const_left: int, rhs: int, var: str
) -> SolutionStep:
    """Create the step that moves a non-zero constant from left to right."""
    new_rhs = rhs - const_left
    if const_left > 0:
        action = f"Subtract {const_left} from both sides"
        detail = f"Subtract {const_left} on both sides to isolate the {var} term."
    else:
        abs_c = abs(const_left)
        action = f"Add {abs_c} to both sides"
        detail = f"Add {abs_c} to both sides to isolate the {var} term."
    return SolutionStep(
        title=action,
        expression=f"{_fmt_var_term(coeff_x, var)} = {new_rhs}",
        explanation=detail,
    )


def _divide_step(coeff_x: int, rhs: int, var: str, sol: int) -> SolutionStep:
    """Create the final division step when coeff_x != 1."""
    if coeff_x == -1:
        return SolutionStep(
            title="Multiply (or divide) both sides by -1",
            expression=f"{var} = {sol}",
            explanation=f"Flip the sign on both sides so {var} has a coefficient of 1.",
        )
    return SolutionStep(
        title=f"Divide both sides by {coeff_x}",
        expression=f"{var} = {sol}",
        explanation=f"Divide {rhs} by {coeff_x} to solve for {var}.",
    )


def _all_numbers_small(
    equations: list[str], values: list[int], max_abs: int = MAX_ABS_VALUE
) -> bool:
    if any(abs(v) > max_abs for v in values):
        return False
    for eq in equations:
        for match in re.findall(r"\d+", eq):
            if int(match) > max_abs:
                return False
    return True


def _gen_two_step(
    var: str, max_abs: int = MAX_ABS_VALUE, max_sol: int = MAX_SOLUTION
) -> LinearProblem | None:
    sol = random.randint(0, max_sol)
    a_bound = min(9, max_abs) if max_abs < 12 else 12
    b_bound = min(9, max_abs) if max_abs < 25 else 25
    a = _non_zero_randint(-a_bound, a_bound, exclude=(0,))
    b = _non_zero_randint(-b_bound, b_bound, exclude=(0,))
    c = a * sol + b
    flipped = random.random() < 0.25

    if not _all_numbers_small([], [sol, a, b, c, c - b], max_abs=max_abs):
        return None

    ax_plus_b = _fmt_linear_expr(a, b, var)
    steps: list[SolutionStep] = []

    if flipped:
        equation = f"{c} = {ax_plus_b}"
        steps.append(
            SolutionStep(
                title="Swap sides for clarity",
                expression=f"{ax_plus_b} = {c}",
                explanation="Place the variable expression on the left side.",
            )
        )
    else:
        equation = f"{ax_plus_b} = {c}"

    steps.append(_move_const_step(a, b, c, var))
    if a != 1:
        steps.append(_divide_step(a, c - b, var, sol))

    b_str = f"+ {b}" if b > 0 else f"- {abs(b)}"
    if flipped:
        verification = f"{c} = {a}({sol}) {b_str} = {a * sol + b}"
    else:
        verification = f"{a}({sol}) {b_str} = {a * sol + b} = {c}"

    return LinearProblem(
        num_vars=1,
        variables=[var],
        equations=[equation],
        solutions={var: sol},
        steps=steps,
        verification=verification,
    )


def _gen_both_sides(
    var: str, max_abs: int = MAX_ABS_VALUE, max_sol: int = MAX_SOLUTION
) -> LinearProblem | None:
    sol = random.randint(0, max_sol)
    a_bound = min(5, max_abs) if max_abs < 10 else 10
    b_bound = min(9, max_abs) if max_abs < 25 else 25
    a = _non_zero_randint(-a_bound, a_bound, exclude=(0,))
    c = _non_zero_randint(-a_bound, a_bound, exclude=(0, a))
    b = _non_zero_randint(-b_bound, b_bound, exclude=(0,))
    d = (a - c) * sol + b
    net_a = a - c
    rhs_after = d - b

    if not _all_numbers_small([], [sol, a, b, c, d, net_a, rhs_after], max_abs=max_abs):
        return None

    lhs_str = _fmt_linear_expr(a, b, var)
    rhs_str = _fmt_linear_expr(c, d, var)
    equation = f"{lhs_str} = {rhs_str}"

    steps: list[SolutionStep] = []
    if c > 0:
        c_term = _fmt_var_term(c, var, leading=True)
        steps.append(
            SolutionStep(
                title=f"Subtract {c_term} from both sides",
                expression=f"{_fmt_linear_expr(net_a, b, var)} = {d}",
                explanation=f"Combine {var} terms on the left: {a}{var} - {c_term} = {_fmt_var_term(net_a, var)}.",
            )
        )
    else:
        c_term = _fmt_var_term(abs(c), var, leading=True)
        steps.append(
            SolutionStep(
                title=f"Add {c_term} to both sides",
                expression=f"{_fmt_linear_expr(net_a, b, var)} = {d}",
                explanation=f"Combine {var} terms on the left: {a}{var} + {c_term} = {_fmt_var_term(net_a, var)}.",
            )
        )

    steps.append(_move_const_step(net_a, b, d, var))
    if net_a != 1:
        steps.append(_divide_step(net_a, rhs_after, var, sol))

    b_str = f"+ {b}" if b > 0 else f"- {abs(b)}"
    d_str = f"+ {d}" if d >= 0 else f"- {abs(d)}"
    lhs_val = a * sol + b
    rhs_val = c * sol + d
    verification = (
        f"Left: {a}({sol}) {b_str} = {lhs_val}; Right: {c}({sol}) {d_str} = {rhs_val}"
    )

    return LinearProblem(
        num_vars=1,
        variables=[var],
        equations=[equation],
        solutions={var: sol},
        steps=steps,
        verification=verification,
    )


def _gen_distributive(
    var: str, max_abs: int = MAX_ABS_VALUE, max_sol: int = MAX_SOLUTION
) -> LinearProblem | None:
    sol = random.randint(0, max_sol)
    k_bound = 4 if max_abs < 10 else 8
    m_bound = 3 if max_abs < 10 else 5
    b_bound = 4 if max_abs < 10 else 12
    k = _non_zero_randint(-k_bound, k_bound, exclude=(0, 1))
    m = _non_zero_randint(-m_bound, m_bound, exclude=(0,))
    b = _non_zero_randint(-b_bound, b_bound, exclude=(0,))
    km = k * m
    kb = k * b
    d = k * (m * sol + b)

    if not _all_numbers_small([], [sol, k, m, b, km, kb, d, d - kb], max_abs=max_abs):
        return None

    inner = _fmt_linear_expr(m, b, var)
    prefix = "-" if k == -1 else str(k)
    equation = f"{prefix}({inner}) = {d}"

    expanded = _fmt_linear_expr(km, kb, var)
    steps: list[SolutionStep] = [
        SolutionStep(
            title="Apply the distributive property",
            expression=f"{expanded} = {d}",
            explanation=f"Multiply {k} by each term inside ({inner}).",
        ),
        _move_const_step(km, kb, d, var),
    ]
    if km != 1:
        steps.append(_divide_step(km, d - kb, var, sol))

    verification = (
        f"{k}({m}({sol}) {'+' if b > 0 else '-'} {abs(b)}) = {k}({m * sol + b}) = {d}"
    )

    return LinearProblem(
        num_vars=1,
        variables=[var],
        equations=[equation],
        solutions={var: sol},
        steps=steps,
        verification=verification,
    )


def _gen_distributive_both_sides(
    var: str, max_abs: int = MAX_ABS_VALUE, max_sol: int = MAX_SOLUTION
) -> LinearProblem | None:
    sol = random.randint(0, min(12, max_sol))
    k_bound = 3 if max_abs < 10 else 6
    b_bound = 3 if max_abs < 10 else 9
    c_bound = 5 if max_abs < 10 else 15
    m_bound = 4 if max_abs < 10 else 8
    k = _non_zero_randint(-k_bound, k_bound, exclude=(0, 1))
    b = _non_zero_randint(-b_bound, b_bound, exclude=(0,))
    c = _non_zero_randint(-c_bound, c_bound, exclude=(0,))
    m = _non_zero_randint(-m_bound, m_bound, exclude=(0, k))
    kb = k * b
    const_left = kb + c
    d = k * (sol + b) + c - m * sol
    net_a = k - m
    rhs_after = d - const_left

    if not _all_numbers_small(
        [], [sol, k, b, c, m, kb, const_left, d, net_a, rhs_after], max_abs=max_abs
    ):
        return None

    inner = _fmt_linear_expr(1, b, var)
    prefix = "-" if k == -1 else str(k)
    lhs = f"{prefix}({inner}){_fmt_const_tail(c)}"
    rhs = _fmt_linear_expr(m, d, var)
    equation = f"{lhs} = {rhs}"

    c_op = f"+ {c}" if c > 0 else f"- {abs(c)}"
    steps: list[SolutionStep] = [
        SolutionStep(
            title="Expand the parentheses",
            expression=f"{_fmt_linear_expr(k, kb, var)}{_fmt_const_tail(c)} = {rhs}",
            explanation=f"Distribute {k} across ({inner}).",
        ),
        SolutionStep(
            title="Combine constant terms on the left",
            expression=f"{_fmt_linear_expr(k, const_left, var)} = {rhs}",
            explanation=f"Combine constants: {kb} {c_op} = {const_left}.",
        ),
    ]

    if m > 0:
        m_term = _fmt_var_term(m, var, leading=True)
        steps.append(
            SolutionStep(
                title=f"Subtract {m_term} from both sides",
                expression=f"{_fmt_linear_expr(net_a, const_left, var)} = {d}",
                explanation=f"Move the {var} term to the left side.",
            )
        )
    else:
        m_term = _fmt_var_term(abs(m), var, leading=True)
        steps.append(
            SolutionStep(
                title=f"Add {m_term} to both sides",
                expression=f"{_fmt_linear_expr(net_a, const_left, var)} = {d}",
                explanation=f"Move the {var} term to the left side.",
            )
        )

    if const_left != 0:
        steps.append(_move_const_step(net_a, const_left, d, var))
    if net_a != 1:
        steps.append(_divide_step(net_a, rhs_after, var, sol))

    b_op = f"+ {b}" if b > 0 else f"- {abs(b)}"
    d_op = f"+ {d}" if d >= 0 else f"- {abs(d)}"
    lhs_val = k * (sol + b) + c
    rhs_val = m * sol + d
    verification = (
        f"Left: {k}({sol} {b_op}) {c_op} = {lhs_val}; Right: {m}({sol}) {d_op} = {rhs_val}"
    )

    return LinearProblem(
        num_vars=1,
        variables=[var],
        equations=[equation],
        solutions={var: sol},
        steps=steps,
        verification=verification,
    )


_SINGLE_GENERATORS = (
    _gen_two_step,
    _gen_two_step,
    _gen_both_sides,
    _gen_both_sides,
    _gen_distributive,
    _gen_distributive_both_sides,
)


def _solve_system_steps(
    matrix: list[list[int]], rhs: list[int], variables: list[str]
) -> tuple[list[SolutionStep], list[int]] | None:
    """Perform exact Gaussian elimination and back-substitution to build readable steps."""
    n = len(variables)
    aug: list[list[Fraction]] = [
        [Fraction(val) for val in row] + [Fraction(b)]
        for row, b in zip(matrix, rhs)
    ]
    row_labels = [f"Eq {i + 1}" for i in range(n)]
    steps: list[SolutionStep] = []

    for col in range(n):
        candidates = [r for r in range(col, n) if aug[r][col] != 0]
        if not candidates:
            return None

        # Prefer a pivot whose coefficient is +/-1 so elimination stays integer-friendly.
        pivot = min(
            candidates,
            key=lambda r: (
                0 if abs(aug[r][col]) == 1 else 1,
                aug[r][col].denominator,
                abs(aug[r][col]),
            ),
        )
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
            row_labels[col], row_labels[pivot] = row_labels[pivot], row_labels[col]

        piv_val = aug[col][col]
        if piv_val != 1:
            aug[col] = [entry / piv_val for entry in aug[col]]
            action = (
                f"Multiply {row_labels[col]} by -1"
                if piv_val == -1
                else f"Divide {row_labels[col]} by {_fmt_fraction(piv_val)}"
            )
            steps.append(
                SolutionStep(
                    title=action,
                    expression=_fmt_row_equation(aug[col], variables),
                    explanation=f"Normalize the leading coefficient of {variables[col]} to 1.",
                )
            )

        for r in range(col + 1, n):
            factor = aug[r][col]
            if factor == 0:
                continue
            aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(n + 1)]
            if any(entry.denominator > 6 or abs(entry.numerator) > 250 for entry in aug[r]):
                return None

            if factor > 0:
                scale = "" if factor == 1 else f"{_fmt_fraction(factor)} × "
                op_desc = f"Subtract {scale}({row_labels[col]}) from {row_labels[r]}"
            else:
                abs_f = abs(factor)
                scale = "" if abs_f == 1 else f"{_fmt_fraction(abs_f)} × "
                op_desc = f"Add {scale}({row_labels[col]}) to {row_labels[r]}"

            steps.append(
                SolutionStep(
                    title=f"Eliminate {variables[col]} from {row_labels[r]}",
                    expression=_fmt_row_equation(aug[r], variables),
                    explanation=f"{op_desc} to remove {variables[col]}.",
                )
            )

    sol_vals: list[Fraction] = [Fraction(0)] * n
    for r in range(n - 1, -1, -1):
        known_sum = sum(aug[r][j] * sol_vals[j] for j in range(r + 1, n))
        val = (aug[r][n] - known_sum) / aug[r][r]
        if val.denominator != 1:
            return None
        sol_vals[r] = val

        if r == n - 1:
            if not steps or steps[-1].expression != f"{variables[r]} = {val.numerator}":
                steps.append(
                    SolutionStep(
                        title=f"Solve for {variables[r]}",
                        expression=f"{variables[r]} = {val.numerator}",
                        explanation=f"From {row_labels[r]}, {variables[r]} is {val.numerator}.",
                    )
                )
        else:
            subs = ", ".join(
                f"{variables[j]} = {sol_vals[j].numerator}" for j in range(r + 1, n)
            )
            steps.append(
                SolutionStep(
                    title=f"Back-substitute to find {variables[r]}",
                    expression=f"{variables[r]} = {val.numerator}",
                    explanation=f"Substitute {subs} into ({_fmt_row_equation(aug[r], variables)}).",
                )
            )

    return steps, [v.numerator for v in sol_vals]


def _generate_system(
    num_vars: int, max_abs: int = MAX_ABS_VALUE, max_sol: int = MAX_SOLUTION
) -> LinearProblem | None:
    variables = list(SYSTEM_VARIABLES[:num_vars])
    sol_vec = [random.randint(0, max_sol) for _ in range(num_vars)]

    # Start from a unimodular upper-triangular matrix (diagonal +/-1) so det = +/-1.
    if max_abs < 10:
        upper_bound = 2 if num_vars <= 3 else 1
        max_coeff = 5 if num_vars >= 4 else 9
        k_choices: tuple[int, ...] = (-1, 1)
    else:
        upper_bound = 4 if num_vars <= 3 else 3
        max_coeff = 12
        k_choices = (-2, -1, 1, 2) if num_vars <= 3 else (-1, 1)

    matrix = [[0] * num_vars for _ in range(num_vars)]
    for i in range(num_vars):
        matrix[i][i] = random.choice((-1, 1))
        for j in range(i + 1, num_vars):
            matrix[i][j] = random.randint(-upper_bound, upper_bound)

    # Mix rows via integer elementary row operations (preserves |det| = 1).
    for _ in range(num_vars * 3):
        r1, r2 = random.sample(range(num_vars), 2)
        k = random.choice(k_choices)
        candidate = [matrix[r1][j] + k * matrix[r2][j] for j in range(num_vars)]
        if all(abs(v) <= max_coeff for v in candidate):
            matrix[r1] = candidate

    random.shuffle(matrix)

    # Ensure every equation has at least 2 variables and every variable appears in >= 2 equations.
    if any(sum(1 for v in row if v != 0) < 2 for row in matrix):
        return None
    for col in range(num_vars):
        if sum(1 for row in matrix if row[col] != 0) < 2:
            return None

    rhs = [
        sum(matrix[i][j] * sol_vec[j] for j in range(num_vars))
        for i in range(num_vars)
    ]

    if not _all_numbers_small(
        [], sol_vec + rhs + [v for row in matrix for v in row], max_abs=max_abs
    ):
        return None

    equations = [
        _fmt_row_equation([Fraction(v) for v in row] + [Fraction(b)], variables)
        for row, b in zip(matrix, rhs)
    ]
    if not _all_numbers_small(equations, [], max_abs=max_abs):
        return None

    solved = _solve_system_steps(matrix, rhs, variables)
    if solved is None:
        return None
    steps, computed_sol = solved
    if computed_sol != sol_vec:
        return None

    ver_parts: list[str] = []
    for idx, (row, b) in enumerate(zip(matrix, rhs), 1):
        terms = []
        for coeff, var, val in zip(row, variables, sol_vec):
            if coeff == 0:
                continue
            if not terms:
                terms.append(f"{coeff}({val})")
            elif coeff > 0:
                terms.append(f"+ {coeff}({val})")
            else:
                terms.append(f"- {abs(coeff)}({val})")
        ver_parts.append(f"Eq {idx}: {' '.join(terms)} = {b}")

    return LinearProblem(
        num_vars=num_vars,
        variables=variables,
        equations=equations,
        solutions=dict(zip(variables, sol_vec)),
        steps=steps,
        verification="; ".join(ver_parts),
    )


def generate_problem(num_vars: int = 1, picture_mode: bool = False) -> LinearProblem:
    """Generate a valid linear equation/system with small coefficients and non-negative solutions."""
    if not (MIN_VARS <= num_vars <= MAX_VARS):
        raise ValueError(f"num_vars must be between {MIN_VARS} and {MAX_VARS}.")

    max_abs = 9 if picture_mode else MAX_ABS_VALUE
    max_sol = 9 if picture_mode else MAX_SOLUTION

    for _ in range(1200):
        if num_vars == 1:
            var = random.choice(SYSTEM_VARIABLES if picture_mode else SINGLE_VARIABLES)
            problem = random.choice(_SINGLE_GENERATORS)(
                var, max_abs=max_abs, max_sol=max_sol
            )
        else:
            problem = _generate_system(num_vars, max_abs=max_abs, max_sol=max_sol)

        if (
            problem is not None
            and len(problem.variables) == num_vars
            and len(problem.equations) == num_vars
            and all(0 <= val <= max_sol for val in problem.solutions.values())
            and _all_numbers_small(
                problem.equations, list(problem.solutions.values()), max_abs=max_abs
            )
        ):
            return problem

    raise RuntimeError(
        f"Failed to generate a valid {num_vars}-variable linear problem within bounds."
    )
