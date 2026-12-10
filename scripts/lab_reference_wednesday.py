"""Reference run for the Wednesday labs (Causation I, 16 December 2026).

Not the lab notebooks. A short script that builds the simulated world proposed in the lab
instructions and prints, section by section, the numbers the instructions quote. Use it to
check a notebook, as a starting point for one, or not at all.

Run:  python3 lab_reference_wednesday.py
Needs numpy and pandas. One optional demo at the end of Lab 1 needs scikit-learn and is skipped without it.
"""
# ----------------------------------------------------------------------------------------------
# THE WORLD (the same block is in lab_reference_wednesday.py and lab_reference_thursday.py)
#
# A simulation with causal effects simulates the terms of Monday's notation, in this order:
#   1. units                what exists before any treatment
#   2. potential outcomes   for every person, the outcome on every road
#   3. assignment           who takes which road (the only step that changes between scenarios)
#   4. analyst view         one road and one outcome per person; the rest is hidden
# Every function returns the FULL VIEW (everything, including what no data set contains).
# analyst_view() keeps the columns that real data would have.
# ----------------------------------------------------------------------------------------------
import numpy as np
import pandas as pd

N = 1_000_000          # people; large, so that results are stable to two decimals
RHO = 0.08             # years version: effect of one more year of schooling on the log wage
GAMMA = 0.30           # years version: effect of one unit of ability on the log wage
TAU = np.array([0.12, 0.22, 0.32, 0.42, 0.52])       # degree version: effect of having a degree, by ability band
P_DEGREE = np.array([0.10, 0.30, 0.50, 0.80, 1.00])  # degree version: share taking a degree, by band
REACH = {                                            # share per band whom a scholarship moves into a degree
    "broad": np.array([0.20, 0.30, 0.30, 0.20, 0.00]),
    "need":  np.array([0.50, 0.30, 0.10, 0.00, 0.00]),   # reaches the less able
    "merit": np.array([0.00, 0.10, 0.30, 0.20, 0.00]),   # reaches the more able
}


def draw_units(n=N, seed=2026):
    """Step 1. Units: characteristics that exist before any schooling decision."""
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    cuts = [-0.8416, -0.2533, 0.2533, 0.8416]                 # five bands of equal size
    return pd.DataFrame({
        "ability": ability,                                   # test score, mean 0, s.d. 1
        "band": 1 + np.searchsorted(cuts, ability),           # ability band 1 (low) to 5 (high)
        "foreign_born": (rng.random(n) < 0.20).astype(int),
        "parents_schooling": np.rint(12 + 1.5 * (0.5 * ability + np.sqrt(0.75) * rng.normal(size=n))),
        "luck_school": rng.normal(size=n),                    # everything else that moves schooling
        "luck_wage": rng.normal(scale=0.5, size=n),           # everything else that moves wages
        "luck_degree": rng.random(n),                         # everything else that decides on a degree
        "luck_job": rng.normal(size=n),                       # everything else that decides on the occupation
    })


def years_world(units, assignment="choice", ability_to_schooling=2.0, ability_to_wage=GAMMA,
                interaction=False, lottery=False, take_up=0.25, fair=True, paid=True,
                budget_relief=0.0, seed=1):
    """Schooling in years, with the same effect of a year for everyone (unless interaction=True).

    assignment            "choice": the able stay in school longer; "random": same distribution of
                          schooling, unrelated to anything
    ability_to_schooling  dial: years of schooling per unit of ability under "choice"
    ability_to_wage       dial: effect of one unit of ability on the log wage
    interaction           True: a year pays 0.04 less for the foreign-born, who earn 0.20 more at zero years
    lottery               True: a scholarship lottery; a share take_up of people would use a scholarship
                          for two more years
    fair                  False: winners come more often from the able (a broken lottery)
    paid                  False: numbers are drawn but no scholarship is ever paid (the placebo cohort)
    budget_relief         direct effect of a paid scholarship on the log wage (breaks the exclusion restriction)
    """
    rng = np.random.default_rng(seed)
    n = len(units)
    A = units["ability"].to_numpy()
    F = units["foreign_born"].to_numpy()
    # 2. potential outcomes: f_i(s), the log wage of person i with s years of schooling
    rho_i = RHO - (0.04 * F if interaction else 0.0)
    base_i = 1.0 + ability_to_wage * A + (0.20 * F if interaction else 0.0) + units["luck_wage"].to_numpy()
    # 3. assignment
    chosen = np.clip(np.rint(12 + ability_to_schooling * A + 2 * units["luck_school"].to_numpy()), 4, 20)
    s0 = rng.permutation(chosen) if assignment == "random" else chosen     # schooling without a scholarship
    if lottery:
        z = rng.integers(0, 2, size=n) if fair else (rng.normal(size=n) + 0.5 * A > 0).astype(int)
        uses = rng.random(n) < take_up
        s1 = s0 + (2 * uses if paid else 0)                                # schooling with a scholarship
    else:
        z, s1 = np.zeros(n, dtype=int), s0
    s = np.where(z == 1, s1, s0)
    relief = budget_relief * z * (1 if paid else 0)
    # 4. what the analyst sees: one level of schooling and one wage per person
    y = base_i + rho_i * s + relief
    full = units.copy()
    full["effect_of_a_year"] = rho_i
    full["wage_at_0"] = base_i                      # with f_i(s) = wage_at_0 + effect_of_a_year * s
    full["causal_error"] = base_i + relief - base_i.mean()   # eta_i: everything but schooling that moves the wage
    full["schooling_without"], full["schooling_with"] = s0, s1
    full["lottery_win"], full["schooling"], full["log_wage"] = z, s, y
    # an outcome of schooling that looks like a control: schooling and ability both lead to white-collar work
    full["white_collar"] = (0.3 * (s - 12) + A + units["luck_job"].to_numpy() > 0).astype(int)
    return full


def wage_if(full, years):
    """Full view only: the log wage each person would have with `years` of schooling."""
    return full["wage_at_0"] + full["effect_of_a_year"] * years


def degree_world(units, assignment="choice", reach=None, budget_relief=0.0, seed=1):
    """Schooling as yes or no (a degree), in Monday's notation. The effect differs across ability bands.

    assignment   "choice": the share with a degree rises with the band, and band 5 all take one;
                 "random": a coin decides
    reach        None: no lottery. "broad", "need" or "merit": a scholarship lottery; the name says
                 in which bands the scholarship moves people into a degree
    """
    rng = np.random.default_rng(seed)
    n = len(units)
    g = units["band"].to_numpy() - 1

    # 2. potential outcomes: the log wage without (y0) and with (y1) a degree
    y0 = 2.0 + 0.15 * units["band"].to_numpy() + units["luck_wage"].to_numpy()   ### generating process for y0

    effect = TAU[g] + rng.normal(scale=0.05, size=n)              # individual effect of a degree

    y1 = y0 + effect   ### generating process for y1

    # 3. assignment
    if assignment == "random":
        d0 = d1 = (rng.random(n) < 0.5).astype(int)
        z = np.zeros(n, dtype=int)
    else:
        luck = units["luck_degree"].to_numpy()
        d0 = (luck < P_DEGREE[g]).astype(int)                     # degree without a scholarship
        if reach is None:
            d1, z = d0, np.zeros(n, dtype=int)
        else:
            d1 = (luck < P_DEGREE[g] + REACH[reach][g]).astype(int)   # degree with a scholarship
            z = rng.integers(0, 2, size=n)
    d = np.where(z == 1, d1, d0)

    # 4. what the analyst sees (observed outcome i.e log_wage): equation (2.1.1)
    y = y0 + (y1 - y0) * d + budget_relief * z   ### generating process for y

    full = units.copy()
    full["y0"], full["y1"], full["effect"] = y0, y1, effect
    full["degree_without"], full["degree_with"] = d0, d1
    full["lottery_win"], full["degree"], full["log_wage"] = z, d, y
    return full


HIDDEN = ["luck_school", "luck_wage", "luck_degree", "luck_job", "effect_of_a_year", "wage_at_0", "causal_error",
          "schooling_without", "schooling_with", "y0", "y1", "effect", "degree_without", "degree_with"]


def analyst_view(full, hide_ability=False):
    """Step 4. The columns a real data set would have. On Thursday ability is hidden as well."""
    drop = [c for c in HIDDEN if c in full.columns] + (["ability", "band"] if hide_ability else [])
    out = full.drop(columns=drop)
    if (out["lottery_win"] == 0).all():
        out = out.drop(columns="lottery_win")
    return out


# ---- small helpers, so that the script needs numpy and pandas only
def cov(a, b):
    return float(np.cov(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0, 1])


def var(a):
    return float(np.var(np.asarray(a, dtype=float), ddof=1))


def corr(a, b):
    return float(np.corrcoef(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0, 1])


def ols(y, *xs):
    """Least squares with a constant. Returns (coefficients without the constant, residuals, constant)."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(x, dtype=float) for x in xs])
    y = np.asarray(y, dtype=float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b[1:], y - X @ b, b[0]


def diff_means(v, group):
    """Difference in the mean of v between group == 1 and group == 0, with its standard error."""
    v, group = np.asarray(v, dtype=float), np.asarray(group)
    a, b = v[group == 1], v[group == 0]
    return a.mean() - b.mean(), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def line(label, *values):
    shown = [("%.3f" % v).replace("-0.000", "0.000") if isinstance(v, (float, np.floating)) else str(v) for v in values]
    print("  %-74s %s" % (label, "   ".join(shown)))


# ----------------------------------------------------------------------------------------------
# LAB 1  The CEF and its slope
# ----------------------------------------------------------------------------------------------
def lab1(units):
    print("\nLAB 1, section 1. Meet the world: a degree or not, Monday's decomposition with numbers")
    full = degree_world(units)
    d = full["degree"].to_numpy()
    observed = full["log_wage"][d == 1].mean() - full["log_wage"][d == 0].mean()
    effect_on_treated = full["effect"][d == 1].mean()                       # full view
    selection_bias = full["y0"][d == 1].mean() - full["y0"][d == 0].mean()  # full view
    line("share with a degree", d.mean())
    line("observed difference in mean log wage", observed)
    line("effect on the treated (full view)", effect_on_treated)
    line("selection bias (full view)", selection_bias)
    line("effect on the treated + selection bias", effect_on_treated + selection_bias)
    line("effect for everyone (full view)", full["effect"].mean())
    rand = degree_world(units, assignment="random")
    line("degree by coin: observed difference", diff_means(rand["log_wage"], rand["degree"])[0])

    print("\nLAB 1, section 2. Draw the CEF: schooling in years, chosen")
    full = years_world(units)
    s, y = full["schooling"].to_numpy(), full["log_wage"].to_numpy()
    cef = full.groupby("schooling")["log_wage"].agg(["mean", "size"])
    for years in (8, 12, 16, 20):
        line("average log wage at %d years (people: %d)" % (years, cef.loc[years, "size"]), cef.loc[years, "mean"])
    slope, _, const = ols(y, s)
    line("regression of log wage on schooling: slope", slope[0])
    line("covariance over variance", cov(y, s) / var(s))
    line("largest gap between CEF and line, 6 to 18 years", float(np.abs(cef["mean"] - (const + slope[0] * cef.index)).loc[6:18].max()))
    line("mean of the group means, weighted by group size", float((cef["mean"] * cef["size"]).sum() / cef["size"].sum()))
    line("overall mean log wage", y.mean())

    print("\nLAB 1, section 3 (optional). Derivatives: interaction with foreign-born")
    inter = years_world(units, interaction=True)
    s, f, y = inter["schooling"].to_numpy(), inter["foreign_born"].to_numpy(), inter["log_wage"].to_numpy()
    b, _, _ = ols(y, s, f, s * f)
    line("coefficient on schooling (b1)", b[0])
    line("coefficient on foreign-born (b2)", b[1])
    line("coefficient on schooling x foreign-born (b3)", b[2])
    line("slope in schooling: locals, foreign-born", b[0], b[0] + b[2])
    line("gap foreign-born minus local at 0, 12, 16 years", b[1], b[1] + 12 * b[2], b[1] + 16 * b[2])
    line("gap in mean log wage in the data", y[f == 1].mean() - y[f == 0].mean())
    line("without the interaction term: schooling, foreign-born", *ols(y, s, f)[0])

    print("\nLAB 1, section 4. The what-if question")
    full = years_world(units)
    s = full["schooling"].to_numpy()
    line("slope of the CEF (section 2)", slope[0])
    line("full view: one more year for everyone, mean change", float((wage_if(full, s + 1) - wage_if(full, s)).mean()))
    rand = years_world(units, assignment="random")
    line("schooling assigned at random: slope of the CEF", ols(rand["log_wage"], rand["schooling"])[0][0])
    line("  correlation of schooling and ability: chosen, random", corr(full["schooling"], full["ability"]), corr(rand["schooling"], rand["ability"]))
    samples = [rand.sample(500, random_state=k) for k in range(5)]
    line("  the same in five samples of 500 people", *[ols(t["log_wage"], t["schooling"])[0][0] for t in samples])

    print("\nLAB 1, in reserve (instructor demo). A flexible prediction model; needs scikit-learn")
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError:
        print("  scikit-learn is not installed; skipped")
        return
    y = full["log_wage"].to_numpy()
    train = np.random.default_rng(0).choice(len(y), 200_000, replace=False)
    for cols in (["schooling"], ["schooling", "parents_schooling", "foreign_born"],
                 ["schooling", "parents_schooling", "foreign_born", "ability"]):
        X = full[cols].to_numpy(dtype=float)
        model = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[train], y[train])
        X_plus = X.copy()
        X_plus[:, 0] += 1
        line("predicted change for one more year; features: " + ", ".join(cols), float((model.predict(X_plus) - model.predict(X)).mean()))


# ----------------------------------------------------------------------------------------------
# LAB 2  What controls do
# ----------------------------------------------------------------------------------------------
def lab2(units):
    print("\nLAB 2, section 1. Long against short")
    full = years_world(units)
    s, a, y = full["schooling"].to_numpy(), full["ability"].to_numpy(), full["log_wage"].to_numpy()
    short = ols(y, s)[0][0]
    long_, _, _ = ols(y, s, a)
    line("short regression: coefficient on schooling", short)
    line("long regression: schooling, ability", long_[0], long_[1])
    _, y_rest, _ = ols(y, a)            # what is left of wages after ability is taken out
    _, s_rest, _ = ols(s, a)            # what is left of schooling
    line("slope of the residualised scatter plot", ols(y_rest, s_rest)[0][0])
    line("correlation: raw, residualised", corr(s, y), corr(s_rest, y_rest))

    print("\nLAB 2, section 2. The formula at work")
    delta = ols(a, s)[0][0]
    line("regression of ability on schooling (delta)", delta)
    line("long + gamma x delta", long_[0] + long_[1] * delta)
    line("short", short)
    print("  %-74s %s" % ("the two agree to twelve decimals", abs(long_[0] + long_[1] * delta - short) < 1e-12))
    for label, kw in [("ability does not move schooling", {"ability_to_schooling": 0.0}),
                      ("ability does not move wages", {"ability_to_wage": 0.0}),
                      ("the able leave school earlier", {"ability_to_schooling": -1.0}),
                      ("weaker link ability to schooling (1 year per unit)", {"ability_to_schooling": 1.0}),
                      ("stronger link ability to schooling (3 years per unit)", {"ability_to_schooling": 3.0})]:
        w = years_world(units, **kw)
        s2, a2, y2 = w["schooling"].to_numpy(), w["ability"].to_numpy(), w["log_wage"].to_numpy()
        l2, _, _ = ols(y2, s2, a2)
        line("dial: %s: short, long, gamma, delta" % label, ols(y2, s2)[0][0], l2[0], l2[1], ols(a2, s2)[0][0])
    _, fitted_residual, _ = ols(y, s)
    eta = full["causal_error"].to_numpy()
    line("correlation of schooling with the fitted residual", corr(s, fitted_residual))
    line("correlation of schooling with the causal error (full view)", corr(s, eta))
    line("covariance of schooling and causal error; gamma x Cov(S, A)", cov(s, eta), GAMMA * cov(s, a))
    line("rho + Cov(S, causal error) / V(S)", RHO + cov(s, eta) / var(s))

    print("\nLAB 2, section 3. Cells: a degree, five ability bands")
    full = degree_world(units)
    rows = []
    for band, g in full.groupby("band"):
        with_, without = g["log_wage"][g["degree"] == 1], g["log_wage"][g["degree"] == 0]
        rows.append({"band": band, "people": len(g), "share_degree": g["degree"].mean(),
                     "difference": with_.mean() - without.mean() if len(without) else np.nan,
                     "true_effect": g["effect"].mean()})
    cells = pd.DataFrame(rows).set_index("band")
    print(cells.round(3).to_string().replace("\n", "\n  ").join(["  ", ""]))
    both = cells["difference"].notna()                       # cells with treated and untreated people
    average = lambda weights: float((cells["difference"] * weights)[both].sum() / weights[both].sum())
    line("average of the differences, weights: where the treated are", average(cells["people"] * cells["share_degree"]))
    line("average of the differences, weights: everyone", average(cells["people"]))
    line("average of the differences, weights: regression", average(cells["people"] * cells["share_degree"] * (1 - cells["share_degree"])))
    dummies = [(full["band"] == k).astype(float) for k in (2, 3, 4, 5)]
    line("regression of log wage on degree and band dummies", ols(full["log_wage"], full["degree"], *dummies)[0][0])
    line("observed difference without controls", diff_means(full["log_wage"], full["degree"])[0])
    d = full["degree"] == 1
    line("full view: effect on the treated, effect for everyone", full["effect"][d].mean(), full["effect"].mean())
    line("full view, bands 1 to 4 only: treated, everyone", full["effect"][d & (full["band"] < 5)].mean(), full["effect"][full["band"] < 5].mean())


# ----------------------------------------------------------------------------------------------
# LAB 3  Breaking a comparison
# ----------------------------------------------------------------------------------------------
def lab3(units):
    print("\nLAB 3, section 1. Oscar winners")
    rng = np.random.default_rng(3)
    beauty, talent = rng.normal(size=N), rng.normal(size=N)
    oscar = (beauty > 2) | (talent > 2)                       # very beautiful or very talented
    line("share with an Oscar", oscar.mean())
    line("correlation of beauty and talent: everyone", corr(beauty, talent))
    line("correlation of beauty and talent: Oscar winners", corr(beauty[oscar], talent[oscar]))

    print("\nLAB 3, section 2. A randomised world, and occupation as a control")
    rand = years_world(units, assignment="random")
    s, a, y, w = (rand[c].to_numpy() for c in ("schooling", "ability", "log_wage", "white_collar"))
    line("regression of log wage on schooling", ols(y, s)[0][0])
    line("adding white collar: schooling, white collar", *ols(y, s, w)[0])
    line("effect of occupation on wages in the data-generating code", 0.0)
    line("correlation of schooling and ability: everyone", corr(s, a))
    line("correlation of schooling and ability: white collar, blue collar", corr(s[w == 1], a[w == 1]), corr(s[w == 0], a[w == 0]))
    line("mean ability of white-collar workers with 10, 12, 16 years", *[float(a[(w == 1) & (s == k)].mean()) for k in (10, 12, 16)])

    print("\nLAB 3, in reserve. Timing and expectations: schooling random, but announced early")
    noise = np.random.default_rng(9).normal(size=len(s))
    test_before = a + noise                                   # test taken before anyone knew their schooling
    test_after = a + 0.3 * (s - 12) + noise                   # same test, taken after the announcement
    line("control: test taken before the announcement", ols(y, s, test_before)[0][0])
    line("control: test taken after the announcement", ols(y, s, test_after)[0][0])


if __name__ == "__main__":
    units = draw_units()
    print("Reference run for the Wednesday labs. %d people. True effect of a year of schooling: %.2f." % (len(units), RHO))
    lab1(units)
    lab2(units)
    lab3(units)
