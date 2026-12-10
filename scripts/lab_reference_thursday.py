"""Reference run for the Thursday labs (Causation II, 17 December 2026).

Not the lab notebooks. A short script that builds the simulated world proposed in the lab
instructions and prints, section by section, the numbers the instructions quote. Use it to
check a notebook, as a starting point for one, or not at all.

Run:  python3 lab_reference_thursday.py
Needs numpy and pandas. The last block (a weak lottery, 1,500 simulated worlds) takes about a minute.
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
TAU = np.array([0.12, 0.22, 0.32, 0.42, 0.52])       # degree version: effect of a degree, by ability band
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
    y0 = 2.0 + 0.15 * units["band"].to_numpy() + units["luck_wage"].to_numpy()
    effect = TAU[g] + rng.normal(scale=0.05, size=n)              # individual effect of a degree
    y1 = y0 + effect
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
    # 4. what the analyst sees: equation (2.1.1)
    y = y0 + (y1 - y0) * d + budget_relief * z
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


def coupled_world(n=200_000, effect=0.0, feedback=0.5, seed=5):
    """Two variables that drive each other, across many towns: police and crime.

    crime  = 1 + effect * police + eta        eta: everything but police that moves crime
    police = 2 + feedback * crime + omega     omega: everything but crime that moves police
    The towns are observed after both equations have settled.
    """
    rng = np.random.default_rng(seed)
    young = rng.normal(size=n)                               # share of young men: raises crime
    area = rng.normal(size=n)                                # area of the town: unrelated to both
    eta = 0.6 * young + rng.normal(scale=0.8, size=n)
    omega = rng.normal(size=n)
    police = (2.0 + feedback * 1.0 + feedback * eta + omega) / (1 - feedback * effect)
    crime = 1.0 + effect * police + eta
    return pd.DataFrame({"police": police, "crime": crime, "young_share": young, "town_area": area,
                         "causal_error": eta - eta.mean()})


def wald(y, s, z):
    """Reduced form, first stage, their ratio, and a simple standard error of the ratio."""
    reduced_form, se_rf = diff_means(y, z)
    first_stage, _ = diff_means(s, z)
    return reduced_form, first_stage, reduced_form / first_stage, se_rf / abs(first_stage)


# ----------------------------------------------------------------------------------------------
# LAB 1  Three ways to be wrong
# ----------------------------------------------------------------------------------------------
def lab1(units):
    print("\nLAB 1, section 1. Reverse causality: police and crime")
    for label, effect, feedback in [("police have no effect; crime brings police", 0.0, 0.5),
                                    ("police reduce crime; crime brings police", -0.3, 0.5),
                                    ("police reduce crime; no feedback", -0.3, 0.0)]:
        towns = coupled_world(effect=effect, feedback=feedback)
        x, y, eta = towns["police"].to_numpy(), towns["crime"].to_numpy(), towns["causal_error"].to_numpy()
        slope, fitted_residual, _ = ols(y, x)
        print("  " + label + " (true effect %.1f)" % effect)
        line("    regression of crime on police", slope[0])
        line("    with the controls in the data", ols(y, x, towns["young_share"], towns["town_area"])[0][0])
        line("    correlation of police with the causal error, with the fitted residual", corr(x, eta), corr(x, fitted_residual))
        line("    Cov(police, causal error); from the lecture's equation", cov(x, eta), feedback * var(eta) / (1 - feedback * effect))
        line("    true effect + Cov(police, causal error) / V(police)", effect + cov(x, eta) / var(x))

    print("\nLAB 1, section 2. Measurement error: schooling assigned at random, reported with noise")
    full = years_world(units, assignment="random")
    s, y, eta = full["schooling"].to_numpy(), full["log_wage"].to_numpy(), full["causal_error"].to_numpy()
    rng = np.random.default_rng(11)
    line("regression on true schooling", ols(y, s)[0][0])
    for sd in (1, 2, 4):
        u = rng.normal(scale=sd, size=len(s))
        reported = s + u
        slope, fitted_residual, _ = ols(y, reported)
        share_true = var(s) / (var(s) + sd ** 2)
        error = eta - RHO * u                     # error of the equation written in reported schooling
        print("  noise with a standard deviation of %d years" % sd)
        line("    share of true variation in reported schooling", share_true)
        line("    regression on reported schooling; true effect x share", slope[0], RHO * share_true)
        line("    correlation of reported schooling with that equation's error, with the fitted residual", corr(reported, error), corr(reported, fitted_residual))
        line("    Cov(reported schooling, error); minus rho x V(noise)", cov(reported, error), -RHO * sd ** 2)
    sample = np.random.default_rng(12).choice(len(s), 2000, replace=False)
    for sd in (0.0, 1.0, 2.0):
        noisy_wage = y + rng.normal(scale=sd, size=len(s)) if sd else y
        b, e, _ = ols(noisy_wage[sample], s[sample])
        se = float(np.sqrt(e.var(ddof=2) / (len(sample) * s[sample].var())))
        line("noise in wages (s.d. %.0f), 2,000 people: coefficient, standard error" % sd, b[0], se)
    chosen = years_world(units)
    s, a, y = chosen["schooling"].to_numpy(), chosen["ability"].to_numpy(), chosen["log_wage"].to_numpy()
    for sd in (0.0, 0.5, 1.0, 2.0):
        noisy_ability = a + rng.normal(scale=sd, size=len(a)) if sd else a
        line("noise in the control ability (s.d. %.1f), chosen schooling: coefficient on schooling" % sd, ols(y, s, noisy_ability)[0][0])

    print("\nLAB 1, section 3. Hidden ability: chosen schooling, ability not in the data")
    data = analyst_view(chosen, hide_ability=True)
    print("  columns in the data: " + ", ".join(data.columns))
    s, y = data["schooling"].to_numpy(), data["log_wage"].to_numpy()
    slope, fitted_residual, _ = ols(y, s)
    line("regression of log wage on schooling", slope[0])
    line("adding foreign-born", ols(y, s, data["foreign_born"])[0][0])
    line("adding parents' schooling", ols(y, s, data["parents_schooling"])[0][0])
    line("adding both", ols(y, s, data["foreign_born"], data["parents_schooling"])[0][0])
    line("adding white collar as well (Wednesday's bad control)", ols(y, s, data["foreign_born"], data["parents_schooling"], data["white_collar"])[0][0])
    eta = chosen["causal_error"].to_numpy()
    line("correlation of schooling with the causal error, with the fitted residual", corr(s, eta), corr(s, fitted_residual))
    line("Cov(schooling, causal error); gamma x Cov(schooling, ability)", cov(s, eta), GAMMA * cov(s, chosen["ability"]))
    line("true effect + Cov(schooling, causal error) / V(schooling)", RHO + cov(s, eta) / var(s))


# ----------------------------------------------------------------------------------------------
# LAB 2  A lottery
# ----------------------------------------------------------------------------------------------
def lab2(units):
    print("\nLAB 2, section 1. Wald by hand: schooling in years, ability hidden, a scholarship lottery")
    full = years_world(units, lottery=True)
    y, s, z = full["log_wage"].to_numpy(), full["schooling"].to_numpy(), full["lottery_win"].to_numpy()
    line("mean log wage: winners, losers", y[z == 1].mean(), y[z == 0].mean())
    line("mean years of schooling: winners, losers", s[z == 1].mean(), s[z == 0].mean())
    reduced_form, first_stage, ratio, se = wald(y, s, z)
    line("reduced form, first stage", reduced_form, first_stage)
    line("Wald estimate; 95% interval", ratio, ratio - 1.96 * se, ratio + 1.96 * se)
    line("regression of log wage on schooling", ols(y, s)[0][0])
    line("full view: effect of one more year", float(full["effect_of_a_year"].mean()))
    fitted = s[z == 0].mean() + first_stage * z
    line("same number two other ways: Cov(Y, Z) / Cov(S, Z); second stage on fitted schooling", cov(y, z) / cov(s, z), ols(y, fitted)[0][0])
    line("full view: share whose schooling the scholarship changes", float((full["schooling_with"] != full["schooling_without"]).mean()))
    print("  %-74s %.4f" % ("full view: Cov(lottery, causal error)", cov(z, full["causal_error"])))

    print("\nLAB 2, section 2. Whose effect? A degree or not, the scholarship reaches different people")
    for reach in ("broad", "need", "merit"):
        full = degree_world(units, reach=reach)
        y, d, z = full["log_wage"].to_numpy(), full["degree"].to_numpy(), full["lottery_win"].to_numpy()
        without, with_, effect = full["degree_without"].to_numpy(), full["degree_with"].to_numpy(), full["effect"].to_numpy()
        anyway, never, moved = without == 1, with_ == 0, (with_ == 1) & (without == 0)
        reduced_form, first_stage, ratio, se = wald(y, d, z)
        print("  scholarship reach: " + reach)
        line("    shares: degree anyway, only with the scholarship, never", anyway.mean(), moved.mean(), never.mean())
        line("    mean effect of a degree: anyway, only with the scholarship, never", effect[anyway].mean(), effect[moved].mean(), effect[never].mean())
        line("    mean ability band: anyway, only with the scholarship, never", full["band"][anyway].mean(), full["band"][moved].mean(), full["band"][never].mean())
        line("    effect for everyone, effect on the treated", effect.mean(), effect[d == 1].mean())
        line("    reduced form, first stage", reduced_form, first_stage)
        line("    Wald estimate; 95% interval", ratio, ratio - 1.96 * se, ratio + 1.96 * se)
        line("    observed difference between people with and without a degree", diff_means(y, d)[0])

    print("\nLAB 2, section 3. Breaking it: the scholarship also relieves the family budget")
    full = years_world(units, lottery=True, budget_relief=0.03)
    y, s, z = full["log_wage"].to_numpy(), full["schooling"].to_numpy(), full["lottery_win"].to_numpy()
    reduced_form, first_stage, ratio, se = wald(y, s, z)
    line("reduced form, first stage", reduced_form, first_stage)
    line("Wald estimate; 95% interval", ratio, ratio - 1.96 * se, ratio + 1.96 * se)
    line("full view: effect of one more year", float(full["effect_of_a_year"].mean()))
    line("parents' schooling, winners minus losers; its standard error", *diff_means(full["parents_schooling"], z))
    eta = full["causal_error"].to_numpy()
    print("  %-74s %.4f   %.4f" % ("full view: Cov(lottery, causal error); Cov(lottery, schooling)", cov(z, eta), cov(z, s)))
    line("full view: true effect + Cov(lottery, causal error) / Cov(lottery, schooling)", RHO + cov(z, eta) / cov(z, s))

    print("\nLAB 2, in reserve. A placebo cohort: numbers drawn, scholarships cancelled")
    cohort2 = draw_units(seed=2027)
    for label, kw in [("fair lottery, no second channel", {}),
                      ("unfair lottery: winners more often able", {"fair": False}),
                      ("fair lottery; a paid scholarship also relieves the budget", {"budget_relief": 0.03})]:
        main = years_world(units, lottery=True, **kw)
        placebo = years_world(cohort2, lottery=True, paid=False, **kw)
        _, _, ratio, se = wald(main["log_wage"].to_numpy(), main["schooling"].to_numpy(), main["lottery_win"].to_numpy())
        rf, se_rf = diff_means(placebo["log_wage"], placebo["lottery_win"])
        balance, se_balance = diff_means(main["parents_schooling"], main["lottery_win"])
        print("  " + label)
        line("    main cohort: Wald estimate (truth %.2f)" % RHO, ratio)
        line("    placebo cohort: wages, winners minus losers; standard error", rf, se_rf)
        line("    main cohort: parents' schooling, winners minus losers; standard error", balance, se_balance)

    print("\nLAB 2, in reserve (instructor demo). A weak lottery: 500 fresh worlds for each setting")
    for label, take_up, n in [("first stage 0.50 years, 200,000 people", 0.25, 200_000),
                              ("first stage 0.05 years, 200,000 people", 0.025, 200_000),
                              ("first stage 0.05 years, 2,000 people", 0.025, 2_000)]:
        estimates = []
        for k in range(500):
            world = years_world(draw_units(n, seed=k), lottery=True, take_up=take_up, seed=k)
            estimates.append(wald(world["log_wage"].to_numpy(), world["schooling"].to_numpy(), world["lottery_win"].to_numpy())[2])
        q = np.percentile(estimates, [5, 50, 95])
        line(label + ": 5th percentile, median, 95th percentile", q[0], q[1], q[2])


if __name__ == "__main__":
    units = draw_units()
    print("Reference run for the Thursday labs. %d people. True effect of a year of schooling: %.2f." % (len(units), RHO))
    lab1(units)
    lab2(units)
