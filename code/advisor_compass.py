"""
Advisor Compass
Model-based segmentation for financial advisors.

In my Northwestern capstone (2023), our team recommended that an insurance and
investment firm replace its hand-made advisor tiers with "model-based FA
segmentation": automatic, data-driven groups that decide which content and
support each advisor gets. We didn't build it then. This script builds it:

  1. A predictive model that scores each advisor's future sales potential
  2. A clustering model that groups advisors by what they actually engage with
  3. A playbook that turns (segment x potential tier) into a content plan

The data is synthetic. No company or client data is used. I generated 3,000
fictional advisors with patterns based on the kinds of findings in the
capstone research (who reads what, who uses the portal, who wants a
wholesaler visit), then checked whether the models could find them.

Author: Emma Gao, MS in Artificial Intelligence, Indiana Wesleyan University
Built with help from Claude (Anthropic).
"""

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, silhouette_score, adjusted_rand_score
from sklearn.model_selection import train_test_split

TOPICS = ["Market trends", "Product education", "Growing my practice", "Tools & compliance"]

# ---------------------------------------------------------------------------
# 1. Create the data: 3,000 fictional advisors
# ---------------------------------------------------------------------------
# Hidden "true" groups. The clustering model never sees these labels; I only
# use them at the end to check whether it found real structure.
PERSONAS = {
    #                share  years     AUM $M  growth%      insurance portal email webinars wholesaler  content mix (trends, product, practice, tools)
    "Relationship Veterans":   dict(share=.22, years=(18, 35), aum=110, growth=(4, 4),  ins=.30, portal=2.5, email=.30, web=1, whl=11, mix=[.50, .15, .25, .10]),
    "Digital Growth Builders": dict(share=.20, years=(5, 14),  aum=38,  growth=(22, 7), ins=.25, portal=16,  email=.50, web=6, whl=3,  mix=[.20, .15, .45, .20]),
    "Product Specialists":     dict(share=.20, years=(6, 25),  aum=28,  growth=(9, 5),  ins=.85, portal=8,   email=.40, web=3, whl=8,  mix=[.15, .55, .15, .15]),
    "Efficiency Seekers":      dict(share=.20, years=(8, 22),  aum=65,  growth=(6, 4),  ins=.35, portal=22,  email=.60, web=2, whl=2,  mix=[.20, .20, .10, .50]),
    "New Starters":            dict(share=.18, years=(1, 4.5), aum=9,   growth=(15, 8), ins=.40, portal=9,   email=.55, web=8, whl=2,  mix=[.15, .35, .35, .15]),
}


def make_advisors(n=3000, seed=7):
    rng = np.random.default_rng(seed)
    names = list(PERSONAS)
    persona = rng.choice(len(names), size=n, p=[PERSONAS[k]["share"] for k in names])
    rows = []
    for i in range(n):
        p = PERSONAS[names[persona[i]]]
        years = rng.uniform(*p["years"])
        mid_years = sum(p["years"]) / 2
        aum = p["aum"] * (years / mid_years) ** 0.3 * rng.lognormal(0, 0.45)
        email_a = p["email"] * 20
        rows.append(dict(
            years=round(years, 1),
            aum_m=round(aum, 1),                                   # assets under management, $ millions
            growth=round(float(np.clip(rng.normal(*p["growth"]), -10, 50)), 1),  # book growth last 12 months, %
            insurance=int(rng.random() < p["ins"]),                # 1 = insurance-focused practice
            portal=int(rng.poisson(p["portal"])),                  # advisor portal logins per month
            email=round(rng.beta(email_a, 20 - email_a), 2),       # email open rate
            webinars=int(rng.poisson(p["web"])),                   # webinars attended last year
            wholesaler=int(rng.poisson(p["whl"])),                 # wholesaler meetings last year
            **{f"mix_{j}": v for j, v in enumerate(rng.dirichlet(np.array(p["mix"]) * 25))},
            persona=names[persona[i]],
        ))
    df = pd.DataFrame(rows)
    # What we want to predict: next year's new sales. Bigger books sell more,
    # but fast-growing, engaged advisors sell more than their size suggests.
    log_sales = (3.2 + 0.55 * np.log(df.aum_m) + 0.035 * df.growth + 0.02 * df.wholesaler
                 + 0.012 * df.portal + 0.25 * df.insurance + rng.normal(0, 0.35, n))
    df["next_year_sales_k"] = np.round(np.exp(log_sales), 0)
    df["top25"] = (df.next_year_sales_k >= df.next_year_sales_k.quantile(0.75)).astype(int)
    return df


# ---------------------------------------------------------------------------
# 2. The capstone's rule: tiers from years of experience and AUM
# ---------------------------------------------------------------------------
TIERS = ["Low", "Moderate", "High", "Superior"]


def rule_tier(years, aum_m):
    """Cut-offs from the capstone's tier ladder. When experience and AUM
    disagree, I average the two and round down."""
    exp_t = np.select([years >= 20, years >= 16, years >= 6], [3, 2, 1], 0)
    aum_t = np.select([aum_m >= 100, aum_m >= 50, aum_m >= 25], [3, 2, 1], 0)
    return (exp_t + aum_t) // 2


# ---------------------------------------------------------------------------
# 3. Model 1: who has the most future potential?
# ---------------------------------------------------------------------------
POT_FEATURES = ["log_aum", "log_years", "growth", "portal", "email", "webinars",
                "wholesaler", "insurance", "mix_0", "mix_1", "mix_2"]


def potential_features(df):
    X = df.copy()
    X["log_aum"] = np.log(X.aum_m)
    X["log_years"] = np.log(X.years)
    return X[POT_FEATURES]


# ---------------------------------------------------------------------------
# 4. Model 2: what does each advisor engage with?
# ---------------------------------------------------------------------------
# Only behavior and needs go in here, not AUM or sales, so the groups describe
# what advisors want, not how big they are.
CLU_FEATURES = ["log_years", "log_portal", "email", "log_webinars", "log_wholesaler",
                "insurance", "mix_0", "mix_1", "mix_2", "mix_3"]


def cluster_features(df):
    X = df.copy()
    X["log_years"] = np.log(X.years)
    X["log_portal"] = np.log1p(X.portal)
    X["log_webinars"] = np.log1p(X.webinars)
    X["log_wholesaler"] = np.log1p(X.wholesaler)
    return X[CLU_FEATURES]


def main():
    df = make_advisors()
    train, test = train_test_split(df, test_size=0.3, random_state=7, stratify=df.top25)
    print(f"Advisors: {len(df):,} (train {len(train):,}, test {len(test):,})")
    print(f"Top 25% threshold: ${df.next_year_sales_k.quantile(0.75):,.0f}K next-year sales\n")

    # --- Baseline: the capstone's rule ---
    test_rule = rule_tier(test.years.values, test.aum_m.values)
    rule_pick = test_rule >= 2                                # High or Superior
    n_pick = int(rule_pick.sum())

    # --- Model 1: logistic regression vs. gradient boosting ---
    pot_scaler = StandardScaler().fit(potential_features(train))
    Xtr = pot_scaler.transform(potential_features(train))
    Xte = pot_scaler.transform(potential_features(test))
    logit = LogisticRegression(max_iter=1000).fit(Xtr, train.top25)
    boost = GradientBoostingClassifier(random_state=7).fit(Xtr, train.top25)
    p_logit = logit.predict_proba(Xte)[:, 1]
    p_boost = boost.predict_proba(Xte)[:, 1]

    def pick_top(scores):                                     # same number of picks as the rule
        return scores >= np.sort(scores)[-n_pick]

    results = {}
    for name, pick, score in [("Capstone rule (years + AUM)", rule_pick, test_rule + 0.0),
                              ("Logistic regression", pick_top(p_logit), p_logit),
                              ("Gradient boosting", pick_top(p_boost), p_boost)]:
        hit = test.top25.values[pick].mean()
        found = pick[test.top25.values == 1].mean()
        auc = roc_auc_score(test.top25, score)
        results[name] = dict(auc=round(auc, 3), hit_rate=round(hit, 3), found=round(found, 3))
        print(f"{name:30s} AUC {auc:.3f} | picks {n_pick} | hit rate {hit:.0%} | found {found:.0%} of top advisors")
    print("-> Logistic regression is within a hair of gradient boosting and every factor is explainable, so I use it.\n")

    # Potential tiers from the model's score
    p_train = logit.predict_proba(Xtr)[:, 1]
    cuts = np.quantile(p_train, [0.40, 0.75, 0.90]).tolist()  # bottom 40% Low ... top 10% Superior

    # Who does the rule miss? Top-25% advisors the rule puts in Low/Moderate
    missed = test[(test.top25 == 1) & (~rule_pick)]
    print("True top-25% advisors the rule misses, by hidden group:")
    print(missed.persona.value_counts().to_string(), "\n")

    # --- Model 2: k-means clustering ---
    clu_scaler = StandardScaler().fit(cluster_features(df))
    Z = clu_scaler.transform(cluster_features(df))
    sil = {}
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=10, random_state=7).fit(Z)
        sil[k] = round(silhouette_score(Z, km_k.labels_, sample_size=2000, random_state=7), 3)
    best_k = max(sil, key=sil.get)
    print("Silhouette score by number of segments:", sil)
    print(f"-> Best k = {best_k}")

    km = KMeans(n_clusters=best_k, n_init=10, random_state=7).fit(Z)
    df["segment"] = km.labels_
    ari = adjusted_rand_score(df.persona, df.segment)
    print(f"Agreement with the hidden groups (adjusted Rand index): {ari:.2f}  (1.0 = perfect, 0 = random)\n")

    # Name each segment after its profile (here, the hidden group it matches best)
    seg_names = df.groupby("segment").persona.agg(lambda s: s.value_counts().index[0]).to_dict()
    df["segment_name"] = df.segment.map(seg_names)
    df["rule_tier"] = rule_tier(df.years.values, df.aum_m.values)
    profile = df.groupby("segment_name").agg(
        advisors=("years", "size"), years=("years", "median"), aum_m=("aum_m", "median"),
        growth=("growth", "median"), portal=("portal", "median"), webinars=("webinars", "median"),
        wholesaler=("wholesaler", "median"), insurance=("insurance", "mean"),
        top25=("top25", "mean"), rule_high=("rule_tier", lambda t: (t >= 2).mean()),
        **{f"mix_{j}": (f"mix_{j}", "mean") for j in range(4)})
    pd.set_option("display.width", 160)
    print(profile.round(2).to_string(), "\n")

    # --- Examples: score two advisors the rule and the model disagree on ---
    examples = pd.DataFrame([
        dict(years=10, aum_m=40, growth=26, insurance=0, portal=18, email=0.55,
             webinars=7, wholesaler=2, mix_0=.15, mix_1=.15, mix_2=.55, mix_3=.15),
        dict(years=28, aum_m=140, growth=3, insurance=0, portal=2, email=0.30,
             webinars=1, wholesaler=12, mix_0=.55, mix_1=.15, mix_2=.20, mix_3=.10)])
    probs = logit.predict_proba(pot_scaler.transform(potential_features(examples)))[:, 1]
    segs = km.predict(clu_scaler.transform(cluster_features(examples)))
    rules = rule_tier(examples.years.values, examples.aum_m.values)
    for (_, ex), p, s, r in zip(examples.iterrows(), probs, segs, rules):
        print(f"Advisor ({ex.years:.0f} yrs, ${ex.aum_m:.0f}M, {ex.growth:+.0f}% growth): "
              f"segment = {seg_names[int(s)]} | model: {p:.0%} chance of top 25% "
              f"({TIERS[int(np.searchsorted(cuts, p))]}) | rule: {TIERS[int(r)]}")

    # --- Save everything the web demo needs ---
    rng = np.random.default_rng(1)
    sample = df.iloc[rng.choice(len(df), 900, replace=False)]
    out = dict(
        pot=dict(features=POT_FEATURES, mean=pot_scaler.mean_.round(5).tolist(),
                 scale=pot_scaler.scale_.round(5).tolist(), coef=logit.coef_[0].round(5).tolist(),
                 intercept=round(float(logit.intercept_[0]), 5), cuts=[round(c, 5) for c in cuts]),
        clu=dict(features=CLU_FEATURES, mean=clu_scaler.mean_.round(5).tolist(),
                 scale=clu_scaler.scale_.round(5).tolist(),
                 centroids=km.cluster_centers_.round(5).tolist(),
                 names=[seg_names[i] for i in range(best_k)]),
        profile=profile.round(3).reset_index().to_dict(orient="records"),
        metrics=dict(results=results, silhouette=sil, ari=round(ari, 3), n_pick=n_pick,
                     n_test=len(test), threshold_k=float(df.next_year_sales_k.quantile(0.75))),
        points=[[float(r.years), float(r.aum_m), int(r.segment), int(r.top25)] for r in sample.itertuples()],
    )
    with open("advisor_compass_model.json", "w") as f:
        json.dump(out, f)
    print("\nSaved model parameters to advisor_compass_model.json")


if __name__ == "__main__":
    main()
