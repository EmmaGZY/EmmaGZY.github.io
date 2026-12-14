"""
Hometown Feed
Reader personas and a personalized home screen for a local news app.

The original project: a regional local news organization was moving readers
to a mobile app and needed to know which readers want which content. I combined
the client's subscriber data, readership data and a reader survey, used
clustering to find reader personas, and used a predictive model to connect
personas to who the readers are. The client's data is confidential, so this
script rebuilds the same approach on synthetic data. The personas below come
from the rebuild, not from the client.

What it does:
  1. Clusters 4,000 readers on how they read (sections, timing, device) and
     what they told us in the survey (why they read, format, alerts)
  2. Trains a model that predicts a new app user's persona from sign-up
     answers only, before they've read anything (the "cold start" problem)
  3. Tests whether 3 survey questions at sign-up are worth asking, by
     comparing a demographics-only model with a demographics + survey model
  4. Turns the predicted persona into a home screen order and an alert plan

Author: Emma Gao, MS in Artificial Intelligence, Indiana Wesleyan University
Built with help from Claude (Anthropic).
"""

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, accuracy_score
from sklearn.model_selection import train_test_split

SECTIONS = ["Breaking & safety", "Local government", "Schools & family", "High school sports",
            "Food & events", "Business & real estate", "Obituaries & community"]
AREAS = ["Urban", "Suburban", "Rural"]
SUBS = ["Print", "Digital", "Both", "Free"]
MOTIVES = ["Stay informed", "Save time", "Feel connected", "Find things to do"]
FORMATS = ["Quick updates", "In-depth stories", "Video", "Newsletter"]

# ---------------------------------------------------------------------------
# 1. Create the data: 4,000 fictional readers from 5 hidden groups
# ---------------------------------------------------------------------------
# Probabilities follow the order of the lists above. The clustering never sees
# these group labels; I only use them to check its work.
GROUPS = {
    "Morning Briefers":   dict(share=.24, age=(36, 7), area=[.35, .55, .10], kids=.35, sub=[.05, .50, .10, .35],
                               motive=[.55, .35, .05, .05], fmt=[.70, .05, .10, .15], alerts=3.5, sessions=9, mobile=.85,
                               time=[.60, .20, .20], sections=[.32, .18, .07, .05, .12, .16, .10]),
    "School-Run Parents": dict(share=.21, age=(41, 6), area=[.15, .70, .15], kids=.92, sub=[.05, .45, .20, .30],
                               motive=[.20, .05, .30, .45], fmt=[.35, .10, .15, .40], alerts=2, sessions=6, mobile=.75,
                               time=[.30, .50, .20], sections=[.12, .08, .35, .22, .13, .04, .06]),
    "Civic Watchdogs":    dict(share=.19, age=(58, 8), area=[.45, .40, .15], kids=.15, sub=[.10, .35, .45, .10],
                               motive=[.75, .05, .15, .05], fmt=[.10, .65, .05, .20], alerts=1, sessions=7, mobile=.35,
                               time=[.45, .35, .20], sections=[.14, .38, .06, .03, .05, .26, .08]),
    "Weekend Explorers":  dict(share=.18, age=(28, 5), area=[.70, .25, .05], kids=.15, sub=[.02, .30, .03, .65],
                               motive=[.10, .20, .10, .60], fmt=[.40, .05, .45, .10], alerts=1.5, sessions=3, mobile=.92,
                               time=[.15, .45, .40], sections=[.12, .04, .03, .06, .55, .15, .05]),
    "Community Keepers":  dict(share=.18, age=(71, 7), area=[.15, .40, .45], kids=.05, sub=[.55, .07, .35, .03],
                               motive=[.25, .05, .65, .05], fmt=[.15, .35, .05, .45], alerts=0.5, sessions=5, mobile=.25,
                               time=[.65, .20, .15], sections=[.10, .14, .05, .16, .08, .04, .43]),
}


def make_readers(n=4000, seed=11):
    rng = np.random.default_rng(seed)
    names = list(GROUPS)
    group = rng.choice(len(names), size=n, p=[GROUPS[k]["share"] for k in names])
    rows = []
    for i in range(n):
        g = GROUPS[names[group[i]]]
        time = rng.dirichlet(np.array(g["time"]) * 20)
        sec = rng.dirichlet(np.array(g["sections"]) * 30)
        rows.append(dict(
            # sign-up answers (what the app knows on day one)
            age=int(np.clip(rng.normal(*g["age"]), 18, 92)),
            area=rng.choice(AREAS, p=g["area"]),
            kids=int(rng.random() < g["kids"]),
            sub=rng.choice(SUBS, p=g["sub"]),
            motive=rng.choice(MOTIVES, p=g["motive"]),
            fmt=rng.choice(FORMATS, p=g["fmt"]),
            alerts=int(np.clip(round(rng.normal(g["alerts"], 1)), 0, 5)),   # alerts per day that feel OK
            # reading behavior (what the app learns over time)
            sessions=int(rng.poisson(g["sessions"])),                         # sessions per week
            mobile=round(rng.beta(g["mobile"] * 20, (1 - g["mobile"]) * 20), 2),
            morning=time[0], evening=time[1], weekend=time[2],
            **{f"sec_{j}": v for j, v in enumerate(sec)},
            group=names[group[i]],
        ))
    return pd.DataFrame(rows)


def one_hot(df, col, levels):
    return pd.DataFrame({f"{col}={v}": (df[col] == v).astype(int) for v in levels}, index=df.index)


# ---------------------------------------------------------------------------
# 2. Personas: cluster on behavior + survey answers
# ---------------------------------------------------------------------------
def persona_features(df):
    X = pd.concat([
        np.log1p(df.sessions).rename("log_sessions"), df.mobile, df.morning, df.evening, df.weekend,
        df[[f"sec_{j}" for j in range(len(SECTIONS))]],
        one_hot(df, "motive", MOTIVES), one_hot(df, "fmt", FORMATS), df.alerts], axis=1)
    return X


# ---------------------------------------------------------------------------
# 3. Cold start: predict the persona from sign-up answers only
# ---------------------------------------------------------------------------
def signup_features(df, with_survey=True):
    parts = [df.age.rename("age"), one_hot(df, "area", AREAS), df.kids, one_hot(df, "sub", SUBS)]
    if with_survey:
        parts += [one_hot(df, "motive", MOTIVES), one_hot(df, "fmt", FORMATS), df.alerts]
    return pd.concat(parts, axis=1)


def top3(shares):
    return set(np.argsort(shares)[-3:])


def main():
    df = make_readers()
    print(f"Readers: {len(df):,}")

    # --- Personas ---
    scaler = StandardScaler().fit(persona_features(df))
    Z = scaler.transform(persona_features(df))
    sil = {}
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, n_init=10, random_state=11).fit_predict(Z)
        sil[k] = round(silhouette_score(Z, labels, sample_size=2500, random_state=11), 3)
    best_k = max(sil, key=sil.get)
    print("Silhouette score by number of personas:", sil, f"-> best k = {best_k}")
    km = KMeans(n_clusters=best_k, n_init=10, random_state=11).fit(Z)
    df["persona_id"] = km.labels_
    print(f"Agreement with the hidden groups (adjusted Rand index): {adjusted_rand_score(df.group, df.persona_id):.2f}")

    # Name each persona after its profile (here, the hidden group it matches best)
    names = df.groupby("persona_id").group.agg(lambda s: s.value_counts().index[0]).to_dict()
    df["persona"] = df.persona_id.map(names)
    sec_cols = [f"sec_{j}" for j in range(len(SECTIONS))]
    profile = df.groupby("persona").agg(
        readers=("age", "size"), median_age=("age", "median"), kids=("kids", "mean"),
        mobile=("mobile", "mean"), sessions=("sessions", "mean"), alerts=("alerts", "mean"),
        morning=("morning", "mean"), evening=("evening", "mean"), weekend=("weekend", "mean"),
        **{c: (c, "mean") for c in sec_cols})
    pd.set_option("display.width", 170)
    show = profile[["readers", "median_age", "kids", "mobile", "sessions", "alerts"]].copy()
    show["top section"] = [SECTIONS[int(np.argmax(r))] for r in profile[sec_cols].values]
    print(show.round(2).to_string(), "\n")

    # --- Cold start models ---
    train, test = train_test_split(df, test_size=0.3, random_state=11, stratify=df.persona)
    popular = df[sec_cols].mean().values                          # a one-size-fits-all feed
    persona_order = sorted(names.values())
    sec_by_persona = profile.loc[persona_order, sec_cols].values  # rows follow persona_order

    def feed_hits(rec_shares, actual):                            # how many of the reader's real top 3 sections are in our top 3?
        return np.mean([len(top3(r) & top3(a)) for r, a in zip(rec_shares, actual)])

    actual = test[sec_cols].values
    results = {"Same feed for everyone": dict(accuracy=None, feed_hits=round(feed_hits([popular] * len(test), actual), 2))}
    majority = train.persona.value_counts().index[0]
    print(f"Baseline: guess '{majority}' for everyone -> persona accuracy {(test.persona == majority).mean():.0%}")
    print(f"Same feed for everyone -> {results['Same feed for everyone']['feed_hits']:.2f} of each reader's top 3 sections\n")

    models = {}
    for label, with_survey in [("Demographics only", False), ("Demographics + 3 survey questions", True)]:
        sc = StandardScaler().fit(signup_features(train, with_survey))
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(signup_features(train, with_survey)), train.persona)
        proba = clf.predict_proba(sc.transform(signup_features(test, with_survey)))
        order = [list(clf.classes_).index(p) for p in persona_order]
        rec = proba[:, order] @ sec_by_persona                    # blend persona feeds by probability
        acc = accuracy_score(test.persona, clf.predict(sc.transform(signup_features(test, with_survey))))
        hits = feed_hits(rec, actual)
        results[label] = dict(accuracy=round(acc, 3), feed_hits=round(hits, 2))
        models[label] = (sc, clf, with_survey)
        print(f"{label:36s} persona accuracy {acc:.0%} | feed matches {hits:.2f} of top 3 sections")
    print("-> Survey answers lift persona accuracy a lot, partly because the personas were built with them.")
    print("   The feed test uses reading behavior only, so it's the fairer check: a smaller but real gain.\n")

    # --- Example: a new user signs up ---
    sc, clf, _ = models["Demographics + 3 survey questions"]
    new = pd.DataFrame([dict(age=34, area="Suburban", kids=0, sub="Digital", motive="Save time",
                             fmt="Quick updates", alerts=3)])
    p = clf.predict_proba(sc.transform(signup_features(new)))[0]
    feed = np.array([p[list(clf.classes_).index(q)] for q in persona_order]) @ sec_by_persona
    print("New user (34, suburban, digital, 'save time', quick updates, 3 alerts/day):")
    print("  persona:", ", ".join(f"{c} {v:.0%}" for c, v in sorted(zip(clf.classes_, p), key=lambda t: -t[1])[:2]))
    print("  home screen:", " > ".join(SECTIONS[j] for j in np.argsort(feed)[::-1][:4]))

    # --- Save what the web demo needs ---
    sc, clf, _ = models["Demographics + 3 survey questions"]
    out = dict(
        features=list(signup_features(train).columns), mean=sc.mean_.round(5).tolist(), scale=sc.scale_.round(5).tolist(),
        classes=list(clf.classes_), coef=clf.coef_.round(5).tolist(), intercept=clf.intercept_.round(5).tolist(),
        personas=persona_order, sections=SECTIONS, sec_by_persona=sec_by_persona.round(4).tolist(),
        profile=profile.round(3).reset_index().to_dict(orient="records"), popular=popular.round(4).tolist(),
        metrics=dict(silhouette=sil, ari=round(adjusted_rand_score(df.group, df.persona_id), 3), results=results,
                     majority_acc=round(float((test.persona == majority).mean()), 3), n_test=len(test)),
    )
    with open("hometown_feed_model.json", "w") as f:
        json.dump(out, f)
    print("\nSaved model parameters to hometown_feed_model.json")


if __name__ == "__main__":
    main()
