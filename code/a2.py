# ECO346 Assignment 2. Run from the repository root: python code/a2.py
import os
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# >>> CHANGE THESE: your 5 countries (focus first) + PAK, and your base year
CODES = ["ALB", "IDN", "MWI", "CHL", "TCD", "PAK"]
BASE = 1990
FOCUS = CODES[0]
COL = dict(zip(CODES, plt.cm.Dark2.colors))
URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
os.makedirs("figures", exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.svg"); plt.close()

def labels(ax, x, ys, gap):
    """Write country codes at the line ends without overlap."""
    last = -np.inf
    for c, y in sorted(ys.items(), key=lambda k: k[1]):
        last = max(y, last + gap)
        ax.text(x, last, c, color=COL[c], va="center", fontsize=9)

# ---------- Cross-section (Q1, Q2) ----------
wdi = pd.read_csv(URL + "wdi_multi.csv")
IND = ["gdppc_ppp","life_exp","u5mr","ter_gross","internet","lfp_female","fertility","urban"]
x = (wdi[wdi.year.between(2019, 2024)].sort_values("year")
     .groupby("iso3")[IND].last().dropna())
print("Q1 countries:", len(x))          # must be 137

s = pd.DataFrame(index=x.index)
s["GDP"] = (np.log(x.gdppc_ppp) - np.log(100)) / (np.log(75000) - np.log(100))
s["Life"] = (x.life_exp - 20) / 65
s["U5MR"] = (200 - x.u5mr) / 200
s["Tertiary"] = x.ter_gross / 100
s["Internet"] = x.internet / 100
s["Female LFP"] = x.lfp_female / 100
s = s.clip(0, 1)

five = s.iloc[:, :5]
idx = pd.DataFrame({"I1": five.mean(axis=1),
                    "I2": np.exp(np.log(five).mean(axis=1)),   # a zero score gives 0
                    "I3": s.mean(axis=1)})
rank = idx.rank(ascending=False, method="min").astype(int)
print(rank.loc[CODES]); print("FOCUS ranks:", rank.loc[FOCUS].to_dict())

# Figure 1: slopegraph, drawn as I2 - I1 - I3 so both changes start from I1
order = ["I2", "I1", "I3"]
fig, ax = plt.subplots(figsize=(8, 7))
for c in CODES:
    y = rank.loc[c, order]
    ax.plot(range(3), y, "-o", color=COL[c])
    for i, v in enumerate(y):
        ax.text(i, v - 1, str(v), ha="center", fontsize=8, color=COL[c])
labels(ax, 2.08, {c: rank.loc[c, "I3"] for c in CODES}, 4)
ax.set_xticks(range(3), ["I2\n(geometric, 5)", "I1\n(arithmetic, 5)", "I3\n(arithmetic, 6)"])
ax.set_xlim(-.2, 2.35); ax.invert_yaxis(); ax.set_ylabel("World rank (1 = highest)")
ax.set_title("Figure 1. World ranks under three indices"); save("fig1")

# Figure 2a: Spearman heatmap, clustered order
z = x.copy(); z["gdppc_ppp"] = np.log(z.gdppc_ppp)
r = z.corr(method="spearman")
o = leaves_list(linkage(squareform((1 - r).values, checks=False), method="average"))
plt.figure(figsize=(8, 6.5))
sns.heatmap(r.iloc[o, o], annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True)
plt.title("Figure 2a. Spearman correlations (137 countries)"); save("fig2a")
print("Mean |correlation| with others:\n", ((r.abs().sum() - 1) / 7).sort_values())

# Figure 2b: small multiples
fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True)
for ax, c in zip(axes.flat, CODES):
    ax.barh(s.columns, s.loc[c], color=COL[c]); ax.set_title(c); ax.set_xlim(0, 1)
    ax.tick_params(labelleft=ax.get_subplotspec().is_first_col())
axes[0, 0].invert_yaxis()
for ax in axes.flat[1:]:
    ax.set_yticks(range(6), s.columns)
    ax.tick_params(labelleft=ax.get_subplotspec().is_first_col())
    if not ax.yaxis_inverted(): ax.invert_yaxis()
fig.suptitle("Figure 2b. Goalpost scores (0-1)"); save("fig2b")

# ---------- Panel (Q3, Q4) ----------
m = pd.read_csv(URL + "mpd2023.csv")
w = m[m.year.between(1950, 2022)].pivot(index="year", columns="countrycode", values="gdppc")
w = w.dropna(axis=1).drop(columns=["RUS","SUN","CSK","YUG"], errors="ignore")
print("Panel countries:", w.shape[1])   # must be 141

def hp(y, lam=100):
    n = len(y); D = np.diff(np.eye(n), 2, axis=0)
    return np.linalg.solve(np.eye(n) + lam * D.T @ D, y)

y = w[FOCUS]; ly = np.log(y)
fig, a = plt.subplots(2, 2, figsize=(12, 8))
a[0,0].plot(y); a[0,0].set_title("(a) Level, linear axis")
a[0,1].plot(y); a[0,1].set_yscale("log"); a[0,1].set_title("(b) Level, log axis")
a[1,0].plot(y / y[BASE] * 100); a[1,0].axhline(100, color="grey", ls=":")
a[1,0].set_title(f"(c) Index, {BASE} = 100")
a[1,1].plot(ly, label="log GDP pc", alpha=.5)
a[1,1].plot(ly.rolling(5, center=True).mean(), label="5-year centred MA")
a[1,1].plot(ly.index, hp(ly.values), "--", label="HP trend (λ=100)")
a[1,1].set_title("(d) Log, MA and HP trend"); a[1,1].legend()
fig.suptitle(f"Figure 3. {FOCUS} GDP per capita (Maddison 2023, 2011 international $)"); save("fig3")
print("Growth % per year:", round(100 * (ly[2022] - ly[1950]) / 72, 2))

# Figure 4a: all trajectories
fig, ax = plt.subplots(figsize=(11, 7))
ax.plot(w.index, w.values, color="lightgrey", lw=.6)
for c in CODES: ax.plot(w[c], color=COL[c], lw=2)
ax.set_yscale("log")
labels_y = {c: np.log10(w.loc[2022, c]) for c in CODES}
last = -np.inf
for c, v in sorted(labels_y.items(), key=lambda k: k[1]):
    last = max(v, last + .07); ax.text(2023, 10**last, c, color=COL[c], va="center")
ax.set_xlim(1950, 2028); ax.set_ylabel("GDP per capita (log scale)")
ax.set_title("Figure 4a. 141 countries, 1950-2022"); save("fig4a")

# Figure 4b: event time
fig, ax = plt.subplots(figsize=(10, 6)); ends = {}
for c in CODES:
    hit = w.index[w[c] >= 2 * w.loc[1950, c]]
    if len(hit) == 0:
        print(c, "never doubled"); continue
    d = int(hit[0]); print(c, "doubling year:", d)
    e = w.loc[max(1950, d - 10):min(2022, d + 25), c] / w.loc[d, c] * 100
    ax.plot(e.index - d, e.values, color=COL[c], label=f"{c} (t=0: {d})")
    ax.text(e.index[-1] - d + .4, e.values[-1], c, color=COL[c])
ax.axvline(0, color="grey", ls=":"); ax.axhline(100, color="grey", ls=":")
ax.set_xlabel("Years from doubling year"); ax.set_ylabel("Index (t=0 is 100)")
ax.legend(); ax.set_title("Figure 4b. Event time"); save("fig4b")

# Figure 4c: sigma convergence
six = np.log(w[CODES]).std(axis=1); world = np.log(w).std(axis=1)   # sample SD (ddof=1)
plt.figure(figsize=(10, 5))
plt.plot(six, label="Six countries"); plt.plot(world, label="141 countries")
plt.ylabel("SD of log GDP per capita"); plt.legend()
plt.title("Figure 4c. Sigma convergence"); save("fig4c")
print("Six SD 1950:", round(six[1950], 2), " 2022:", round(six[2022], 2))
print("World SD 1950:", round(world[1950], 2), " 2022:", round(world[2022], 2))
