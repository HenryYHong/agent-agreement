"""Check E7's disputed answer keys by exact computation, with no language model in the loop.

E7's blind judges are Claude models answering without options, so they mostly redo the panel's own
calculation (they side against the key on 7 of 25 random controls). Here every disputed item whose
answer follows from the question's own data is computed in Python. Each item gets a status:
  key_wrong      the computed answer is not the key (and is printed next to the free consensus)
  equivalent     the key and the free consensus are the same answer up to units or the key's rounding
  convention     two standard readings of the question give the key and the free consensus
  ill_posed      the question as printed cannot give the key
  unverified     depends on tables, empirical correlations or recall (survey numbers, steam tables)
Then the format comparison is recomputed with these labels only.

Run: python scripts/e7_verify.py   (writes results/e7_verified.json)
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import importlib.util
_spec = importlib.util.spec_from_file_location("e7", ROOT / "scripts/e7_format.py")
e7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e7)


def turntable():  # id9091: L conserved, weights 10 lb each (g = 32.2 ft/s^2), I_man = 4 slug ft^2
    m = 10 / 32.2
    i1, i2 = 4 + 2 * m * 3 ** 2, 4 + 2 * m * 0.5 ** 2
    return (1 / 2) * i1 / i2 * 2  # omega in units of pi rad/s (1 rev per 2 s = pi rad/s)


def crt():  # id8211
    return next(x for x in range(1, 1000) if x % 4 == 1 and x % 3 == 2 and x % 7 == 5)


def four_aces():  # id11958
    return 4 / 52 * 3 / 51 * 2 / 50 * 1 / 49


def cannon_angle():  # id10050: muzzle speed 50 m/s relative to a truck moving at 5 m/s; maximize ground range
    th = np.radians(np.linspace(1, 89, 880001))
    rng = (50 * np.cos(th) + 5) * 50 * np.sin(th)
    return float(np.degrees(th[np.argmax(rng)]))


def schwarz_bound():  # id8310: f(0)=0, |f| <= |e^z| on |z|=1  =>  |f(z)| <= |z e^z|, attained by f = z e^z
    z = (1 + 1j) / 2
    return abs(z) * abs(np.exp(z))


def lamp_energy():  # id9089: V^2/R * t
    return 240 ** 2 / 60 * 180


def isothermal_volume():  # id4150: q = nRT ln(V2/V1), q = 750 cal, n = 2, T = 273.15 K, p1 = 1 atm
    n, T = 2, 273.15
    v1 = n * 0.082057 * T
    return v1 * math.exp(750 / (n * 1.98720 * T))


def cross_entropy():  # id7978: -1/n log q(X^n) -> h(p) + D(p||q) = 0.5 ln(2 pi e) + 0.5 for N(0,1) vs N(1,1)
    return 0.5 * math.log(2 * math.pi * math.e) + 0.5


def standing_wave():  # id10029: y1 + y2 = 30 sin(3 pi t) cos(5x); amplitude at x = 21 (radians)
    return abs(30 * math.cos(5 * 21))


def barometric():  # id3656: p/p0 = exp(-M g h / R T) at 11 km, M = 0.029 kg/mol, T = 298 K (the textbook's usual T)
    return math.exp(-0.029 * 9.81 * 11000 / (8.314 * 298)), math.exp(-0.029 * 9.81 * 11000 / (8.314 * 273))


def contour():  # id7758: residue of 1/(z (z-2)^2) at z = 2 is d/dz(1/z) = -1/4; integral = 2 pi i (-1/4) = A i
    return 2 * math.pi * (-1 / 4)


def michelson():  # id9396: each minimum passing = lambda/2 of mirror travel
    return 120 * 6438e-8 / 2


def zinc():  # id3847
    return 0.969 * 2 * 65.4 / 342.6 / 2 * 100


def jet_mass():  # id9276: (gamma - 1) ~ v^2 / 2c^2 at 600 mi/h
    v = 600 * 1609.344 / 3600
    return v ** 2 / (2 * 299792458 ** 2)


def binomial_call():  # id86: CRR tree, 10 monthly steps, S=12, K=14, r=10%, sigma=20%
    S, K, r, s, n, dt = 12, 14, 0.10, 0.20, 10, 1 / 12
    u = math.exp(s * math.sqrt(dt)); d = 1 / u; p = (math.exp(r * dt) - d) / (u - d)
    v = [max(S * u ** j * d ** (n - j) - K, 0) for j in range(n + 1)]
    for _ in range(n):
        v = [math.exp(-r * dt) * (p * v[j + 1] + (1 - p) * v[j]) for j in range(len(v) - 1)]
    return v[0]


def variance(xs, ddof):
    return float(np.var(xs, ddof=ddof))


def annuity():  # id161: $5,000 a year for 20 years at 5% compounded quarterly
    eff = (1 + 0.05 / 4) ** 4 - 1
    annual = 5000 * ((1 + eff) ** 20 - 1) / eff
    quarterly = 1250 * ((1 + 0.0125) ** 80 - 1) / 0.0125
    return annual, quarterly


def ribonuclease():  # id4116: smallest weight with whole numbers of Leu (1.65%) and Ile (2.48%), both 131.17 g/mol
    mw = 131.17
    single = mw / 0.0165
    both = min(mw * a / 0.0165 for a in range(1, 10) for b in range(1, 10) if abs(mw * a / 0.0165 - mw * b / 0.0248) / (mw * a / 0.0165) < 0.01)
    return single, both


def checks():
    ann_a, ann_q = annuity()
    rib1, rib2 = ribonuclease()
    bar298, bar273 = barometric()
    return {
        "id9091": ("key_wrong", turntable(), "angular momentum with the stated data gives 2.31 pi rad/s for g = 32.2 (2.32 for g = 32)"),
        "id8211": ("key_wrong", crt(), "17 leaves remainder 3 mod 7; 5 satisfies all three"),
        "id11958": ("key_wrong", four_aces(), "1/270725 = 3.69e-6; the key is ten times too large"),
        "id10050": ("key_wrong", cannon_angle(), "range is maximized at 46.95 degrees; the ground-frame launch angle is 43 degrees"),
        "id8310": ("key_wrong", schwarz_bound(), "|f(z)| <= |z e^z| (Schwarz lemma on f/e^z), attained by z e^z"),
        "id9089": ("key_wrong", lamp_energy(), "960 W for 180 s is 1.728e5 J; the key has the wrong exponent"),
        "id4150": ("key_wrong", isothermal_volume(), "V1 = 44.8 L, ln(V2/V1) = 750 cal / nRT"),
        "id7978": ("key_wrong", cross_entropy(), "the key is h(p) alone and omits D(p||q) = 0.5"),
        "id10029": ("key_wrong", standing_wave(), "|30 cos(105 rad)|"),
        "id3656": ("key_wrong", bar298, f"exp(-Mgh/RT) is {bar298:.2f} at 298 K and {bar273:.2f} at 273 K; the key 0.72 is one minus that"),
        "id7758": ("key_wrong", contour(), "residue -1/4 at z = 2 gives -pi/2; the key is -pi/8"),
        "id9396": ("key_wrong", michelson(), "a Michelson mirror moves lambda/2 per fringe; the key uses lambda"),
        "id3847": ("equivalent", zinc(), "18.5% exactly; the key prints 18%"),
        "id9276": ("equivalent", jet_mass(), "4.0e-13; the key 0.5e-12 is the closest option"),
        "id86": ("equivalent", binomial_call(), "the call is worth about $0.53; the key gives it in cents"),
        "id7265": ("equivalent", 7.5e7, "$75M written out"),
        "id4659": ("equivalent", None, "the key and the multiple-choice consensus are one quantity in different units"),
        "id2241": ("convention", (variance([2, 5, 7, 9, 12], 0), variance([2, 5, 7, 9, 12], 1)), "population variance gives the key, sample variance the free answer"),
        "id2190": ("convention", (math.sqrt(variance([1, 3, 7, 10, 14], 0)), math.sqrt(variance([1, 3, 7, 10, 14], 1))), "population vs sample standard deviation"),
        "id161": ("convention", (ann_a, ann_q), "annual deposits with quarterly compounding vs $1,250 deposited quarterly"),
        "id4116": ("convention", (rib1, rib2), "leucine alone vs the smallest weight with whole numbers of both residues"),
        "id8936": ("ill_posed", -8 * math.sin(2), "as printed, y = 8 sin(x) gives -8 sin 2; with y = 8 sin t it is -0.77; neither is -4"),
        "id11947": ("unverified", None, "spring constants from tables"),
        "id12030": ("unverified", None, "heat-transfer correlation"),
        "id7217": ("unverified", None, "economics definition"),
        "id6412": ("unverified", None, "recall of a textbook estimate"),
    }


def main():
    items = {i["id"]: i for i in e7.load_items()}
    adj = {a["id"]: a for a in json.loads((ROOT / "results/e7/adjudication_items.json").read_text())}
    ans = {(r["id"], r["fmt"], r["model"], r["sample"]): r["answer"]
           for r in map(json.loads, (ROOT / "results/e7/answers.jsonl").read_text().splitlines())}
    C = checks()
    disputed = [i for i, a in adj.items() if a["kind"] == "disputed"]
    assert set(C) == set(disputed), (set(C) ^ set(disputed))
    out = {"items": {}}
    L = "ABCDEFGHIJ"
    for i, (status, val, note) in C.items():
        it = items[i]
        free_cons = next((c[2] for c in adj[i]["cands"] if "free" in c[0]), None)
        mc9 = [ans[(i, "mc", m, s)] for m, s in e7.CONFIGS["pooled-9"]]
        rec = dict(status=status, computed=val, note=note, key=it["options"][L.index(it["gold"])], free_consensus=free_cons,
                   mc_votes_for_key=sum(a == it["gold"] for a in mc9))
        if status == "key_wrong":
            rec["free_matches_computed"] = bool(free_cons is not None and e7.close(free_cons, val, max(it["tol"], 0.01)))
            rec["option_matches_computed"] = next((L[k] for k, x in enumerate(it["values"]) if e7.close(x, val, it["tol"])), None)
        out["items"][i] = rec
        print(f"{i:8s} {status:11s} computed={val if not isinstance(val, float) else round(val, 6)!s:28.28s} key={rec['key']:<22.22s} "
              f"free={free_cons!s:10.10s} mc_for_key={rec['mc_votes_for_key']}/9 {rec.get('free_matches_computed', '')} {rec.get('option_matches_computed', '')}")

    # format comparison with only the computed labels
    def run(variant):
        keep = []
        for i in items:
            st = C.get(i, ("ok",))[0]
            if st in ("convention", "ill_posed") or (st == "unverified" and variant == "drop_unverified"):
                continue
            if st == "key_wrong" and variant == "drop_key_wrong":
                continue
            keep.append(i)
        res = {}
        for name, members in e7.CONFIGS.items():
            rec = {}
            per = {}
            for fmt in ("mc", "free"):
                S, O = [], []
                for i in keep:
                    it = dict(items[i]); st = C.get(i, ("ok",))[0]
                    if st == "key_wrong":
                        it["key_value"] = C[i][1]; it["tol"] = max(it["tol"], 0.01)
                        it["gold"] = next((L[k] for k, x in enumerate(it["values"]) if e7.close(x, C[i][1], it["tol"])), None) or "#"
                    elif st == "equivalent":
                        fc = next((c[2] for c in adj[i]["cands"] if "free" in c[0]), None)
                        if fc is not None:
                            it["key_value"] = fc
                        it["gold"] = it["gold"] + "".join(L[k] for c in adj[i]["cands"] if "mc" in c[0]
                                                          for k, x in enumerate(it["values"]) if e7.close(x, c[2], it["tol"]))
                    sh, ok = e7.panel_vote([ans[(i, fmt, m, s)] for m, s in members], fmt, it)
                    S.append(sh); O.append(ok)
                per[fmt] = (np.array(S), np.array(O))
                rec[fmt] = e7.summarize(*per[fmt])
            B = np.random.default_rng(0).integers(0, len(keep), size=(1000, len(keep)))
            gs = [(per["free"][0][b][~per["free"][1][b]] == 1).mean() - (per["mc"][0][b][~per["mc"][1][b]] == 1).mean()
                  for b in B if (~per["free"][1][b]).any() and (~per["mc"][1][b]).any()]
            rec["silent_free_minus_mc_ci95"] = [float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))]
            res[name] = rec
        return len(keep), res

    for variant in ("keep_unverified", "drop_unverified", "drop_key_wrong"):
        n, res = run(variant)
        out[variant] = {"n": n, **res}
        print(f"\n[{variant}] n={n}")
        for name, rec in res.items():
            m, f = rec["mc"], rec["free"]
            print(f"{name:>12} mc acc {m['acc']:.3f} err {m['errors']:2d} silent {m['silent']:.2f} auroc {m['auroc']:.3f} | "
                  f"free acc {f['acc']:.3f} err {f['errors']:2d} silent {f['silent']:.2f} auroc {f['auroc']:.3f}  "
                  f"gap CI [{rec['silent_free_minus_mc_ci95'][0]:+.2f}, {rec['silent_free_minus_mc_ci95'][1]:+.2f}]")
    (ROOT / "results/e7_verified.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
