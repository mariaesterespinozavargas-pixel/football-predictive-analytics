"""Modelo de Dixon-Coles: fuerza de ataque y de defensa de cada equipo.

Cada equipo tiene dos números: ataque y defensa. Los goles esperados son

    local:     exp(nivel_liga + ventaja_local + ataque_local - defensa_visitante)
    visitante: exp(nivel_liga + ataque_visitante - defensa_local)

Los números se buscan para que los marcadores reales sean lo más probables
posible (máxima verosimilitud), con dos ajustes:

- Peso por antigüedad: un partido de hace un año pesa la mitad que uno de
  ayer, aproximadamente (peso = exp(-xi x días), xi = 0,0019 como en el
  artículo original).
- Un pequeño freno (penalización L2) para que un equipo con pocos partidos
  no reciba un número extremo.

Se ajusta por país, con todas sus divisiones juntas: así un equipo que
asciende llega con el nivel que traía de la categoría inferior. Cada
división tiene su propio nivel de goles y su propia ventaja de local.
Al final se estima rho (corrección de marcadores bajos) con los mismos
partidos.

En la validación el modelo se vuelve a ajustar cada semana, usando solo
partidos anteriores a esa semana.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from src.models.scores import tau

XI = 0.0019
WINDOW_DAYS = 3 * 365
PENALTY = 2.0
MIN_TEAM_MATCHES = 4


class DixonColes:
    def __init__(self, xi: float = XI, penalty: float = PENALTY, window_days: int = WINDOW_DAYS):
        self.xi, self.penalty, self.window_days = xi, penalty, window_days
        self._x0 = None

    def fit(self, matches: pd.DataFrame, ref_date: pd.Timestamp) -> "DixonColes":
        """`matches`: partidos jugados (date, competition_code, home/away_team_id, goles, neutral).
        Usa solo los anteriores a `ref_date`."""
        m = matches[(matches["date"] < ref_date)
                    & (matches["date"] >= ref_date - pd.Timedelta(days=self.window_days))]
        teams = pd.unique(np.concatenate([m["home_team_id"].values, m["away_team_id"].values]))
        comps = pd.unique(m["competition_code"].values)
        self.team_idx = {t: i for i, t in enumerate(teams)}
        self.comp_idx = {c: i for i, c in enumerate(comps)}
        counts = pd.concat([m["home_team_id"], m["away_team_id"]]).value_counts()
        self.known = set(counts[counts >= MIN_TEAM_MATCHES].index)
        nt, nc = len(teams), len(comps)
        if nt == 0:
            self.params = None
            return self
        h = m["home_team_id"].map(self.team_idx).to_numpy()
        a = m["away_team_id"].map(self.team_idx).to_numpy()
        c = m["competition_code"].map(self.comp_idx).to_numpy()
        hn = 1 - m["neutral"].to_numpy(int)
        hg = m["home_goals"].to_numpy(float)
        ag = m["away_goals"].to_numpy(float)
        days = (ref_date - m["date"]).dt.days.to_numpy(float)
        w = np.exp(-self.xi * days)

        def unpack(x):
            return x[:nt], x[nt:2 * nt], x[2 * nt:2 * nt + nc], x[2 * nt + nc:]

        def f(x):
            att, dfn, mu, home = unpack(x)
            lh = mu[c] + home[c] * hn + att[h] - dfn[a]
            la = mu[c] + att[a] - dfn[h]
            eh, ea = np.exp(lh), np.exp(la)
            nll = -np.sum(w * (hg * lh - eh + ag * la - ea))
            nll += self.penalty * (att @ att + dfn @ dfn)
            rh, ra = w * (hg - eh), w * (ag - ea)  # derivadas respecto de log lambda
            g_att = -(np.bincount(h, rh, nt) + np.bincount(a, ra, nt)) + 2 * self.penalty * att
            g_dfn = (np.bincount(a, rh, nt) + np.bincount(h, ra, nt)) + 2 * self.penalty * dfn
            g_mu = -(np.bincount(c, rh, nc) + np.bincount(c, ra, nc))
            g_home = -np.bincount(c, rh * hn, nc)
            return nll, np.concatenate([g_att, g_dfn, g_mu, g_home])

        x0 = np.concatenate([np.zeros(2 * nt), np.full(nc, 0.25), np.full(nc, 0.25)])
        if self._x0 is not None:  # arrancar desde el ajuste de la semana anterior
            old_t, old_c, old_x = self._x0
            for t, i in self.team_idx.items():
                if t in old_t:
                    j = old_t[t]
                    x0[i], x0[nt + i] = old_x[j], old_x[len(old_t) + j]
            for k, i in self.comp_idx.items():
                if k in old_c:
                    j = old_c[k]
                    x0[2 * nt + i] = old_x[2 * len(old_t) + j]
                    x0[2 * nt + nc + i] = old_x[2 * len(old_t) + len(old_c) + j]
        res = minimize(f, x0, jac=True, method="L-BFGS-B")
        self.params = res.x
        self._x0 = (dict(self.team_idx), dict(self.comp_idx), res.x)
        att, dfn, mu, home = unpack(res.x)
        self.att, self.dfn, self.mu, self.home = att, dfn, mu, home
        lh = np.exp(mu[c] + home[c] * hn + att[h] - dfn[a])
        la = np.exp(mu[c] + att[a] - dfn[h])
        r = minimize_scalar(lambda r: -np.sum(w * np.log(tau(hg, ag, lh, la, r))),
                            bounds=(-0.25, 0.25), method="bounded")
        self.rho = float(r.x)
        return self

    def predict(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Goles esperados de cada lado; NaN si algún equipo tiene menos de 4 partidos."""
        out = pd.DataFrame(np.nan, index=fixtures.index, columns=["dc_lambda_home", "dc_lambda_away", "dc_rho"])
        if self.params is None:
            return out
        h = fixtures["home_team_id"].map(self.team_idx)
        a = fixtures["away_team_id"].map(self.team_idx)
        c = fixtures["competition_code"].map(self.comp_idx)
        ok = (h.notna() & a.notna() & c.notna()
              & fixtures["home_team_id"].isin(self.known) & fixtures["away_team_id"].isin(self.known))
        if not ok.any():
            return out
        h, a, c = h[ok].astype(int).values, a[ok].astype(int).values, c[ok].astype(int).values
        hn = 1 - fixtures.loc[ok, "neutral"].fillna(0).to_numpy(int)
        out.loc[ok, "dc_lambda_home"] = np.exp(self.mu[c] + self.home[c] * hn + self.att[h] - self.dfn[a])
        out.loc[ok, "dc_lambda_away"] = np.exp(self.mu[c] + self.att[a] - self.dfn[h])
        out.loc[ok, "dc_rho"] = self.rho
        return out


def _country_rolling(played: pd.DataFrame, targets: pd.DataFrame, step_days: int, **kw) -> pd.DataFrame:
    model = DixonColes(**kw)
    out = []
    first = targets["date"].min().normalize()
    # Ajustes cada `step_days`, empezando el lunes de la semana del primer partido
    start = first - pd.Timedelta(days=first.weekday())
    for ref in pd.date_range(start, targets["date"].max() + pd.Timedelta(days=1), freq=f"{step_days}D"):
        block = targets[(targets["date"] >= ref) & (targets["date"] < ref + pd.Timedelta(days=step_days))]
        if block.empty:
            continue
        model.fit(played, ref)
        out.append(model.predict(block))
    return pd.concat(out) if out else pd.DataFrame(columns=["dc_lambda_home", "dc_lambda_away", "dc_rho"])


def _job(args):
    played, targets, step_days, kw = args
    return _country_rolling(played, targets, step_days, **kw)


def rolling_dixon_coles(matches: pd.DataFrame, targets: pd.DataFrame, step_days: int = 7,
                        processes: int = 4, **kw) -> pd.DataFrame:
    """Goles esperados de Dixon-Coles para cada partido de `targets`, ajustando
    solo con partidos anteriores. Las copas europeas quedan vacías (sus equipos
    vienen de ligas distintas)."""
    key = "competition_country"
    played = matches[matches["home_goals"].notna() & matches["away_goals"].notna()
                     & ~matches["competition_code"].isin(["UCL", "UEL"])]
    jobs = []
    for country, t in targets[~targets["competition_code"].isin(["UCL", "UEL"])].groupby(key):
        jobs.append((played[played[key] == country], t, step_days, kw))
    if processes > 1:
        from multiprocessing import Pool
        with Pool(processes) as pool:
            parts = pool.map(_job, jobs)
    else:
        parts = [_job(j) for j in jobs]
    res = pd.concat(parts) if parts else pd.DataFrame()
    return res.reindex(targets.index)
