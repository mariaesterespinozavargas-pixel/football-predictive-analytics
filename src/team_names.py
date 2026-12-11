"""Unificación de nombres de equipos entre fuentes.

El nombre canónico de un equipo es el de Football-Data (la fuente con más
partidos). Para cada nombre de otra fuente se busca, dentro del mismo país:
1. un alias manual (data/reference/team_aliases.csv),
2. el mismo nombre ya normalizado (sin acentos, sin "FC", "CF", etc.),
3. una coincidencia aproximada con rapidfuzz, solo si es clara.
Si no hay coincidencia segura, se crea un equipo nuevo y queda anotado en
el reporte para revisarlo.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
ALIASES_FILE = ROOT / "data" / "reference" / "team_aliases.csv"

STOPWORDS = {
    "fc", "cf", "afc", "sc", "ac", "as", "ssc", "sl", "cd", "ud", "sd", "rc", "rcd", "fk", "sk",
    "bk", "if", "club", "de", "del", "la", "el", "le", "les", "the", "calcio", "sv", "vfb", "vfl",
    "tsg", "bsc", "pfc", "nk", "gnk", "hnk", "ogc", "aj", "og", "us", "acf", "spa", "e", "and",
    "cp", "kv", "krc", "rsc", "fsv", "sad", "jk", "ks", "cfr", "pae", "aek", "osc", "bc",
    "hotspur", "albion",
}
# "aek" se quita para comparar, pero los alias manuales protegen a AEK Atenas/Larnaca.
STOPWORDS.discard("aek")

ABBREVIATIONS = {
    "man": "manchester", "utd": "united", "nottm": "nottingham", "sheff": "sheffield",
    "wed": "wednesday", "sp": "sporting", "st": "saint", "ste": "sainte", "psg": "paris saint germain",
    "munchen": "munich", "koln": "cologne", "mgladbach": "monchengladbach",
    "m": "", "w": "", "atl": "atletico", "ein": "eintracht", "olympiakos": "olympiacos",
    "olympiacos": "olympiacos", "kobenhavn": "copenhagen", "kiev": "kyiv",
}


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = []
    for t in s.split():
        t = ABBREVIATIONS.get(t, t)
        for part in t.split():
            if part and part not in STOPWORDS and not part.isdigit():
                tokens.append(part)
    return " ".join(tokens)


@dataclass
class Match:
    team: str
    country: str
    method: str  # exact, manual, normalized, contained, fuzzy, new
    score: float | None = None


@dataclass
class TeamResolver:
    """Guarda los equipos conocidos por país y resuelve nombres de otras fuentes."""

    teams: dict[str, set[str]] = field(default_factory=dict)  # país -> nombres canónicos
    manual: dict[tuple[str, str], str] = field(default_factory=dict)  # (alias normalizado, país) -> canónico
    fuzzy_threshold: float = 90.0
    fuzzy_margin: float = 6.0
    report: list[dict] = field(default_factory=list)

    @classmethod
    def from_files(cls, aliases_file: Path = ALIASES_FILE) -> "TeamResolver":
        r = cls()
        if aliases_file.exists():
            with aliases_file.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    r.manual[(normalize(row["alias"]), row["country"])] = row["canonical"]
        return r

    def add_canonical(self, name: str, country: str) -> None:
        self.teams.setdefault(country, set()).add(name)

    def _index(self, country: str) -> dict[str, str]:
        return {normalize(n): n for n in self.teams.get(country, set())}

    @staticmethod
    def _containment(norm: str, index: dict[str, str]) -> str | None:
        """Un nombre contiene todas las palabras del otro ("Bayer Leverkusen" ⊇ "Leverkusen").

        Solo se acepta si hay un único candidato, para no confundir equipos
        parecidos (por ejemplo dos clubes "Athletic" del mismo país).
        """
        tokens = set(norm.split())
        if not tokens:
            return None
        hits = []
        for cand_norm, cand in index.items():
            ct = set(cand_norm.split())
            if not ct or len(cand_norm) < 4:
                continue
            if ct <= tokens or (tokens <= ct and len(norm) >= 4):
                hits.append(cand)
        return hits[0] if len(hits) == 1 else None

    def resolve(self, name: str, country: str | None, source: str = "") -> Match:
        country = country or "Unknown"
        known = self.teams.get(country, set())
        if name in known:
            return Match(name, country, "exact", 100.0)
        norm = normalize(name)
        if (norm, country) in self.manual:
            canonical = self.manual[(norm, country)]
            self.add_canonical(canonical, country)
            return Match(canonical, country, "manual", 100.0)
        index = self._index(country)
        if norm in index:
            return Match(index[norm], country, "normalized", 100.0)
        contained = self._containment(norm, index)
        if contained is not None:
            m = Match(contained, country, "contained", 95.0)
            self.report.append({"source": source, "alias": name, "country": country,
                                "matched": contained, "method": "contained", "score": 95.0})
            return m
        if index and norm:
            choices = list(index.keys())
            best = process.extract(norm, choices, scorer=fuzz.token_sort_ratio, limit=2)
            top_score = best[0][1]
            second = best[1][1] if len(best) > 1 else 0
            if top_score >= self.fuzzy_threshold and top_score - second >= self.fuzzy_margin:
                m = Match(index[best[0][0]], country, "fuzzy", float(top_score))
                self.report.append({"source": source, "alias": name, "country": country,
                                    "matched": m.team, "method": "fuzzy", "score": top_score})
                return m
            suggestion = index[best[0][0]]
        else:
            top_score, suggestion = None, ""
        # Sin coincidencia segura: equipo nuevo con el nombre de la fuente
        self.add_canonical(name, country)
        self.report.append({"source": source, "alias": name, "country": country, "matched": name,
                            "method": "new", "score": top_score, "suggestion": suggestion})
        return Match(name, country, "new", None)
