"""Chat con los datos de la base.

El modelo de lenguaje nunca inventa cifras. Su trabajo se limita a dos cosas:

1. Entender la pregunta y elegir UNA consulta de la lista ``CONSULTAS``
   (forma, promedios de la temporada, goleadores, historial, tabla, último
   análisis, factores) con sus argumentos.
2. Redactar la respuesta con los números que devolvió esa consulta.

La consulta la ejecuta Python sobre la base, no el modelo. Y antes de
mostrar la respuesta redactada se comprueba que cada número que aparece en
ella esté en los datos; si hay uno que no está, se descarta y se muestra la
respuesta directa (una plantilla en español con los mismos datos).

Sin clave de Gemini el chat sigue funcionando: la consulta se elige con
palabras clave ("córners", "goleadores", "historial"...) y la respuesta es
la plantilla.
"""
from __future__ import annotations

import json
import re
from datetime import date as Date
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sqlalchemy import text

from src import database as db
from src.api import stats
from src.features.data import EUROPEAN_CODES, played_mask
from src.llm import LLMError, ProveedorLLM
from src.seasons import season_for_date
from src.team_names import normalize

CONSULTAS: dict[str, dict] = {
    "metricas": {
        "descripcion": "Qué significa una métrica o un concepto del modelo (Log-Loss, Brier, RPS, ECE, "
                       "calibración, acierto, confianza, goles esperados, Elo, Dixon-Coles, Monte Carlo, rango "
                       "del 90 %, cuota justa) y cuánto da en este proyecto.",
        "argumentos": {"metrica": "log_loss, brier, rps, ece, calibracion, acierto, confianza, goles_esperados, "
                                  "elo, dixon_coles, monte_carlo, rango_90, cuota_justa o todas"},
    },
    "mercados": {
        "descripcion": "Pronóstico completo de un partido analizado: quién gana, más/menos de 1,5, 2,5 y 3,5 "
                       "goles, si ambos marcan y córners, con qué tan fiable es el modelo en cada uno. Sirve "
                       "para «ármame una apuesta» o «¿habrá más de 2,5 goles?». Sin equipos, el análisis en pantalla.",
        "argumentos": {"equipo": "opcional", "rival": "opcional"},
    },
    "cuota_justa": {
        "descripcion": "Convierte las probabilidades del análisis en cuotas: la cuota justa (1 / probabilidad) "
                       "y una cuota prudente que usa el extremo pesimista del rango del 90 %. Sin equipos, la "
                       "del análisis que se está mirando.",
        "argumentos": {"equipo": "opcional", "rival": "opcional"},
    },
    "forma": {
        "descripcion": "Últimos partidos de un equipo (todas las competiciones): resultados, puntos y goles.",
        "argumentos": {"equipo": "nombre del equipo", "partidos": "5 o 10 (por defecto 5)",
                       "condicion": "todos, local o visitante"},
    },
    "temporada": {
        "descripcion": "Promedios del equipo en su liga en la temporada actual: puntos, goles y córners por "
                       "partido, en total, de local o de visitante.",
        "argumentos": {"equipo": "nombre del equipo", "condicion": "todos, local o visitante"},
    },
    "goleadores": {
        "descripcion": "Jugadores del equipo con más goles en la temporada (datos de FBref/Understat).",
        "argumentos": {"equipo": "nombre del equipo"},
    },
    "historial": {
        "descripcion": "Últimos partidos entre dos equipos y cuántos ganó cada uno.",
        "argumentos": {"equipo": "primer equipo", "rival": "segundo equipo"},
    },
    "clasificacion": {
        "descripcion": "Posición del equipo en la tabla de su liga esta temporada, con puntos y diferencia de goles.",
        "argumentos": {"equipo": "nombre del equipo"},
    },
    "ultimo_analisis": {
        "descripcion": "La predicción del sistema para un partido: probabilidades 1X2, goles esperados y "
                       "marcador más probable. Sin equipos, la del análisis que se está mirando.",
        "argumentos": {"equipo": "opcional", "rival": "opcional"},
    },
    "factores": {
        "descripcion": "Por qué el modelo da esas probabilidades: los factores que más movieron la predicción "
                       "(forma, Elo, descanso, local/visitante...).",
        "argumentos": {"equipo": "opcional", "rival": "opcional"},
    },
}

AYUDA = ("Puedo responder con los datos de la base sobre: la forma reciente de un equipo, sus promedios de la "
         "temporada (puntos, goles y córners, de local o de visitante), sus goleadores, el historial entre dos "
         "equipos, su puesto en la tabla, la predicción de un partido analizado y los factores que la explican. "
         "También explico las métricas del modelo (Log-Loss, Brier, calibración...) y paso las probabilidades "
         "de un análisis a cuotas justas.")

ROOT = Path(__file__).resolve().parents[1]

# Explicaciones de las métricas y conceptos. Los números del proyecto se leen
# de reports/ (los escribe scripts/train_models.py), nunca se escriben aquí.
GLOSARIO: dict[str, dict] = {
    "log_loss": {
        "nombre": "Log-Loss",
        "que_es": "Mide qué probabilidad le había dado el modelo a lo que de verdad pasó. Si dio 60 % al "
                  "ganador, suma -ln(0,60) = 0,51; si dio 10 %, suma 2,30. Se promedia en todos los partidos.",
        "como_leerla": "Más bajo es mejor. Castiga mucho estar muy seguro y fallar. Dar 33 % a todo da 1,099.",
        "por_que_importa": "Es la métrica principal del proyecto porque premia probabilidades honestas, no "
                           "solo acertar el favorito.",
    },
    "brier": {
        "nombre": "Brier",
        "que_es": "Error al cuadrado entre las tres probabilidades y lo que pasó (1 para el resultado real, 0 "
                  "para los otros).",
        "como_leerla": "Más bajo es mejor, entre 0 y 2. Castiga los errores grandes menos que el Log-Loss.",
        "por_que_importa": "Confirma lo que dice el Log-Loss con otra forma de medir.",
    },
    "rps": {
        "nombre": "RPS (Ranked Probability Score)",
        "que_es": "Como el Brier, pero sabe que el empate está en medio: predecir empate cuando gana el local "
                  "es un error menor que predecir victoria visitante.",
        "como_leerla": "Más bajo es mejor. Es la métrica clásica en estudios de fútbol.",
        "por_que_importa": "Respeta el orden natural local > empate > visitante.",
    },
    "ece": {
        "nombre": "ECE (error de calibración esperado)",
        "que_es": "Se agrupan los partidos según la probabilidad que dio el modelo al favorito (por ejemplo, "
                  "todos los de 60-70 %) y se compara con cuántas veces ganó de verdad. El ECE es la "
                  "diferencia media.",
        "como_leerla": "Más bajo es mejor. 0,01 significa que se equivoca en un punto porcentual de media.",
        "por_que_importa": "Dice si un 70 % del modelo significa de verdad 7 de cada 10.",
    },
    "calibracion": {
        "nombre": "Calibración",
        "que_es": "Que las probabilidades digan la verdad: de todos los partidos en que el modelo da 70 %, el "
                  "favorito debería ganar cerca del 70 %.",
        "como_leerla": "En el gráfico de calibración, los puntos deben caer sobre la diagonal.",
        "por_que_importa": "Se probaron temperatura, vector scaling e isotónica; ninguna mejoró, porque los "
                           "modelos ya salían calibrados.",
    },
    "acierto": {
        "nombre": "Acierto",
        "que_es": "Porcentaje de partidos en que el resultado más probable según el modelo fue el que pasó.",
        "como_leerla": "Más alto es mejor, pero en el 1X2 ni las casas de apuestas pasan del 51 %, porque hay "
                       "tres resultados y el fútbol tiene mucho azar.",
        "por_que_importa": "Es fácil de entender, pero no dice si las probabilidades son buenas; por eso la "
                           "métrica principal es el Log-Loss.",
    },
    "confianza": {
        "nombre": "Confianza",
        "que_es": "Depende de la probabilidad del favorito: alta con 60 % o más, media entre 45 y 60 %, baja "
                  "por debajo de 45 %.",
        "como_leerla": "Cada nivel trae cuántas veces ganó el favorito en los partidos de prueba.",
        "por_que_importa": "Convierte un porcentaje en algo concreto: qué tan seguido sale bien.",
    },
    "goles_esperados": {
        "nombre": "Goles esperados",
        "que_es": "Cuántos goles se espera que marque cada equipo en promedio, según el modelo de goles "
                  "(XGBoost con distribución de Poisson).",
        "como_leerla": "No es un marcador: 1,6 significa que en muchos partidos así el equipo marcaría 1,6 "
                       "goles de media.",
        "por_que_importa": "De ahí salen la tabla de marcadores, más/menos de 2,5 y ambos marcan.",
    },
    "elo": {
        "nombre": "Elo",
        "que_es": "Un puntaje de fuerza de cada equipo que sube cuando gana y baja cuando pierde; sube más si "
                  "le gana a un rival fuerte.",
        "como_leerla": "La diferencia de Elo entre los dos equipos es una de las variables más usadas por los "
                       "modelos.",
        "por_que_importa": "Resume años de resultados en un solo número.",
    },
    "dixon_coles": {
        "nombre": "Dixon-Coles",
        "que_es": "Modelo de 1997 que estima el ataque y la defensa de cada equipo con Poisson y corrige los "
                  "marcadores bajos (0-0, 1-0, 0-1, 1-1), que salen más de lo que dice Poisson.",
        "como_leerla": "Da más peso a los partidos recientes.",
        "por_que_importa": "Es uno de los cinco modelos del ensamble.",
    },
    "monte_carlo": {
        "nombre": "Monte Carlo",
        "que_es": "Se simula el partido 10.000 veces sorteando goles con los goles esperados, que además se "
                  "mueven un poco en cada simulación.",
        "como_leerla": "Lo que más se repite en las simulaciones es lo más probable.",
        "por_que_importa": "De ahí salen el rango del 90 % y la probabilidad de sorpresa.",
    },
    "rango_90": {
        "nombre": "Rango del 90 %",
        "que_es": "Entre qué valores se mueve cada probabilidad si los goles esperados cambian dentro de su "
                  "margen de error.",
        "como_leerla": "Si el local tiene 55 % con rango 49-61 %, el modelo no puede afinar más que eso.",
        "por_que_importa": "Muestra la incertidumbre en lugar de esconderla.",
    },
    "cuota_justa": {
        "nombre": "Cuota justa",
        "que_es": "La cuota decimal que corresponde a una probabilidad: 1 dividido por la probabilidad. Un "
                  "50 % equivale a cuota 2,00.",
        "como_leerla": "Las casas pagan menos que la cuota justa porque se quedan con un margen (en la base, "
                       "las cuotas suman cerca de 106-107 % en vez de 100 %).",
        "por_que_importa": "Permite comparar el modelo con el mercado en la misma escala.",
    },
}

ALIAS_METRICA = {
    "log loss": "log_loss", "logloss": "log_loss", "log-loss": "log_loss", "perdida logaritmica": "log_loss",
    "entropia cruzada": "log_loss", "brier": "brier", "rps": "rps", "ranked probability": "rps",
    "ece": "ece", "error de calibracion": "ece", "calibracion": "calibracion", "calibrad": "calibracion",
    "acierto": "acierto", "precision": "acierto", "accuracy": "acierto", "confianza": "confianza",
    "goles esperados": "goles_esperados", "xg": "goles_esperados", "elo": "elo", "dixon": "dixon_coles",
    "monte carlo": "monte_carlo", "simulacion": "monte_carlo", "rango": "rango_90", "intervalo": "rango_90",
    "cuota justa": "cuota_justa",
}

EJEMPLOS = [
    "Dame el pronóstico completo: ganador, goles, ambos marcan y córners",
    "¿Qué es el Log-Loss?",
    "¿Cuál sería una cuota justa para este partido?",
    "¿Cómo viene el Arsenal en los últimos 5 partidos?",
    "¿Cuántos córners promedia el Atlético de local esta temporada?",
    "Historial entre Real Madrid y Barcelona",
    "¿En qué puesto va el Betis?",
    "¿Por qué el modelo le da más opciones al local?",
]

# Apodos que no están entre los alias de la base (se comparan ya normalizados).
APODOS = {
    "barca": "Barcelona", "atleti": "Ath Madrid", "atletico": "Ath Madrid", "atletico madrid": "Ath Madrid",
    "madrid": "Real Madrid", "real": "Real Madrid", "merengue": "Real Madrid", "city": "Man City",
    "united": "Man United", "spurs": "Tottenham", "juve": "Juventus", "bayern": "Bayern Munich",
    "psg": "Paris SG", "athletic": "Ath Bilbao", "athletic bilbao": "Ath Bilbao", "real sociedad": "Sociedad",
    "sporting lisboa": "Sp Lisbon", "inter milan": "Inter", "boca": "Boca Juniors", "river": "River Plate",
    "bvb": "Dortmund", "borussia dortmund": "Dortmund", "gladbach": "M'gladbach", "colchoneros": "Ath Madrid",
    "culés": "Barcelona", "cules": "Barcelona", "blaugrana": "Barcelona", "gunners": "Arsenal",
    "reds": "Liverpool", "blues": "Chelsea", "betis": "Betis", "real betis": "Betis",
}
# Palabras corrientes que coinciden con el nombre de algún equipo ("Como", "Union"...).
NO_EQUIPO = {
    "como", "cuantos", "cuantas", "cuanto", "que", "quien", "cual", "por", "para", "porque", "esta", "este",
    "goles", "gol", "partido", "partidos", "temporada", "liga", "tabla", "forma", "racha", "local", "visitante",
    "casa", "fuera", "ultimos", "ultimo", "contra", "entre", "gana", "ganar", "modelo", "mas", "menos",
    "opciones", "corners", "corner", "promedio", "media", "historial", "goleador", "goleadores", "jugadores",
    "union", "sporting", "nacional", "independiente", "olimpia", "universidad", "progreso", "victoria",
    "real", "city", "united", "athletic", "club", "puesto", "posicion", "lider", "analisis", "factores", "va",
    "le", "al", "lo", "los", "las", "un", "una", "en", "y", "o", "a", "con", "sin", "sus", "su", "mi",
}

PALABRAS = {
    "mercados": ("apuesta", "apuestas", "apostar", "armame", "arma una", "combinada", "ambos marcan",
                 "ambos equipos", "anotaran", "anotan los dos", "marcan los dos", "mas de 1", "mas de 2",
                 "mas de 3", "menos de 1", "menos de 2", "menos de 3", "over", "under", "goles en total",
                 "total de goles", "cuantos goles habra", "mercados", "pronostico completo"),
    "cuota_justa": ("cuota", "cuotas", "momio", "value bet", "valor esperado"),
    "metricas": ("metrica", "metricas", "log loss", "logloss", "log-loss", "brier", " rps ", " ece ",
                 "calibracion", "calibrad", "que tan bueno", "que tan preciso", "precision del modelo",
                 "acierto del modelo", "que significa", "que es el ", "que es la ", "que significan", "explicame las", "explica las"),
    "factores": ("por que", "porque", "factor", "explica", "influye", "influyo", "razon", "motivo", "favorito",
                 "mas opciones", "menos opciones"),
    "ultimo_analisis": ("analisis", "prediccion", "probabilidad", "pronostico", "quien gana", "resultado probable",
                        "marcador probable", "goles esperados"),
    "goleadores": ("goleador", "goleadores", "anotador", "pichichi", "quien marca", "quien hace goles",
                   "maximo artillero", "jugadores"),
    "clasificacion": ("tabla", "posicion", "clasificacion", "puesto", "lider", "puntos lleva", "cuantos puntos"),
    "historial": ("historial", "h2h", "enfrentamiento", "enfrentamientos", "cara a cara", "contra", "entre",
                  " vs ", "versus"),
    "temporada": ("corner", "corners", "promedia", "promedio", "media", "temporada", "por partido",
                  "goles a favor", "goles en contra", "recibe", "encaja"),
    "forma": ("forma", "racha", "ultimos", "como le fue", "como viene", "como llega", "resultados", "momento"),
}

PROMPT_ELEGIR = """Eres el asistente de una app de predicción de fútbol. No respondes la pregunta: solo
eliges qué consulta de la base de datos hay que ejecutar para responderla.

Consultas disponibles (nombre: descripción; argumentos):
{catalogo}

Análisis que la persona está mirando ahora: {contexto}

Devuelve solo JSON con esta forma:
{{"consulta": "<nombre o ninguna>", "equipo": "<texto o null>", "rival": "<texto o null>",
  "condicion": "todos|local|visitante", "partidos": 5, "metrica": "<solo para metricas>"}}

- Escribe los equipos como los escribió la persona (por ejemplo "Atlético", "Barça").
- Si la pregunta habla del local o del visitante del análisis que está mirando, usa ese equipo.
- Si ninguna consulta sirve, usa "ninguna"."""

PROMPT_REDACTAR = """Responde la pregunta en español, en 2 a 5 frases claras y naturales, usando SOLO los
datos del JSON. Reglas:
- No agregues ningún número, fecha, nombre o dato que no esté en el JSON.
- Si el JSON dice que falta información ("sin_datos"), dilo con esas palabras y no completes.
- Escribe los decimales con coma (1,5) y las probabilidades en porcentaje si te sirve (0,53 = 53 %).
- Si el JSON trae ganador, goles (más/menos de 1,5, 2,5 y 3,5), ambos marcan y córners, menciona cada
  uno con su porcentaje redondeado (69 %, no 69,64 %) y di en qué mercados el modelo es poco fiable
  según "fiabilidad". En ese caso puedes usar hasta 8 frases.
- Si hablas de cuotas, explica el cálculo y repite la advertencia del JSON. Nunca digas que conviene
  apostar ni cuánto apostar.

Pregunta: {pregunta}

Datos (JSON):
{datos}"""


def _n(x, d: int = 1) -> str:
    """Número con coma decimal: 1.53 -> "1,5"."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{float(x):.{d}f}".replace(".", ",")
    return s.rstrip("0").rstrip(",") if "," in s else s


def _plural(n: int, uno: str, varios: str) -> str:
    return f"{n} {uno if n == 1 else varios}"


def _pct(p) -> str:
    return "—" if p is None else f"{_n(p * 100, 0)} %"


def _sin_tildes(t: str) -> str:
    import unicodedata

    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


class Chatbot:
    def __init__(self, analyzer, proveedor: ProveedorLLM | None = None):
        self.a = analyzer
        self.proveedor = proveedor
        self._indice: dict[str, list[int]] | None = None
        self._peso: dict[int, float] = {}

    # ------------------------------------------------------------ equipos
    def _preparar_indice(self) -> None:
        if self._indice is not None:
            return
        indice: dict[str, set[int]] = {}
        for tid, nombres in self.a._search_index.items():
            for n in nombres:
                indice.setdefault(n, set()).add(int(tid))
        nombre_a_id = {v: k for k, v in getattr(self.a, "team_names_en", self.a.team_names).items()}
        for apodo, equipo in APODOS.items():
            if equipo in nombre_a_id:
                indice[normalize(apodo)] = {int(nombre_a_id[equipo])}  # el apodo manda
        self._indice = {k: sorted(v) for k, v in indice.items() if k}

        # Peso de cada equipo para desempatar: partidos del último año, más si es de primera división.
        m = self.a.matches
        reciente = m[m["date"] >= m["date"].max() - pd.Timedelta(days=365)]
        nivel = dict(zip(self.a.competitions["code"], self.a.competitions["level"]))
        w = reciente["competition_code"].map(lambda c: 3.0 if nivel.get(c) == 1 else 1.0)
        peso = pd.concat([pd.Series(w.values, index=reciente["home_team_id"].values),
                          pd.Series(w.values, index=reciente["away_team_id"].values)]).groupby(level=0).sum()
        self._peso = {int(k): float(v) for k, v in peso.items()}

    def _mejor_de(self, ids: list[int]) -> int:
        return max(ids, key=lambda t: (self._peso.get(t, 0.0), -t))

    def buscar_equipo(self, texto: str | None) -> int | None:
        """Un nombre escrito a mano -> id del equipo (alias, apodos y parecido)."""
        if not texto:
            return None
        self._preparar_indice()
        q = normalize(texto)
        if not q:
            return None
        if q in self._indice:
            return self._mejor_de(self._indice[q])
        candidatos = []
        for alias, ids in self._indice.items():
            s = max(fuzz.WRatio(q, alias), 100 if alias.startswith(q) and len(q) >= 4 else 0)
            if s >= 88:
                candidatos.extend((s, self._peso.get(t, 0.0), t) for t in ids)
        if not candidatos:
            return None
        candidatos.sort(reverse=True)
        return int(candidatos[0][2])

    def equipos_en(self, pregunta: str) -> list[int]:
        """Equipos nombrados en la pregunta, en el orden en que aparecen."""
        self._preparar_indice()
        tokens = normalize(pregunta).split()
        usados = [False] * len(tokens)
        hallados: list[tuple[int, int]] = []
        for largo in range(4, 0, -1):
            for i in range(len(tokens) - largo + 1):
                if any(usados[i:i + largo]):
                    continue
                frase = " ".join(tokens[i:i + largo])
                # "Como" es un equipo, pero solo cuenta así si va con artículo: "al Como", "del Como".
                articulo = i > 0 and tokens[i - 1] in ("al", "del")
                if largo == 1 and frase in NO_EQUIPO and frase not in APODOS and not articulo:
                    continue
                if largo == 1 and len(frase) < 3:
                    continue
                ids = self._indice.get(frase)
                if ids:
                    tid = self._mejor_de(ids)
                    if tid not in [h[1] for h in hallados]:
                        hallados.append((i, tid))
                    for j in range(i, i + largo):
                        usados[j] = True
        return [tid for _, tid in sorted(hallados)]

    def _nombre_liga(self, codigo: str) -> str:
        from src import nombres_es
        return nombres_es.competicion(codigo, self.a._competition(codigo)["name"])

    def _nombre(self, tid: int) -> str:
        return self.a.team_names.get(tid, str(tid))

    def _liga(self, tid: int) -> str | None:
        """La liga del equipo: la competición nacional en la que más jugó el último año."""
        m = self.a.matches
        suyos = m[((m["home_team_id"] == tid) | (m["away_team_id"] == tid))
                  & ~m["competition_code"].isin(EUROPEAN_CODES)]
        if suyos.empty:
            return None
        ultimo = suyos["date"].max()
        recientes = suyos[suyos["date"] >= ultimo - pd.Timedelta(days=365)]
        return str(recientes["competition_code"].value_counts().idxmax())

    # ------------------------------------------------------------ consultas
    def ejecutar(self, consulta: str, args: dict, analisis: dict | None = None) -> dict:
        if consulta not in CONSULTAS:
            return {"sin_datos": AYUDA}
        return getattr(self, f"_q_{consulta}")(args, analisis)

    def _equipo_arg(self, args: dict, clave: str = "equipo") -> tuple[int | None, dict | None]:
        valor = args.get(clave)
        if isinstance(valor, int):
            return valor, None
        tid = self.buscar_equipo(valor)
        if valor and tid is None:
            return None, {"sin_datos": f"No encontré el equipo «{valor}» en la base."}
        if tid is None:
            return None, {"sin_datos": "No sé de qué equipo hablas. Escribe su nombre, por ejemplo «Arsenal»."}
        return tid, None

    def _q_forma(self, args: dict, analisis: dict | None) -> dict:
        tid, err = self._equipo_arg(args)
        if err:
            return err
        n = 10 if int(args.get("partidos") or 5) >= 10 else 5
        cond = args.get("condicion") or "todos"
        m = self.a.matches
        filas = stats._team_rows(m[played_mask(m)], tid)
        if cond in ("local", "visitante"):
            filas = filas[filas["venue"] == ("L" if cond == "local" else "V")]
        ult = filas.tail(n)
        if ult.empty:
            return {"equipo": self._nombre(tid), "sin_datos": "No hay partidos jugados de este equipo en la base."}
        resumen = stats._summary(ult)
        return {
            "equipo": self._nombre(tid), "condicion": cond, "partidos": int(len(ult)),
            "victorias": resumen["victorias"], "empates": resumen["empates"], "derrotas": resumen["derrotas"],
            "puntos_por_partido": resumen["puntos_por_partido"], "goles_a_favor_por_partido": resumen["goles_a_favor"],
            "goles_en_contra_por_partido": resumen["goles_en_contra"],
            "partidos_detalle": [
                {"fecha": r.date.date().isoformat(), "competicion": r.competition, "condicion": r.venue,
                 "rival": self._nombre(int(r.opponent_id)), "marcador": f"{int(r.gf)}-{int(r.ga)}",
                 "resultado": r.result} for r in ult.iloc[::-1].itertuples()],
        }

    def _q_temporada(self, args: dict, analisis: dict | None) -> dict:
        tid, err = self._equipo_arg(args)
        if err:
            return err
        liga = self._liga(tid)
        if liga is None:
            return {"equipo": self._nombre(tid), "sin_datos": "Este equipo no tiene partidos de liga en la base."}
        temporada = self.a.current_season(liga)
        cond = args.get("condicion") or "todos"
        m = self.a.matches
        m = m[played_mask(m) & (m["competition_code"] == liga) & (m["season"] == temporada)]
        filas = stats._team_rows(m, tid)
        if cond in ("local", "visitante"):
            filas = filas[filas["venue"] == ("L" if cond == "local" else "V")]
        nombre_liga = self._nombre_liga(liga)
        base = {"equipo": self._nombre(tid), "liga": nombre_liga, "temporada": temporada, "condicion": cond}
        if filas.empty:
            return base | {"sin_datos": f"Todavía no hay partidos de {self._nombre(tid)} en {nombre_liga} "
                                        f"{temporada}" + ("" if cond == "todos" else f" como {cond}") + "."}
        r = stats._summary(filas)
        out = base | {
            "partidos": r["partidos"], "victorias": r["victorias"], "empates": r["empates"],
            "derrotas": r["derrotas"], "puntos_por_partido": r["puntos_por_partido"],
            "goles_a_favor_por_partido": r["goles_a_favor"], "goles_en_contra_por_partido": r["goles_en_contra"],
            "corners_a_favor_por_partido": r["corners_a_favor"], "corners_en_contra_por_partido": r["corners_en_contra"],
            "ultimo_partido": filas["date"].max().date().isoformat(),
        }
        if r["corners_a_favor"] is None:
            out["sin_datos"] = f"La fuente no trae córners de {nombre_liga}."
        return out

    def _q_goleadores(self, args: dict, analisis: dict | None) -> dict:
        tid, err = self._equipo_arg(args)
        if err:
            return err
        plantilla, temporada = self.a.squad(tid)
        if plantilla.empty:
            return {"equipo": self._nombre(tid),
                    "sin_datos": "Todavía no hay datos de jugadores en la base (la descarga de FBref está pendiente), "
                                 "así que no puedo decir quiénes son los goleadores."}
        top = plantilla.sort_values(["goals", "minutes"], ascending=False).head(5)
        return {"equipo": self._nombre(tid), "temporada": temporada,
                "goleadores": [{"jugador": r.name, "goles": int(r.goals or 0), "minutos": int(r.minutes or 0)}
                               for r in top.itertuples()]}

    def _q_historial(self, args: dict, analisis: dict | None) -> dict:
        a, err = self._equipo_arg(args)
        if err:
            return err
        b, err = self._equipo_arg(args, "rival")
        if err:
            return err
        if a == b:
            return {"sin_datos": "Para el historial necesito dos equipos distintos."}
        manana = pd.Timestamp(self.a.today) + pd.Timedelta(days=1)
        h = stats.head_to_head(self.a.matches, a, b, manana, self.a.team_names)
        base = {"equipo": self._nombre(a), "rival": self._nombre(b)}
        if not h["partidos"]:
            return base | {"sin_datos": f"No hay partidos entre {base['equipo']} y {base['rival']} en la base."}
        return base | {
            "partidos": len(h["partidos"]), f"victorias_{base['equipo']}": h["victorias_equipo_local"],
            "empates": h["empates"], f"victorias_{base['rival']}": h["victorias_equipo_visitante"],
            "partidos_detalle": [{"fecha": p["fecha"], "local": p["local"], "visitante": p["visitante"],
                                  "marcador": f"{p['goles_local']}-{p['goles_visitante']}"}
                                 for p in reversed(h["partidos"])],
        }

    def _q_clasificacion(self, args: dict, analisis: dict | None) -> dict:
        tid, err = self._equipo_arg(args)
        if err:
            return err
        liga = self._liga(tid)
        if liga is None:
            return {"equipo": self._nombre(tid), "sin_datos": "Este equipo no tiene partidos de liga en la base."}
        temporada = self.a.current_season(liga)
        m = self.a.matches
        m = m[played_mask(m) & (m["competition_code"] == liga) & (m["season"] == temporada)]
        nombre_liga = self._nombre_liga(liga)
        if m.empty:
            return {"equipo": self._nombre(tid), "liga": nombre_liga, "temporada": temporada,
                    "sin_datos": f"Todavía no hay partidos de {nombre_liga} {temporada}."}
        tabla = tabla_liga(m)
        if tid not in tabla.index:
            return {"equipo": self._nombre(tid), "liga": nombre_liga, "temporada": temporada,
                    "sin_datos": f"{self._nombre(tid)} no juega {nombre_liga} {temporada}."}
        fila = tabla.loc[tid]
        lider = tabla.iloc[0]
        return {"equipo": self._nombre(tid), "liga": nombre_liga, "temporada": temporada,
                "posicion": int(fila["pos"]), "equipos_en_la_tabla": int(len(tabla)), "puntos": int(fila["pts"]),
                "partidos_jugados": int(fila["pj"]), "diferencia_de_goles": int(fila["dg"]),
                "lider": self._nombre(int(tabla.index[0])), "puntos_del_lider": int(lider["pts"]),
                "nota": "Tabla calculada con los partidos de la base: puede no incluir sanciones de puntos."}

    def _analisis_para(self, args: dict, analisis: dict | None) -> tuple[dict | None, dict | None]:
        """El análisis en pantalla, o el último guardado de esos equipos."""
        if not args.get("equipo") and not args.get("rival"):
            if analisis:
                return analisis, None
            guardado = self._ultimo_guardado(None, None)
            if guardado is None:
                return None, {"sin_datos": "Todavía no se analizó ningún partido. Analiza uno y vuelve a preguntar."}
            return guardado, None
        a, err = self._equipo_arg(args)
        if err:
            return None, err
        b = None
        if args.get("rival"):
            b, err = self._equipo_arg(args, "rival")
            if err:
                return None, err
        if analisis:
            ids = {analisis["partido"]["local"]["id"], analisis["partido"]["visitante"]["id"]}
            if a in ids and (b is None or b in ids):
                return analisis, None
        guardado = self._ultimo_guardado(a, b)
        if guardado is None:
            quien = self._nombre(a) + (f" y {self._nombre(b)}" if b else "")
            return None, {"sin_datos": f"No hay ningún análisis guardado de {quien}. Analiza el partido primero."}
        return guardado, None

    def _ultimo_guardado(self, a: int | None, b: int | None) -> dict | None:
        t = db.analyses
        q = t.select().order_by(t.c.id.desc()).limit(1)
        if a is not None:
            cond = (t.c.home_team_id == a) | (t.c.away_team_id == a)
            if b is not None:
                cond = ((t.c.home_team_id == a) & (t.c.away_team_id == b)) | \
                       ((t.c.home_team_id == b) & (t.c.away_team_id == a))
            q = q.where(cond)
        with self.a.engine.connect() as conn:
            row = conn.execute(q).mappings().first()
        if row is None:
            return None
        out = dict(row["result"])
        out["analisis_id"] = int(row["id"])
        return out

    def _resultados_proyecto(self) -> dict:
        """Cifras medidas en las temporadas de prueba (reports/), si están."""
        out: dict = {}
        try:
            r = pd.read_csv(ROOT / "reports" / "resultados_1x2.csv")
            r = r[r["partidos"] == "con_cuotas"].set_index("modelo")
            nombres = {"ensamble_sin_cuotas": "modelo_sin_cuotas", "ensamble_con_cuotas": "modelo_con_cuotas",
                       "mercado_apertura": "casas_de_apuestas_apertura", "mercado_cierre": "casas_de_apuestas_cierre",
                       "frecuencias_historicas": "siempre_lo_mismo"}
            for k, v in nombres.items():
                if k in r.index:
                    f = r.loc[k]
                    out[v] = {"log_loss": round(float(f["log_loss"]), 4), "brier": round(float(f["brier"]), 4),
                              "rps": round(float(f["rps"]), 4), "acierto": round(float(f["accuracy"]), 3)}
                    if "ece_favorito" in f:
                        out[v]["ece"] = round(float(f["ece_favorito"]), 4)
            out["partidos_de_prueba"] = int(r["n"].max())
        except (OSError, KeyError, ValueError):
            pass
        try:
            tramos = json.loads((ROOT / "reports" / "confianza_tramos.json").read_text(encoding="utf-8"))
            def tramo(t: dict) -> str:
                if t["desde"] <= 0:
                    return f"menos de {t['hasta'] * 100:.0f} %"
                if t["hasta"] >= 1:
                    return f"{t['desde'] * 100:.0f} % o más"
                return f"entre {t['desde'] * 100:.0f} y {t['hasta'] * 100:.0f} %"
            out["confianza"] = [{"tramo": tramo(t), "partidos": t["partidos"],
                                 "acierto": round(t["acierto"], 3)} for t in tramos]
        except (OSError, ValueError, KeyError):
            pass
        return out

    def _q_metricas(self, args: dict, analisis: dict | None) -> dict:
        clave = args.get("metrica") or "todas"
        clave = ALIAS_METRICA.get(str(clave).lower().replace("_", " "), clave)
        res = self._resultados_proyecto()
        if clave in GLOSARIO:
            out = {"metrica": clave, **GLOSARIO[clave]}
            if clave in ("log_loss", "brier", "rps", "ece", "acierto", "calibracion") and res:
                k = "ece" if clave == "calibracion" else clave
                out["en_este_proyecto"] = {quien: v.get(k) for quien, v in res.items()
                                           if isinstance(v, dict) and v.get(k) is not None}
                out["partidos_de_prueba"] = res.get("partidos_de_prueba")
            if clave == "confianza" and res.get("confianza"):
                out["en_este_proyecto"] = res["confianza"]
            return out
        return {"metrica": "todas",
                "resumen": {k: v["nombre"] for k, v in GLOSARIO.items()},
                "en_este_proyecto": {k: v for k, v in res.items() if k.startswith(("modelo", "casas"))},
                "partidos_de_prueba": res.get("partidos_de_prueba")}

    def _fiabilidad_mercados(self) -> dict:
        """Brier del modelo frente a "no saber nada" (la frecuencia de siempre), de reports/."""
        out: dict = {}
        try:
            g = json.loads((ROOT / "reports" / "mercados_goles.json").read_text(encoding="utf-8"))
            out["mas_de_2_5"] = {"modelo": round(g["over25_brier"], 4), "sin_modelo": round(g["over25_brier_base"], 4)}
            out["ambos_marcan"] = {"modelo": round(g["btts_brier"], 4), "sin_modelo": round(g["btts_brier_base"], 4)}
        except (OSError, ValueError, KeyError):
            pass
        try:
            det = json.loads((ROOT / "reports" / "detalles.json").read_text(encoding="utf-8"))["corners"]
            vals = [c for c in det.values() if c]
            out["corners_mas_de_9_5"] = {
                "modelo": round(float(np.mean([c["brier_over95"] for c in vals])), 4),
                "sin_modelo": round(float(np.mean([c["brier_over95_baseline"] for c in vals])), 4)}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        for v in out.values():
            mejora = 1 - v["modelo"] / v["sin_modelo"]
            v["mejora"] = round(mejora, 3)
            v["lectura"] = ("el modelo aporta algo" if mejora >= 0.02 else
                            "el modelo apenas mejora a no saber nada" if mejora > 0 else "el modelo no aporta")
        return out

    def _q_mercados(self, args: dict, analisis: dict | None) -> dict:
        x, err = self._analisis_para(args, analisis)
        if err:
            return err
        p = x["partido"]
        local, visita = p["local"]["nombre"], p["visitante"]["nombre"]
        pr = x["probabilidades"]
        fav_k = max(("local", "empate", "visitante"), key=lambda k: pr[k])
        nombres = {"local": local, "empate": "Empate", "visitante": visita}
        mapa = np.asarray(x["mapa_marcadores"], float)
        total = np.add.outer(np.arange(len(mapa)), np.arange(len(mapa)))
        # Las casillas con 3 goles o menos están todas en el mapa (0 a 5 goles), así que esto es exacto
        menos = {k: float(mapa[total <= k].sum()) for k in (1, 2, 3)}
        goles = {"goles_esperados_total": round(x["goles_esperados"]["local"] + x["goles_esperados"]["visitante"], 2),
                 "mas_de_1_5": round(1 - menos[1], 4), "mas_de_2_5": x["mercados"]["mas_de_2_5_goles"],
                 "mas_de_3_5": round(1 - menos[3], 4), "ambos_marcan": x["mercados"]["ambos_marcan"]}
        goles.update({"menos_de_1_5": round(menos[1], 4), "menos_de_2_5": round(1 - goles["mas_de_2_5"], 4),
                      "menos_de_3_5": round(menos[3], 4), "no_ambos_marcan": round(1 - goles["ambos_marcan"], 4),
                      "lineas": [1.5, 2.5, 3.5]})
        out = {"partido": f"{local} - {visita}", "local": local, "visitante": visita,
               "ganador": {"mas_probable": nombres[fav_k], "probabilidad": pr[fav_k],
                           "probabilidad_local": pr["local"], "probabilidad_empate": pr["empate"],
                           "probabilidad_visitante": pr["visitante"],
                           "local_o_empate": round(pr["local"] + pr["empate"], 4),
                           "visitante_o_empate": round(pr["visitante"] + pr["empate"], 4)},
               "goles": goles, "marcador_mas_probable": x["marcador_mas_probable"]["marcador"]}
        if x.get("confianza"):
            out["confianza"] = {k: x["confianza"].get(k) for k in ("nivel", "acierto_historico", "partidos_historicos")}
        c = x.get("corners")
        if c:
            out["corners"] = {"esperados_total": c["esperados_total"], "mas_de_9_5": c["mas_de_9_5"],
                              "menos_de_9_5": round(1 - c["mas_de_9_5"], 4), "mas_de_10_5": c["mas_de_10_5"],
                              "lineas": [9.5, 10.5]}
        else:
            out["corners"] = None
            out["sin_corners"] = "Esta competición no tiene datos de córners en la fuente."
        out["fiabilidad"] = self._fiabilidad_mercados()
        out["advertencia"] = ("Son las probabilidades del modelo, no una apuesta armada: ningún resultado es "
                              "seguro y las casas de apuestas predicen mejor que este modelo. Apostar es solo "
                              "para mayores de 18 años.")
        return out

    def _q_cuota_justa(self, args: dict, analisis: dict | None) -> dict:
        x, err = self._analisis_para(args, analisis)
        if err:
            return err
        p = x["partido"]
        prob, rango = x["probabilidades"], x.get("rango_90") or {}
        filas = []
        for k, quien in (("local", p["local"]["nombre"]), ("empate", "Empate"), ("visitante", p["visitante"]["nombre"])):
            fila = {"resultado": quien, "probabilidad": prob[k], "cuota_justa": round(1 / max(prob[k], 1e-6), 2)}
            if rango.get(k):
                bajo = max(float(rango[k][0]), 1e-6)
                fila["probabilidad_pesimista"] = round(bajo, 4)
                fila["cuota_prudente"] = round(1 / bajo, 2)
            if x.get("cuotas_usadas"):
                fila["probabilidad_casas"] = x["cuotas_usadas"][k]
            filas.append(fila)
        res = self._resultados_proyecto()
        out = {"partido": f"{p['local']['nombre']} - {p['visitante']['nombre']}", "cuotas": filas,
               "como_se_calcula": "La cuota justa es 1 dividido por la probabilidad del modelo. La prudente usa la "
                                  "probabilidad más baja del rango del 90 %, así que pide más margen. Una cuota de casa por debajo de la cuota "
                                  "justa paga menos de lo que vale ese resultado según el modelo.",
               "advertencia": "Es un cálculo para comparar el modelo con el mercado, no una recomendación de "
                              "apostar. Apostar es solo para mayores de 18 años."}
        if res.get("modelo_sin_cuotas") and res.get("casas_de_apuestas_apertura"):
            out["modelo_contra_casas"] = {
                "log_loss_modelo_sin_cuotas": res["modelo_sin_cuotas"]["log_loss"],
                "log_loss_casas_apertura": res["casas_de_apuestas_apertura"]["log_loss"],
                "lectura": "En los partidos de prueba las casas de apuestas predicen mejor que el modelo sin "
                           "cuotas, así que una diferencia con su cuota es más probable que sea error del modelo "
                           "que una oportunidad."}
        return out

    def _q_ultimo_analisis(self, args: dict, analisis: dict | None) -> dict:
        x, err = self._analisis_para(args, analisis)
        if err:
            return err
        p = x["partido"]
        out = {
            "partido": f"{p['local']['nombre']} - {p['visitante']['nombre']}", "fecha": p["fecha"],
            "competicion": p["competicion_nombre"], "local": p["local"]["nombre"],
            "visitante": p["visitante"]["nombre"],
            "probabilidad_local": x["probabilidades"]["local"], "probabilidad_empate": x["probabilidades"]["empate"],
            "probabilidad_visitante": x["probabilidades"]["visitante"],
            "goles_esperados_local": x["goles_esperados"]["local"],
            "goles_esperados_visitante": x["goles_esperados"]["visitante"],
            "marcador_mas_probable": x["marcador_mas_probable"]["marcador"],
            "probabilidad_marcador": x["marcador_mas_probable"]["probabilidad"],
        }
        if x.get("resultado_real"):
            r = x["resultado_real"]
            out["resultado_real"] = f"{r['goles_local']}-{r['goles_visitante']}"
        return out

    def _q_factores(self, args: dict, analisis: dict | None) -> dict:
        x, err = self._analisis_para(args, analisis)
        if err:
            return err
        p = x["partido"]
        con = [f for f in x.get("factores", []) if not f.get("sin_datos")]
        con.sort(key=lambda f: -abs(f["impacto_local"] - f["impacto_visitante"]))
        return {
            "partido": f"{p['local']['nombre']} - {p['visitante']['nombre']}",
            "local": p["local"]["nombre"], "visitante": p["visitante"]["nombre"],
            "probabilidad_local": x["probabilidades"]["local"], "probabilidad_empate": x["probabilidades"]["empate"],
            "probabilidad_visitante": x["probabilidades"]["visitante"],
            "factores_principales": [
                {"factor": f["factor"], "que_mide": f["descripcion"],
                 "puntos_para_el_local": f["impacto_local"], "puntos_para_el_visitante": f["impacto_visitante"],
                 "favorece_a": p["local"]["nombre"] if f["impacto_local"] > f["impacto_visitante"]
                 else p["visitante"]["nombre"]}
                for f in con[:4]],
            "nota": "Cada impacto compara con un partido típico en ese aspecto; los factores se pisan entre sí y "
                    "no suman la probabilidad final.",
        }

    # ------------------------------------------------------------ elegir consulta
    def elegir_por_reglas(self, pregunta: str, analisis: dict | None = None) -> tuple[str | None, dict]:
        q = " " + re.sub(r"[¿?¡!.,;:]", " ", _sin_tildes(pregunta)) + " "
        q = re.sub(r"\s+", " ", q)
        ids = self.equipos_en(pregunta)
        args: dict = {}
        if re.search(r"\b(de|como) local\b|\ben casa\b", q):
            args["condicion"] = "local"
        elif re.search(r"\b(de|como) visitante\b|\bfuera de casa\b|\ba domicilio\b|\bde visita\b", q):
            args["condicion"] = "visitante"
        if re.search(r"\b10\b|\bdiez\b", q):
            args["partidos"] = 10

        # "el local" / "el visitante" del análisis en pantalla
        if analisis and not ids:
            if re.search(r"\b(el|al|del) local\b", q):
                ids = [analisis["partido"]["local"]["id"]]
            elif re.search(r"\b(el|al|del) visitante\b", q):
                ids = [analisis["partido"]["visitante"]["id"]]

        consulta = None
        for nombre, claves in PALABRAS.items():
            if any(c in q for c in claves):
                consulta = nombre
                break
        # "¿cuántos córners habrá?" con un análisis en pantalla y sin equipo: el partido, no la temporada
        if consulta == "temporada" and analisis and not ids and "corner" in q \
                and not re.search(r"promedi|temporada|por partido|media\b", q):
            consulta = "mercados"
        if consulta == "mercados" and "cuota" in q:
            consulta = "cuota_justa"
        if consulta == "metricas":
            args["metrica"] = next((v for k, v in ALIAS_METRICA.items()
                                    if re.search(rf"\b{re.escape(k)}", q)), "todas")  # "elo" no en "modelo"
            # "explícame por qué gana el local" habla del análisis, no de una métrica
            if args["metrica"] == "todas" and re.search(r"\bpor que\b|\bporque\b", q):
                consulta = "factores"
                args.pop("metrica")
        if consulta is None:
            if len(ids) >= 2:
                consulta = "historial"
            elif len(ids) == 1:
                consulta = "forma"
            elif analisis:
                consulta = "factores"
        if consulta == "historial" and len(ids) < 2:
            if len(ids) == 1 and analisis:
                otros = [analisis["partido"][k]["id"] for k in ("local", "visitante")
                         if analisis["partido"][k]["id"] != ids[0]]
                ids = ids + otros[:1]
            if len(ids) < 2:
                consulta = "forma" if ids else None
        if consulta in ("factores", "ultimo_analisis") and analisis and len(ids) == 1:
            ids = []  # "¿por qué le da más opciones al Madrid?" habla del análisis en pantalla
        if ids:
            args["equipo"] = ids[0]
        if len(ids) > 1:
            args["rival"] = ids[1]
        if consulta in ("forma", "temporada", "goleadores", "clasificacion") and "equipo" not in args and analisis:
            args["equipo"] = analisis["partido"]["local"]["id"]
        return consulta, args

    def elegir_con_ia(self, pregunta: str, analisis: dict | None) -> tuple[str | None, dict]:
        catalogo = "\n".join(f"- {k}: {v['descripcion']}; {json.dumps(v['argumentos'], ensure_ascii=False)}"
                             for k, v in CONSULTAS.items())
        contexto = "ninguno"
        if analisis:
            p = analisis["partido"]
            contexto = f"{p['local']['nombre']} (local) contra {p['visitante']['nombre']} (visitante), {p['fecha']}"
        r = self.proveedor.json(pregunta, sistema=PROMPT_ELEGIR.format(catalogo=catalogo, contexto=contexto))
        consulta = r.get("consulta")
        if consulta not in CONSULTAS:
            return None, {}
        args = {k: r.get(k) for k in ("equipo", "rival", "condicion", "partidos", "metrica")
                if r.get(k) not in (None, "")}
        if args.get("condicion") not in (None, "todos", "local", "visitante"):
            args.pop("condicion")
        return consulta, args

    # ------------------------------------------------------------ respuesta
    def responder(self, pregunta: str, analisis: dict | None = None) -> dict:
        pregunta = (pregunta or "").strip()
        if not pregunta:
            return self._salida(AYUDA, None, {}, {}, "reglas", [])
        avisos: list[str] = []
        metodo = "reglas"
        consulta, args = None, {}
        if self.proveedor is not None:
            try:
                consulta, args = self.elegir_con_ia(pregunta, analisis)
                metodo = self.proveedor.nombre
            except LLMError as e:
                avisos.append(f"{e} Respondí con la búsqueda por palabras clave.")
        if consulta is None:
            consulta, args = self.elegir_por_reglas(pregunta, analisis)
        if consulta is None:
            return self._salida("No sé responder eso con los datos que tengo. " + AYUDA, None, args, {}, metodo,
                                avisos)

        datos = self.ejecutar(consulta, args, analisis)
        respuesta = redactar(consulta, datos)
        # Si falta información, la plantilla ya lo dice claro: no se le da a la IA la ocasión de rellenar.
        if self.proveedor is not None and metodo != "reglas" and "sin_datos" not in datos:
            try:
                texto = self.proveedor.texto(PROMPT_REDACTAR.format(
                    pregunta=pregunta, datos=json.dumps(datos, ensure_ascii=False, default=str)))
                if cifras_respaldadas(texto, datos, pregunta):
                    respuesta = texto
                else:
                    avisos.append("La respuesta de la IA traía una cifra que no está en los datos: "
                                  "se muestra la respuesta directa.")
            except LLMError as e:
                avisos.append(str(e))
        return self._salida(respuesta, consulta, args, datos, metodo, avisos)

    def _salida(self, respuesta: str, consulta: str | None, args: dict, datos: dict, metodo: str,
                avisos: list[str]) -> dict:
        args_legibles = {k: (self._nombre(v) if k in ("equipo", "rival") and isinstance(v, int) else v)
                         for k, v in args.items()}
        return {"respuesta": respuesta, "consulta": consulta, "argumentos": args_legibles, "datos": datos,
                "metodo": metodo, "avisos": avisos}


# ---------------------------------------------------------------- tabla
def tabla_liga(m: pd.DataFrame) -> pd.DataFrame:
    """Tabla de posiciones (3 puntos por victoria) indexada por id de equipo."""
    filas = []
    for r in m.itertuples():
        hg, ag = int(r.home_goals), int(r.away_goals)
        filas.append((r.home_team_id, 3 if hg > ag else int(hg == ag), hg, ag))
        filas.append((r.away_team_id, 3 if ag > hg else int(hg == ag), ag, hg))
    df = pd.DataFrame(filas, columns=["equipo", "pts", "gf", "gc"])
    t = df.groupby("equipo").agg(pj=("pts", "size"), pts=("pts", "sum"), gf=("gf", "sum"), gc=("gc", "sum"))
    t["dg"] = t["gf"] - t["gc"]
    t = t.sort_values(["pts", "dg", "gf"], ascending=False)
    t["pos"] = np.arange(1, len(t) + 1)
    t.index = t.index.astype(int)
    return t


# ---------------------------------------------------------------- plantillas
_COND = {"local": " de local", "visitante": " de visitante", "todos": ""}
_RES = {"G": "ganó", "E": "empató", "P": "perdió"}


def redactar(consulta: str, d: dict) -> str:
    """Respuesta directa con los datos, sin IA."""
    if "sin_datos" in d and len(d) <= 4 and consulta not in ("temporada",):
        return d["sin_datos"]
    if consulta == "forma":
        detalle = "; ".join(f"{_RES[p['resultado']]} {p['marcador']} {'contra' if p['condicion'] != 'V' else 'en casa de'} "
                            f"{p['rival']} ({p['fecha']})" for p in d["partidos_detalle"])
        return (f"En sus últimos {d['partidos']} partidos{_COND[d['condicion']]}, {d['equipo']} ganó {d['victorias']}, "
                f"empató {d['empates']} y perdió {d['derrotas']} ({_n(d['puntos_por_partido'], 2)} puntos por partido). "
                f"Marcó {_n(d['goles_a_favor_por_partido'])} goles y recibió {_n(d['goles_en_contra_por_partido'])} "
                f"por partido. Detalle: {detalle}.")
    if consulta == "temporada":
        if "partidos" not in d:
            return d["sin_datos"]
        txt = (f"En {d['liga']} {d['temporada']}{_COND[d['condicion']]}, {d['equipo']} jugó {d['partidos']} partidos: "
               f"{_plural(d['victorias'], 'victoria', 'victorias')}, {_plural(d['empates'], 'empate', 'empates')} y "
               f"{_plural(d['derrotas'], 'derrota', 'derrotas')} "
               f"({_n(d['puntos_por_partido'], 2)} puntos por partido). Promedia {_n(d['goles_a_favor_por_partido'])} "
               f"goles a favor y {_n(d['goles_en_contra_por_partido'])} en contra")
        if d.get("corners_a_favor_por_partido") is not None:
            txt += (f", y {_n(d['corners_a_favor_por_partido'])} córners a favor y "
                    f"{_n(d['corners_en_contra_por_partido'])} en contra por partido")
        txt += f". Último partido contado: {d['ultimo_partido']}."
        if d.get("sin_datos"):
            txt += " " + d["sin_datos"]
        return txt
    if consulta == "goleadores":
        lista = ", ".join(f"{g['jugador']} ({g['goles']})" for g in d["goleadores"])
        return f"Goleadores de {d['equipo']} en {d['temporada']}: {lista}."
    if consulta == "historial":
        a, b = d["equipo"], d["rival"]
        detalle = "; ".join(f"{p['local']} {p['marcador']} {p['visitante']} ({p['fecha']})"
                            for p in d["partidos_detalle"][:5])
        return (f"En los últimos {d['partidos']} partidos entre {a} y {b}: {a} ganó {d[f'victorias_{a}']}, "
                f"hubo {_plural(d['empates'], 'empate', 'empates')} y {b} ganó {d[f'victorias_{b}']}. Los más recientes: {detalle}.")
    if consulta == "clasificacion":
        if "posicion" not in d:
            return d["sin_datos"]
        txt = (f"{d['equipo']} va {d['posicion']}.º de {d['equipos_en_la_tabla']} en {d['liga']} {d['temporada']}, "
               f"con {d['puntos']} puntos en {d['partidos_jugados']} partidos "
               f"(diferencia de goles {d['diferencia_de_goles']:+d}).")
        if d["posicion"] != 1:
            txt += f" El líder es {d['lider']} con {d['puntos_del_lider']} puntos."
        return txt + " " + d["nota"]
    if consulta == "metricas":
        def linea(clave: str, g: dict) -> str:
            return f"{g['nombre']}: {g['que_es']} {g['como_leerla']}"
        if d["metrica"] == "todas":
            principales = [GLOSARIO[k] for k in ("log_loss", "brier", "ece", "acierto")]
            txt = ("Para medir el modelo se usan sobre todo cuatro métricas. " +
                   " ".join(f"{g['nombre']}: {g['que_es'].split('. ')[0].rstrip('.')}." for g in principales))
            m, c = d["en_este_proyecto"].get("modelo_sin_cuotas"), d["en_este_proyecto"].get("casas_de_apuestas_apertura")
            if m and c:
                txt += (f" En {d['partidos_de_prueba']:,} partidos de prueba".replace(",", ".") +
                        f", el modelo sin cuotas tiene Log-Loss {_n(m['log_loss'], 4)} y acierto {_pct(m['acierto'])}; "
                        f"las casas de apuestas, {_n(c['log_loss'], 4)} y {_pct(c['acierto'])}.")
            otros = ", ".join(v for k, v in d["resumen"].items() if k not in ("log_loss", "brier", "ece", "acierto"))
            return txt + f" También puedo explicarte: {otros}. Pregúntame por una en concreto."
        txt = f"{linea(d['metrica'], d)} {d['por_que_importa']}"
        e = d.get("en_este_proyecto")
        if isinstance(e, dict) and e:
            nombres = {"modelo_sin_cuotas": "modelo sin cuotas", "modelo_con_cuotas": "modelo con cuotas",
                       "casas_de_apuestas_apertura": "casas de apuestas al abrir",
                       "casas_de_apuestas_cierre": "casas de apuestas al cierre",
                       "siempre_lo_mismo": "predecir siempre lo mismo"}
            fmt = (lambda v: _pct(v)) if d["metrica"] == "acierto" else (lambda v: _n(v, 4))
            txt += " En este proyecto: " + "; ".join(f"{nombres.get(k, k)} {fmt(v)}" for k, v in e.items()) + "."
        elif isinstance(e, list) and e:
            txt += " En los partidos de prueba, " + "; ".join(
                f"cuando el favorito tiene {t['tramo']}, ganó {_pct(t['acierto'])} de "
                + f"{t['partidos']:,}".replace(",", ".")
                for t in e) + "."
        return txt
    if consulta == "mercados":
        g, w = d["goles"], d["ganador"]

        def lado(prob: float, si: str, no: str) -> str:
            return f"{si} ({_pct(prob)})" if prob >= 0.5 else f"{no} ({_pct(1 - prob)})"

        txt = (f"Pronóstico del modelo para {d['partido']}. Ganador: lo más probable es "
               f"{'el empate' if w['mas_probable'] == 'Empate' else w['mas_probable']} ({_pct(w['probabilidad'])}); "
               f"{d['local']} o empate {_pct(w['local_o_empate'])}, {d['visitante']} o empate "
               f"{_pct(w['visitante_o_empate'])}.")
        if d.get("confianza") and d["confianza"].get("acierto_historico") is not None:
            txt += (f" Confianza {d['confianza']['nivel']}: con esa confianza el favorito ganó "
                    f"{_pct(d['confianza']['acierto_historico'])} de las veces en las pruebas.")
        txt += (f" Goles (se esperan {_n(g['goles_esperados_total'], 2)} en total): "
                f"{lado(g['mas_de_1_5'], 'más de 1,5', 'menos de 1,5')}, "
                f"{lado(g['mas_de_2_5'], 'más de 2,5', 'menos de 2,5')}, "
                f"{lado(g['mas_de_3_5'], 'más de 3,5', 'menos de 3,5')}. "
                f"Ambos marcan: {'sí' if g['ambos_marcan'] >= 0.5 else 'no'} "
                f"({_pct(max(g['ambos_marcan'], 1 - g['ambos_marcan']))}). "
                f"Marcador más probable: {d['marcador_mas_probable']}.")
        if d.get("corners"):
            c = d["corners"]
            txt += (f" Córners: se esperan {_n(c['esperados_total'])}; "
                    f"{lado(c['mas_de_9_5'], 'más de 9,5', 'menos de 9,5')}.")
        else:
            txt += " " + d["sin_corners"]
        f = d.get("fiabilidad", {})
        notas = {"mas_de_2_5": "más/menos de 2,5", "ambos_marcan": "ambos marcan", "corners_mas_de_9_5": "córners"}
        partes = [f"en {notas[k]} {f[k]['lectura']}" for k in notas if k in f]
        if partes:
            txt += " Qué tan fiable es, comparado con no saber nada: " + "; ".join(partes) + "."
        return txt + " " + d["advertencia"]
    if consulta == "cuota_justa":
        partes = []
        for f in d["cuotas"]:
            t = f"{f['resultado']}: {_pct(f['probabilidad'])}, cuota justa {_n(f['cuota_justa'], 2)}"
            if f.get("cuota_prudente"):
                t += f", cuota prudente {_n(f['cuota_prudente'], 2)}"
            if f.get("probabilidad_casas") is not None:
                t += f" (las casas le dan {_pct(f['probabilidad_casas'])})"
            partes.append(t)
        txt = f"Cuotas según el modelo para {d['partido']}. " + "; ".join(partes) + f". {d['como_se_calcula']}"
        if d.get("modelo_contra_casas"):
            mc = d["modelo_contra_casas"]
            txt += (f" Ojo: en las pruebas, el modelo sin cuotas tiene Log-Loss {_n(mc['log_loss_modelo_sin_cuotas'], 4)} "
                    f"y las casas {_n(mc['log_loss_casas_apertura'], 4)}. {mc['lectura']}")
        return txt + " " + d["advertencia"]
    if consulta == "ultimo_analisis":
        txt = (f"Para {d['partido']} ({d['competicion']}, {d['fecha']}) el modelo da {_pct(d['probabilidad_local'])} "
               f"a {d['local']}, {_pct(d['probabilidad_empate'])} al empate y {_pct(d['probabilidad_visitante'])} a "
               f"{d['visitante']}. Goles esperados: {_n(d['goles_esperados_local'], 2)} y "
               f"{_n(d['goles_esperados_visitante'], 2)}. El marcador más probable es {d['marcador_mas_probable']} "
               f"({_pct(d['probabilidad_marcador'])}).")
        if d.get("resultado_real"):
            txt += f" El partido ya se jugó y terminó {d['resultado_real']}."
        return txt
    if consulta == "factores":
        if not d["factores_principales"]:
            return "Este análisis no tiene factores con datos."
        def pts(x) -> str:
            t = _n(x)
            return f"{t} punto" if t in ("1", "-1") else f"{t} puntos"

        partes = [f"{f['factor']} ({pts(f['puntos_para_el_local'])} para {d['local']} y "
                  f"{_n(f['puntos_para_el_visitante'])} para {d['visitante']})" for f in d["factores_principales"]]
        return (f"En {d['partido']} el modelo da {_pct(d['probabilidad_local'])} al local, "
                f"{_pct(d['probabilidad_empate'])} al empate y {_pct(d['probabilidad_visitante'])} al visitante. "
                f"Lo que más movió la predicción: " + "; ".join(partes) + f". {d['nota']}")
    return d.get("sin_datos", AYUDA)


# ---------------------------------------------------------------- control de cifras
_NUM = re.compile(r"(?<![\w])[-+−]?\d+(?:[.,]\d+)?")


def _variantes(x: float) -> set[str]:
    out = set()
    for v in (x, x * 100) if abs(x) <= 1 else (x,):
        for d in (0, 1, 2, 3, 4):  # 4 decimales: Log-Loss 1,0113
            s = f"{abs(v):.{d}f}"
            out.add(s.rstrip("0").rstrip(".") if "." in s else s)
        out.add(str(int(abs(v))))  # 53,3 -> "53" al truncar
    return out


def _numeros_de(obj, acc: set[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        if not (isinstance(obj, float) and np.isnan(obj)):
            acc |= _variantes(float(obj))
    elif isinstance(obj, str):
        for t in _NUM.findall(obj):
            acc |= _variantes(float(t.replace(",", ".").lstrip("+−-")))
            acc.add(t.replace(",", ".").lstrip("+−-"))
        for t in re.findall(r"\d+", obj):
            acc.add(str(int(t)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numeros_de(k, acc)
            _numeros_de(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numeros_de(v, acc)


def cifras_respaldadas(texto: str, datos: dict, pregunta: str = "") -> bool:
    """True si cada número del texto está en los datos (o en la pregunta)."""
    permitidos: set[str] = {"1", "2", "3", "5", "10", "11", "90", "100"}  # "uno de 3 puntos", "1X2", "90 minutos"
    _numeros_de(datos, permitidos)
    _numeros_de(pregunta, permitidos)
    for t in _NUM.findall(texto):
        v = t.replace(",", ".").lstrip("+−-")
        limpio = v.rstrip("0").rstrip(".") if "." in v else v
        if v not in permitidos and limpio not in permitidos:
            return False
    return True
