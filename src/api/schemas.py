"""Formato de lo que recibe y devuelve la API (lo que se ve en /docs)."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, model_validator


class Cuotas(BaseModel):
    local: float = Field(gt=1, description="Cuota decimal de victoria local")
    empate: float = Field(gt=1)
    visitante: float = Field(gt=1)


class AnalisisPedido(BaseModel):
    competicion: str = Field(description="Código de la competición, por ejemplo E0, SP1 o UCL", examples=["E0"])
    equipo_local_id: int = Field(description="id que devuelve /equipos")
    equipo_visitante_id: int
    fecha: date
    hora: str | None = Field(None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="Hora local, HH:MM",
                             examples=["17:30"])
    estadio: str | None = None
    estadio_lat: float | None = Field(None, ge=-90, le=90)
    estadio_lon: float | None = Field(None, ge=-180, le=180)
    campo_neutral: bool = False
    cuotas: Cuotas | None = Field(None, description="Cuotas 1X2 si ya están publicadas")
    alineacion_local: list[str] | None = Field(None, max_length=11)
    alineacion_visitante: list[str] | None = Field(None, max_length=11)
    bajas_local: list[str] | None = Field(None, max_length=15)
    bajas_visitante: list[str] | None = Field(None, max_length=15)
    simulaciones: int = Field(10_000, ge=1_000, le=100_000)
    guardar: bool = Field(True, description="Guardar el análisis en la base de datos")

    @model_validator(mode="after")
    def _equipos_distintos(self):
        if self.equipo_local_id == self.equipo_visitante_id:
            raise ValueError("El equipo local y el visitante no pueden ser el mismo.")
        return self


class AlineacionPedido(BaseModel):
    equipo_local_id: int
    equipo_visitante_id: int
    fecha: date | None = None
    local: list[str] = Field(default_factory=list, max_length=11)
    visitante: list[str] = Field(default_factory=list, max_length=11)


class Competicion(BaseModel):
    codigo: str
    nombre: str = Field(description="Nombre en español")
    nombre_en: str | None = Field(None, description="Nombre original (inglés)")
    pais: str | None = Field(None, description="País en español")
    pais_en: str | None = None
    nivel: int
    temporada_vigente: str
    partidos_jugados_temporada: int
    ultimo_partido: str | None
    tiene_corners: bool
    tiene_cuotas: bool


class Equipo(BaseModel):
    id: int
    nombre: str = Field(description="Nombre en español")
    nombre_en: str | None = Field(None, description="Nombre original en inglés, si es distinto")
    pais: str = Field(description="País en español")
    pais_en: str | None = None
    otros_nombres: list[str]
    coincidencia: int | None = Field(None, description="0-100, solo si se buscó un nombre")


class Equipos(BaseModel):
    competicion: str
    temporada: str
    aviso: str | None
    equipos: list[Equipo]


class Jugador(BaseModel):
    id: int
    nombre: str
    posicion: str | None
    minutos: int
    goles: int


class Plantilla(BaseModel):
    equipo_id: int
    temporada: str | None
    aviso: str | None
    jugadores: list[Jugador]


class JugadorLeido(BaseModel):
    escrito: str
    jugador: str | None
    jugador_id: int | None
    coincidencia: int | None
    dudoso: bool


class AlineacionEquipo(BaseModel):
    equipo_id: int
    plantilla_disponible: bool
    temporada_plantilla: str | None
    aviso: str | None
    jugadores: list[JugadorLeido]


class Alineacion(BaseModel):
    local: AlineacionEquipo
    visitante: AlineacionEquipo


class Salud(BaseModel):
    estado: str
    partidos: int
    historia_desde: str | None = Field(None, description="Si no es None, solo se cargaron partidos desde esa fecha (Render)")
    ultimo_partido: str | None
    equipos: int
    competiciones: int
    jugadores: int
    modelos_listos: bool
    hoy: str
    ia: "EstadoIA | None" = None
    lector_capturas_local: bool = False


class EstadoIA(BaseModel):
    disponible: bool
    proveedor: str | None
    motivo: str | None = Field(None, description="Por qué no hay IA, si no la hay")


# ---------------------------------------------------------------- respuesta de /analizar
class EquipoCorto(BaseModel):
    id: int
    nombre: str


class Partido(BaseModel):
    competicion: str
    competicion_nombre: str
    temporada: str
    local: EquipoCorto
    visitante: EquipoCorto
    fecha: str
    hora: str | None
    estadio: str | None
    campo_neutral: bool


class Tres(BaseModel):
    local: float
    empate: float
    visitante: float


class Rango(BaseModel):
    local: list[float]
    empate: list[float]
    visitante: list[float]


class Goles(BaseModel):
    local: float
    visitante: float


class Marcador(BaseModel):
    marcador: str
    probabilidad: float


class Mercados(BaseModel):
    mas_de_2_5_goles: float
    ambos_marcan: float


class Corners(BaseModel):
    esperados_local: float
    esperados_visitante: float
    esperados_total: float
    mas_de_9_5: float
    mas_de_10_5: float


class Simulacion(BaseModel):
    partidos_simulados: int
    confianza: str = Field(description="alta, media o baja")
    probabilidad_sorpresa: float = Field(description="Probabilidad de que gane el que no es favorito")
    goles_totales_90: list[int]
    marcadores_frecuentes: list[Marcador]


class Factor(BaseModel):
    factor: str
    descripcion: str
    impacto_local: float = Field(description="Puntos porcentuales que suma o resta a la victoria local")
    impacto_empate: float
    impacto_visitante: float
    sin_datos: bool


class ValorContexto(BaseModel):
    nombre: str
    local: float | None
    visitante: float | None


class Contexto(BaseModel):
    equipos: list[ValorContexto]
    hora_local: float | None
    campo_neutral: bool
    distancia_viaje_km: float | None
    partidos_previos_entre_ellos: float | None


class PartidoJugado(BaseModel):
    fecha: str
    competicion: str
    condicion: str = Field(description="L (local), V (visitante) o N (neutral)")
    rival: str
    goles_a_favor: int
    goles_en_contra: int
    resultado: str = Field(description="G, E o P")


class Resumen(BaseModel):
    partidos: int
    puntos_por_partido: float | None
    goles_a_favor: float | None
    goles_en_contra: float | None
    corners_a_favor: float | None
    corners_en_contra: float | None
    victorias: int
    empates: int
    derrotas: int


class EstadisticasEquipo(BaseModel):
    ultimos_partidos: list[PartidoJugado]
    ultimos_10: Resumen
    temporada: Resumen
    temporada_en_esta_condicion: Resumen
    ultimos_10_en_esta_condicion: Resumen


class PartidoH2H(BaseModel):
    fecha: str
    competicion: str
    local: str | None
    visitante: str | None
    goles_local: int
    goles_visitante: int


class HistorialDirecto(BaseModel):
    partidos: list[PartidoH2H]
    victorias_equipo_local: int
    empates: int
    victorias_equipo_visitante: int


class Estadisticas(BaseModel):
    local: EstadisticasEquipo
    visitante: EstadisticasEquipo
    historial_directo: HistorialDirecto


class Goleador(BaseModel):
    jugador: str
    posicion: str | None
    goles_esperados: float
    probabilidad_marcar: float


class Goleadores(BaseModel):
    local: list[Goleador] | None
    visitante: list[Goleador] | None


class ResultadoReal(BaseModel):
    goles_local: int
    goles_visitante: int


class Porcentajes(BaseModel):
    local: int
    empate: int
    visitante: int


class Confianza(BaseModel):
    nivel: str = Field(description="alta (favorito ≥ 60 %), media (45-60 %) o baja (< 45 %)")
    prob_favorito: float
    definicion: str
    acierto_historico: float | None = Field(
        None, description="Cuántas veces acertó el favorito con esta confianza en las temporadas de prueba")
    partidos_historicos: int | None = None


class Analisis(BaseModel):
    analisis_id: int | None
    partido: Partido
    modelo: str = Field(description="ensamble_sin_cuotas o ensamble_con_cuotas")
    probabilidades: Tres
    porcentajes: Porcentajes | None = Field(None, description="El 1X2 en enteros que suman exactamente 100")
    confianza: Confianza | None = None
    rango_90: Rango = Field(description="Intervalo del 90 % según la incertidumbre del modelo")
    goles_esperados: Goles
    marcador_mas_probable: Marcador
    mapa_marcadores: list[list[float]] = Field(description="Probabilidad de cada marcador, 0 a 5 goles; fila = local")
    mercados: Mercados
    corners: Corners | None
    simulacion: Simulacion
    factores: list[Factor]
    contexto: Contexto
    estadisticas: Estadisticas
    goleadores: Goleadores
    alineaciones: dict[str, AlineacionEquipo] | None
    cuotas_usadas: Tres | None = Field(description="Probabilidades de las cuotas sin el margen de la casa")
    resultado_real: ResultadoReal | None = Field(description="Solo si el partido ya se jugó")
    avisos: list[str]
    modelos_entrenados_hasta: str
    version_modelo: str | None = Field(None, description="Fecha, commit y huella de datos del modelo usado")
    pedido: dict | None = Field(None, description="Lo que se pidió, para repetir el análisis")
    creado: str | None = None


class EquipoCorto(BaseModel):
    id: int
    nombre: str


class AnalisisGuardado(BaseModel):
    analisis_id: int
    creado: str | None
    competicion: str
    competicion_nombre: str | None
    local: EquipoCorto
    visitante: EquipoCorto
    fecha: date
    hora: str | None
    ya_jugado: bool
    con_alineacion: bool
    porcentajes: Porcentajes
    pedido: dict = Field(description="El pedido original: se puede mandar otra vez a /analizar")


# ------------------------------------------------------------------ Fase 6
class CapturaPedido(BaseModel):
    equipo_local_id: int
    equipo_visitante_id: int
    fecha: date | None = None
    imagen_base64: str = Field(min_length=10, description="La captura en base64 (PNG, JPG o WEBP, hasta 8 MB)")
    tipo: str = Field("image/png", pattern=r"^image/(png|jpeg|jpg|webp)$")


class CapturaLeida(BaseModel):
    metodo: str = Field(description="gemini u ocr")
    avisos: list[str]
    alineacion: Alineacion


class ChatPedido(BaseModel):
    pregunta: str = Field(min_length=1, max_length=500)
    analisis_id: int | None = Field(None, description="Análisis que se está mirando (para «¿por qué...?»)")


class ChatRespuesta(BaseModel):
    respuesta: str
    consulta: str | None = Field(description="Consulta a la base que se usó")
    argumentos: dict
    datos: dict = Field(description="Los datos exactos de los que sale la respuesta")
    metodo: str = Field(description="gemini o reglas (palabras clave)")
    avisos: list[str]
