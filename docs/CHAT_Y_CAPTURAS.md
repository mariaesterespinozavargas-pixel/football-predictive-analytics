# Chat y lectura de capturas

Dos ayudas que usan un modelo de lenguaje: leer la alineación desde una
captura de pantalla y responder preguntas sobre los datos. Las dos
funcionan también sin IA, con menos comodidad.

| | Con `GEMINI_API_KEY` | Sin clave |
|---|---|---|
| Captura | Gemini mira la imagen y devuelve los once de cada equipo | EasyOCR lee los textos en la PC y se reparten por su posición |
| Chat | Gemini entiende la pregunta y redacta la respuesta | Palabras clave + respuestas armadas con plantillas |
| Números | Siempre salen de la base | Siempre salen de la base |

## Configurar la clave de Gemini

La clave se crea gratis en Google AI Studio (<https://aistudio.google.com>)
con una cuenta de adulto. Nunca se guarda en el código ni en el repo:
vive en una variable de entorno.

En Windows (PowerShell), una sola vez:

```powershell
setx GEMINI_API_KEY "la-clave"
```

Después hay que cerrar y volver a abrir la terminal. Para comprobar que
quedó bien: `streamlit run frontend/app.py`, analizar un partido y abrir
la pestaña Chat. Si arriba ya no dice "Falta la clave de Gemini", está
lista. También se ve en `GET /salud`, en el campo `ia`.

En Render se agrega en el panel del servicio, en *Environment*, con el
mismo nombre.

Variables opcionales:

| Variable | Para qué | Por defecto |
|---|---|---|
| `GEMINI_MODEL` | Cambiar de modelo si Google retira el actual | `gemini-3.5-flash-lite` |
| `LLM_PROVIDER` | `ninguno` apaga la IA aunque haya clave | `gemini` |

La capa gratuita tiene un límite de consultas por minuto y por día. Si se
acaba, la app lo dice y sigue con el respaldo (OCR o palabras clave).

## Lectura de la captura

Código: `src/lineup_ocr.py`. Ruta: `POST /alineacion/captura`.

![Lectura de una captura](img/interfaz_captura.png)

1. La imagen se revisa (que abra y pese menos de 8 MB).
2. **Con Gemini:** se le pasa la imagen y los nombres de los dos equipos, y
   se le pide solo los titulares, escritos tal como se ven, sin completar
   los que no se leen. Si en la imagen los equipos están al revés (por
   ejemplo, se eligió el partido de vuelta), se corrige comparando los
   nombres de equipo que leyó.
3. **Sin Gemini, o si falla:** EasyOCR lee cada texto con su posición.
   - Los encabezados con el nombre de cada equipo dicen de qué lado está
     cada uno. Si no aparecen, se supone el local a la izquierda (captura
     ancha) o arriba (captura alta).
   - Todo lo que está debajo de "Suplentes" o "Entrenador" se descarta.
   - Se quitan dorsales, formaciones ("4-3-3") y palabras como
     "Titulares". Si el OCR juntó dos jugadores vecinos
     ("Gravenberch 10 Mac Allister"), se separan por el dorsal del medio.
   - Si hay plantillas en la base, cada nombre se compara con las dos con
     rapidfuzz. El parecido decide el equipo y elimina lo que no es un
     jugador.
   - Si aparece el nombre de otros equipos y no el de los elegidos, se
     avisa que la captura parece de otro partido.
4. Los nombres pasan por el mismo emparejamiento que `/alineacion`: cada
   uno se busca en la plantilla y se marca como dudoso si el parecido es
   menor a 90 o si dos nombres apuntan al mismo jugador.
5. La interfaz rellena los cuadros de titulares y muestra una tabla de
   revisión (⚠ = dudoso). Se corrige a mano antes de analizar.

EasyOCR no está en `requirements.txt` porque pesa mucho (usa PyTorch) y
no cabe en el plan gratis de Render. En la PC se instala aparte:

```bash
pip install -r requirements-ocr.txt
```

La primera lectura descarga sus modelos (unos 100 MB) y tarda más.
Después, una captura tarda entre 5 y 15 segundos en una PC sin tarjeta
gráfica.

Prueba con EasyOCR de verdad: `tests/test_lineup_ocr.py` dibuja una
captura con 9 titulares y un suplente, y comprueba que se lean los 9 en
el equipo correcto y que el suplente quede fuera. Con una captura más
apretada (22 nombres en una cancha, ver la imagen de arriba) se leyeron
21 de 22: el que falló estaba encimado con otro nombre.

Límites:

- El OCR falla con apellidos muy cortos, letras sobre fondos con mucho
  dibujo o capturas muy chicas. Por eso siempre hay revisión.
- Mientras no se descarguen los datos de jugadores de FBref, no hay
  plantillas: los nombres se reparten solo por posición y no se pueden
  comprobar. La app lo dice.
- La alineación cambia los goleadores, no el 1X2 (los modelos se
  entrenaron sin alineaciones).

## Chat

Código: `src/chatbot.py`. Ruta: `POST /chat`.

![Chat](img/interfaz_chat.png)

El modelo de lenguaje no responde con lo que "sabe". Tiene dos tareas
acotadas:

1. **Elegir una consulta** de esta lista y sus argumentos:

   | Consulta | Responde |
   |---|---|
   | `forma` | Últimos 5 o 10 partidos de un equipo (todos, de local o de visitante) |
   | `temporada` | Promedios en su liga esta temporada: puntos, goles y córners |
   | `goleadores` | Los que más goles llevan (cuando haya datos de FBref) |
   | `historial` | Últimos partidos entre dos equipos |
   | `clasificacion` | Puesto, puntos y diferencia de goles en la tabla |
   | `ultimo_analisis` | La predicción del análisis en pantalla o del último guardado |
   | `factores` | Qué factores movieron más esa predicción |
   | `metricas` | Qué significa una métrica (Log-Loss, Brier, RPS, ECE, calibración, acierto, confianza...) y cuánto da en este proyecto, leído de `reports/` |
   | `mercados` | Pronóstico completo del análisis: ganador (y doble oportunidad), más/menos de 1,5, 2,5 y 3,5 goles, ambos marcan y córners, con qué tan fiable es el modelo en cada mercado (Brier contra no saber nada) |
   | `cuota_justa` | Pasa el 1X2 del análisis a cuotas: justa (1 / probabilidad) y prudente (1 / extremo bajo del rango del 90 %) |

2. **Redactar** la respuesta con el JSON que devolvió la consulta.

La consulta la ejecuta Python sobre la base. Antes de mostrar lo que
redactó la IA, se revisa cada número del texto: tiene que estar en los
datos (como 0,533, 53 %, 53,3 % o 53). Si aparece uno que no está, se
descarta el texto y se muestra la respuesta directa, armada con una
plantilla. Si a la consulta le falta información ("no hay datos de
jugadores", "no hay partidos entre estos equipos"), no se le pide nada
a la IA: se muestra el aviso tal cual, para que no tenga ocasión de
rellenar.

Debajo de cada respuesta, "Datos usados" muestra la consulta y el JSON
exacto de donde salen los números.

**Sin clave**, la consulta se elige por palabras clave ("córners",
"goleadores", "historial", "puesto", "por qué"...) y los equipos se
buscan en el texto con los nombres y alias de la base, más algunos
apodos ("Barça", "Atleti", "City"). "Como" también es un equipo
italiano: solo se toma como tal si va con artículo ("al Como"). Arriba
del chat hay preguntas de ejemplo con los equipos del partido.

**Pronóstico completo.** Más/menos de 1,5 y 3,5 goles se calculan con el
mapa de marcadores del análisis (las casillas de 3 goles o menos están
todas, así que el cálculo es exacto). La respuesta dice en qué mercados
el modelo aporta y en cuáles casi no: más/menos de 2,5 mejora a "no
saber nada", pero ambos marcan y córners apenas.

**Cuotas.** La consulta `cuota_justa` es una herramienta para comparar
el modelo con el mercado en la misma escala, no un consejo de apuesta.
Por eso la respuesta siempre dice dos cosas: que en los partidos de
prueba las casas de apuestas predicen mejor que el modelo sin cuotas
(Log-Loss 1,0024 contra 1,0113), así que una diferencia con su cuota
suele ser un error del modelo, y que apostar es solo para mayores de 18
años. La IA tiene prohibido decir que conviene apostar o cuánto.

Para cambiar de proveedor (por ejemplo, a Groq) basta escribir una clase
con los métodos `texto` y `json` en `src/llm.py` y agregarla a
`PROVEEDORES`. El resto del código no cambia.

## Pruebas

`tests/test_chatbot.py` (16) y `tests/test_lineup_ocr.py` (21). Gemini se
reemplaza por un proveedor falso, así que no hace falta clave ni
internet. Hay pruebas para: elegir la consulta con y sin IA, descartar
una cifra inventada, seguir funcionando si Gemini se queda sin cupo,
equipos al revés en la captura, captura de otro partido, el corte en
"Suplentes" y el aviso de clave faltante en `/salud`.
