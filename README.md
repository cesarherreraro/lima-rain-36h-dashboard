# Lima-Rain 36h — Dashboard Interactivo

Prototipo técnico-académico para monitorear y predecir con **36 horas de anticipación** la probabilidad y el rango de precipitación en **Lima Metropolitana, Callao y las cabeceras de las cuencas Chillón, Rímac y Lurín** (Regímenes B: trasvase andino y C: convección costera / FEN).

## Vista en vivo (GitHub Pages)
Una vez activo GitHub Pages:
`https://cesarherreraro.github.io/lima-rain-36h-dashboard/`

## Qué incluye
- **Mapa interactivo con zoom y paneo (hasta 12×):**
  - 50 distritos oficiales de Lima Metropolitana y Callao + 18 quebradas aportantes.
  - **873 hexágonos Uber H3 (res. 7, ~5.2 km²)** coloreables por pronóstico `v1.2-FCST` (P90 36 h, interpolado IDW), **GOES-19 Banda 13 `Tb mín (°C)`** o **manzanas ERIS en riesgo Muy Alto**.
  - Capas activables: píxeles **GOES-19 IR (~2 km)**, **EMAs oficiales de SENAMHI en vivo**, **34 bypasses inundables**, **80 puentes críticos** y **3,719 centroides de manzanas ERIS Muy Alto**.
- **Un solo hietograma 36 h dinámico (12 bloques de 3 h, hora Perú):** se actualiza al hacer clic en cualquier **distrito**, **quebrada** o **hexágono H3**, e incluye un análisis numérico calculado directamente desde los datos graficados.
- **Avisos oficiales vigentes de SENAMHI** (meteorológicos, corto plazo e hidrológicos).
- **Anexo técnico colapsado** con tablas detalladas y **descarga directa en CSV** (pronóstico `v1.2`, 873 hexágonos H3 y EMAs en vivo).

## Fuentes de datos
- **SENAMHI:** API de Interoperabilidad del Observatorio Nacional del Tiempo, Agua y Clima (`v1.4.0`) e IDESEP WFS. *Cita oficial: «SENAMHI».*
- **NOAA GOES-19 (GOES-East):** `ABI-L2-CMIPF` Banda 13 (10.3 µm, ~2 km).
- **CENEPRED / SIGRID:** Escenarios de riesgo ERIS Lima/Callao (nov 2026) y lluvias dic 2026–feb 2027.
- **Open-Meteo:** ECMWF IFS, GFS y ensamble multi-modelo.

## Aviso
Este dashboard es un **prototipo de apoyo técnico-académico** desarrollado por César Herrera Rosales. **No reemplaza** los avisos, alertas ni recomendaciones oficiales de **SENAMHI** o **COEN-INDECI**.
