# Lima-Rain 48h (`v1.4-FCST`)

Sistema experimental de posprocesamiento estadístico (MOS), fusión de ensamble multi-modelo, *nowcasting* satelital GOES-19 e inteligencia territorial H3 para pronóstico de lluvias a **48 horas** (16 bloques de 3 h) en **Lima Metropolitana, Callao y 18 quebradas** de las cuencas de Chillón, Rímac y Lurín.

- **Dashboard en vivo:** https://cesarherreraro.github.io/lima-rain-36h-dashboard/
- **Versión operativa actual:** `v1.4-FCST`

## Arquitectura y automatización

| Workflow | Frecuencia | Función |
|---|---|---|
| `.github/workflows/refresh.yml` | **3×/día** (`05:00`, `13:00`, `21:00 PET`) | Pruebas unitarias (`tests/test_v14_core.py`), GOES-19 `ΔTb/Δt`, inferencia `v1.4` + ensamble 102m, verificación estricta `3/3 h`, malla H3 con confianza territorial, dashboard HTML y alertas deduplicadas opcionales. |
| `.github/workflows/ingest_obs.yml` | **Horaria** (minuto 15 UTC) | Ingesta ligera de observaciones oficiales SENAMHI (`~27` llamadas API por captura: 1 listado + ~23 estaciones + 3 grupos de avisos; proyección `~729/1,000` llamadas/día sin caché compartida) para completar bloques reales de `3/3 h` sin rellenar faltantes con ceros. |

## Características principales (`v1.4-FCST`)

- **Target oficial (QC verificado):** 8 EMAs SENAMHI (`Campo de Marte`, `Von Humboldt`, `Pantanos de Villa`, `Ñaña`, `Chosica`, `Matucana`, `Santiago de Tuna`, `San Mateo de Otao`). Excluye pluviómetros atascados (`111286 Carabayllo`, `472A0766 Villa María del Triunfo`).
- **Modelo:** 6 estimadores LightGBM (`clf_05`, `clf_20`, `reg_tweedie p=1.35`, `reg_p50`, `reg_p90`, `reg_p95`) con **calibración regional por piso altitudinal** (`0–500`, `500–1000`, `1000–2500`, `>2500 m`) y **split-conformal**. Coherencia garantizada: `P(≥2.0) ≤ P(≥0.5)` y `P50 ≤ P90 ≤ P95`.
- **Cuantiles acumulados exactos (36 h / 48 h):** calculados sumando cada uno de los **102 miembros** (`ECMWF IFS + AIFS IA`) antes de obtener `P50/P90/P95`. Si el ensamble falla, el sistema entra en **modo degradado explícito** y publica **`N/D (degradado)`** sin sumar cuantiles marginales ni pintar nulos como lluvia cero.
- **Confianza territorial H3 (873 hexágonos res. 7, ~5.2 km²):** indicador `ALTA / MEDIA / BAJA` independiente del nivel de peligro, basado en distancia a EMA válida, salto altitudinal `Δalt` y disponibilidad del ensamble. Los valores H3 son interpolados (`IDW k=4`), no cuantiles locales validados.
- **Verificación continua (365 días, `.jsonl.gz`):** archiva los `16` bloques × `68` unidades (`1,088` registros/corrida) en `outputs/forecast_archive.jsonl.gz` y las lecturas horarias con timestamp real (`date`+`time` PET→UTC) en `outputs/senamhi_obs_log.jsonl.gz`. Excluye de la evaluación estricta los bloques parciales, incompletos (`<3/3 h`), negativos o con timestamp `fetched_fallback`.
- **Alertas opcionales deduplicadas (`src/notify_alerts.py`):** si configuras los secretos `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` o `ALERT_WEBHOOK_URL` en GitHub Actions, notifica escalamientos a `NARANJA/ROJO` sin duplicar.

## Validación histórica (referencia `outputs/senamhi_v14_report.json`)

- **Bloques estrictos `3/3 h`:** `36,624` (`862` bloques `2 h` excluidos; `489` de enero 2023 como buffer estacional).
- **Leave-One-Station-Out (8 estaciones):** supera al NWP crudo en **8/8 estaciones no vistas**.
- **Validación temporal progresiva (causal):** supera al NWP crudo en **4/4 años** (`2023–2026`).
- **Nota:** las métricas operativas en vivo (`outputs/live_verification.json`) se mantienen estrictamente separadas de la validación histórica y solo se calculan sobre bloques completos `3/3 h` reales.

## Limitaciones y aviso

**Lima-Rain 48h** es un proyecto técnico-académico experimental y complementario. **No sustituye** los avisos oficiales del **SENAMHI**, **INDECI** ni el **COEN**, y no modela caudales, huaycos, granizo ni actividad eléctrica.
