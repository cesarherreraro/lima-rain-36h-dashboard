"""Cliente para la API de interoperabilidad del SENAMHI (v1.4.0).

Lee ``SENAMHI_API_KEY`` y ``SENAMHI_API_BASE`` desde variables de entorno o
desde ``.env`` en la raíz del proyecto. Nunca imprime ni registra la apikey.

Respeta la cuota del servicio (1000 req/día, 60 req/min) mediante caché en
disco y un pequeño retardo entre llamadas de red.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "senamhi"
DEFAULT_BASE = "https://interoperabilidad.senamhi.gob.pe/api"


def _load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    path = env_path or (ROOT / ".env")
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


class SenamhiClient:
    """Cliente REST con caché en disco y límite de frecuencia para SENAMHI."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        min_interval_s: float = 1.05,
    ) -> None:
        dotenv = _load_dotenv()
        self.api_key = api_key or os.environ.get("SENAMHI_API_KEY") or dotenv.get("SENAMHI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Falta SENAMHI_API_KEY en el entorno o en /home/antigravity/lima-rain-36h/.env"
            )
        self.base_url = (
            base_url
            or os.environ.get("SENAMHI_API_BASE")
            or dotenv.get("SENAMHI_API_BASE")
            or DEFAULT_BASE
        ).rstrip("/")
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self._last_call = 0.0
        self.network_calls = 0
        self.session = requests.Session()
        self.session.headers.update({"apikey": self.api_key, "Accept": "application/json"})

    def _cache_file(self, path: str, params: dict[str, Any] | None) -> Path:
        raw = json.dumps({"p": path, "q": params or {}}, sort_keys=True)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
        safe = path.strip("/").replace("/", "_") or "root"
        return self.cache_dir / f"{safe}_{digest}.json"

    def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        ttl_s: float = 3600.0,
        timeout: int = 25,
    ) -> Any:
        cfile = self._cache_file(path, params)
        if cfile.exists() and (time.time() - cfile.stat().st_mtime) < ttl_s:
            payload = json.loads(cfile.read_text(encoding="utf-8"))
            return payload.get("data")

        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

        url = f"{self.base_url}/{path.lstrip('/')}"
        last_exc: Exception | None = None
        resp = None
        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=max(timeout, 45))
                self._last_call = time.time()
                self.network_calls += 1
                if resp.status_code == 429:
                    time.sleep(62.0)
                    continue
                resp.raise_for_status()
                last_exc = None
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                self._last_call = time.time()
                time.sleep(3.0 * (attempt + 1))
        if last_exc is not None or resp is None:
            raise RuntimeError(f"SENAMHI API sin respuesta en {path}: {last_exc}")
        payload = resp.json()
        if not payload.get("status", True):
            raise RuntimeError(f"SENAMHI API error en {path}: {payload.get('message')}")
        cfile.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload.get("data")

    def reporting_stations(self, department_id: str = "15", ttl_s: float = 1800.0) -> list[dict[str, Any]]:
        return self.get("/stations/reporting", {"departmentId": department_id}, ttl_s=ttl_s) or []

    def station_info(self, station_id: str, ttl_s: float = 86400.0 * 7) -> dict[str, Any]:
        return self.get(f"/stations/{station_id}", ttl_s=ttl_s) or {}

    def current_weather(self, station_id: str, ttl_s: float = 900.0) -> dict[str, Any]:
        return self.get(f"/stations/{station_id}/current-weather", ttl_s=ttl_s) or {}

    def station_periods(self, station_id: str, ttl_s: float = 86400.0) -> list[dict[str, Any]]:
        return self.get(f"/stations/{station_id}/periods", ttl_s=ttl_s) or []

    def station_readings(self, station_id: str, period: str, ttl_s: float = 86400.0 * 30) -> Any:
        # Los meses ya cerrados son inmutables (TTL largo); el mes actual usa 15 min
        current_ym = time.strftime("%Y%m")
        effective_ttl = 900.0 if period >= current_ym else ttl_s
        return self.get(f"/stations/{station_id}/readings", {"period": period}, ttl_s=effective_ttl)

    def station_time_series(self, station_id: str, ttl_s: float = 900.0) -> dict[str, Any]:
        return self.get(f"/stations/{station_id}/time-series", ttl_s=ttl_s) or {}

    def active_weather_warnings(self, ttl_s: float = 900.0) -> list[dict[str, Any]]:
        return self.get("/weather-warnings/active", ttl_s=ttl_s) or []

    def active_short_term_warnings(self, ttl_s: float = 600.0) -> list[dict[str, Any]]:
        return self.get("/short-term-warnings/active", ttl_s=ttl_s) or []

    def active_hydro_warnings(self, ttl_s: float = 900.0) -> list[dict[str, Any]]:
        return self.get("/hydrological-warnings/active", ttl_s=ttl_s) or []


def fetch_lima_live_snapshot(client: SenamhiClient | None = None) -> dict[str, Any]:
    """Descarga el estado actual de las estaciones de Lima y avisos vigentes."""
    cli = client or SenamhiClient()
    reporting = cli.reporting_stations("15")
    stations: list[dict[str, Any]] = []
    for item in reporting:
        sid = str(item["stationId"])
        try:
            cw = cli.current_weather(sid)
        except Exception as exc:
            stations.append({"stationId": sid, "ubigeo": item.get("ubigeo"), "error": str(exc)})
            continue
        vars_map = {
            v.get("code"): {"value": v.get("value"), "unit": v.get("unit")}
            for v in (cw.get("variables") or [])
        }
        stations.append(
            {
                "stationId": sid,
                "name": cw.get("name"),
                "ubigeo": cw.get("ubigeo") or item.get("ubigeo"),
                "latitude": float(cw["latitude"]) if cw.get("latitude") is not None else None,
                "longitude": float(cw["longitude"]) if cw.get("longitude") is not None else None,
                "altitude": cw.get("altitude"),
                "date": cw.get("date"),
                "time": cw.get("time"),
                "temp_c": (vars_map.get("TEMPERATURA") or {}).get("value"),
                "rain_mmh": (vars_map.get("LLUVIA") or {}).get("value"),
                "rh_pct": (vars_map.get("HUMEDAD") or {}).get("value"),
                "wind_dir_deg": (vars_map.get("VIENTO_DIRECCION") or {}).get("value"),
                "wind_ms": (vars_map.get("VIENTO_VELOCIDAD") or {}).get("value"),
                "water_level_m": (vars_map.get("NIVEL_DEL_AGUA") or {}).get("value"),
                "uv_index": (vars_map.get("INDICE_UV") or {}).get("value"),
            }
        )

    warnings = {
        "weather_active": cli.active_weather_warnings(),
        "short_term_active": cli.active_short_term_warnings(),
        "hydro_active": cli.active_hydro_warnings(),
    }
    snapshot = {
        "source": "SENAMHI API Interoperabilidad v1.4.0",
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "network_calls": cli.network_calls,
        "stations_count": len(stations),
        "stations": stations,
        "warnings": warnings,
    }
    out_path = ROOT / "outputs" / "senamhi_live_snapshot.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


if __name__ == "__main__":
    snap = fetch_lima_live_snapshot()
    print(f"OK: {snap['stations_count']} estaciones de Lima (llamadas red: {snap['network_calls']})")
    for st in sorted(snap["stations"], key=lambda s: s.get("altitude") or 0):
        print(
            f"  {st.get('stationId'):8s} | {str(st.get('name'))[:24]:24s} | "
            f"{str(st.get('altitude')):5s} m | T={st.get('temp_c')} | "
            f"RH={st.get('rh_pct')} | PP={st.get('rain_mmh')} | WL={st.get('water_level_m')}"
        )
    print(
        f"Avisos vigentes: met={len(snap['warnings']['weather_active'])}, "
        f"corto_plazo={len(snap['warnings']['short_term_active'])}, "
        f"hidro={len(snap['warnings']['hydro_active'])}"
    )
