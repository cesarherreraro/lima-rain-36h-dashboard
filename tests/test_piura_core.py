"""Unit and smoke tests for Piura v1.0 artifacts, isolation, and dashboards."""

from __future__ import annotations

import gzip
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_MODEL_KEYS = {
    "tag",
    "feature_cols",
    "clf_05",
    "clf_20",
    "reg_tweedie",
    "reg_cond_wet",
    "reg_p50",
    "reg_p90",
    "reg_p95",
    "regional_scales",
    "conformal_q90_offset",
    "conformal_q95_offset",
    "conformal_q90_by_band",
    "conformal_q95_by_band",
    "loso_mae_by_band",
    "elev_bands",
    "qc_valid_stations",
    "qc_excluded_stations",
}

LIMA_STUCK_IDS = {"111286", "472A0766"}


def test_piura_geo_and_metadata() -> None:
    gj_path = ROOT / "data" / "geo" / "piura_65_distritos.geojson"
    meta_path = ROOT / "data" / "geo" / "piura_units_metadata.json"

    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj.get("type") == "FeatureCollection"
    feats = gj["features"]
    assert len(feats) == 65, f"Expected 65 districts, got {len(feats)}"

    provinces = set()
    pc_inu = 0
    pc_mm = 0
    for f in feats:
        p = f["properties"]
        ub = str(p["UBIGEO"])
        assert len(ub) == 6 and ub.startswith("20"), f"Invalid Piura UBIGEO: {ub}"
        assert p["NOMBDEP"] == "PIURA"
        assert "\ufffd" not in str(p["NOMBDIST"]), f"UTF-8 replacement char in {p['NOMBDIST']}"
        provinces.add(p["NOMBPROV"])
        pc_inu += int(p.get("pc_inu") or 0)
        pc_mm += int(p.get("pc_mm") or 0)

    assert len(provinces) == 8, f"Expected 8 provinces, got {len(provinces)}: {provinces}"
    assert pc_inu == 154, f"Expected pc_inu=154, got {pc_inu}"
    assert pc_mm == 44, f"Expected pc_mm=44, got {pc_mm}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_districts"] == 65 and len(meta["districts"]) == 65
    assert meta["n_quebradas"] == 16 and len(meta["quebradas"]) == 16
    assert meta["n_districts"] + meta["n_quebradas"] == 81


def test_piura_h3_bundle() -> None:
    bundle = json.loads((ROOT / "outputs" / "piura_h3_res6_bundle.json").read_text(encoding="utf-8"))
    assert bundle.get("resolution") == 6
    hexes = bundle["hexes"]
    assert len(hexes) == 831, f"Expected 831 H3 res.6 hexes, got {len(hexes)}"
    for h in hexes:
        assert h.get("h3") and h.get("b")
        assert h.get("p90") is not None, f"Missing live p90 on hex {h.get('h3')}"
        assert h.get("tb") is not None, f"Missing live GOES-19 tb on hex {h.get('h3')}"
        assert h.get("er") is not None and 0.0 <= float(h["er"]) <= 1.0
        assert h.get("conf") in {"ALTA", "MEDIA", "BAJA", "SIN_DATOS"}


def test_piura_model_artifact() -> None:
    bundle = joblib.load(ROOT / "models" / "piura_v1_fcst.joblib")
    assert isinstance(bundle, dict)
    missing = REQUIRED_MODEL_KEYS - set(bundle.keys())
    assert not missing, f"Model missing keys: {sorted(missing)}"
    assert bundle["tag"] == "piura_v1.0", f"Unexpected model tag: {bundle['tag']}"
    assert len(bundle["elev_bands"]) == 4
    assert len(bundle["qc_valid_stations"]) >= 10
    for sid in LIMA_STUCK_IDS:
        assert sid not in bundle["qc_valid_stations"]
        assert sid not in bundle["qc_excluded_stations"]


def test_piura_isolation_from_lima_stuck_stations() -> None:
    obs_path = ROOT / "outputs" / "piura_obs_log.jsonl.gz"
    with gzip.open(obs_path, "rt", encoding="utf-8") as f:
        sids = {str(json.loads(line).get("sid", "")) for line in f if line.strip()}
    assert len(sids) > 0, "piura_obs_log.jsonl.gz is empty"
    overlap = sids & LIMA_STUCK_IDS
    assert not overlap, f"Lima stuck stations leaked into Piura obs log: {overlap}"

    ver_text = (ROOT / "outputs" / "piura_live_verification.json").read_text(encoding="utf-8")
    ver = json.loads(ver_text)
    assert ver.get("region") == "piura"
    for sid in LIMA_STUCK_IDS:
        assert sid not in ver_text, f"Lima stuck station {sid} leaked into piura_live_verification.json"


def _check_html_common(path: Path, expected_active: str) -> str:
    html = path.read_text(encoding="utf-8")
    low = html.lower()
    assert "carto" not in low, f"CartoDB reference found in {path.name}"
    assert "yaku" not in low, f"Forbidden historical cyclone mention found in {path.name}"
    assert "tile.openstreetmap.org" in html, f"OSM default tile missing in {path.name}"
    assert 'aria-label="Región"' in html, f"Region selector nav missing in {path.name}"
    assert 'href="index.html"' in html and 'href="piura.html"' in html, f"Lima | Piura links missing in {path.name}"
    assert f'href="{expected_active}" aria-current="page"' in html, f"{expected_active} not marked active in {path.name}"
    # Guard against accidental API key assignment/leak patterns
    assert not re.search(r"SENAMHI_API_KEY\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}", html), (
        f"Potential SENAMHI_API_KEY leak in {path.name}"
    )
    assert "AIza" not in html, f"Potential API key pattern found in {path.name}"
    return html


def test_dashboards_html_and_js() -> None:
    _check_html_common(ROOT / "index.html", "index.html")
    piura_html = _check_html_common(ROOT / "piura.html", "piura.html")

    assert "154" in piura_html and "44" in piura_html, "CENEPRED counts 154 pc_inu / 44 pc_mm missing in piura.html"
    assert "PAITA" in piura_html and "TALARA" in piura_html, "Spatial gap note (Paita/Talara) missing in piura.html"
    assert "0.0806" in piura_html, "Historical LOSO Brier 0.0806 missing in piura.html"
    assert "n_pairs=0" in piura_html or "pares verificados" in piura_html

    if shutil.which("node"):
        js_code = "const D =" + piura_html.split("<script>\n    const D =", 1)[1].rsplit("</script>", 1)[0]
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(js_code)
            tmp = tf.name
        try:
            subprocess.check_call(["node", "--check", tmp])
        finally:
            Path(tmp).unlink(missing_ok=True)


def test_ingest_obs_piura_minimal_deps() -> None:
    import sys

    src_dir = str(ROOT / "src")
    script_path = str(ROOT / "src" / "ingest_obs_piura.py")
    check_code = (
        "import sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "class BlockHeavy:\n"
        "    blocked = {'joblib', 'numpy', 'pandas', 'lightgbm', 'sklearn', 'shapely'}\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in self.blocked:\n"
        "            raise ModuleNotFoundError(f'blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockHeavy())\n"
        "import ingest_obs_piura\n"
        "assert hasattr(ingest_obs_piura, 'fetch_piura_live_snapshot')\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"ingest_obs_piura failed minimal-deps import:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )

    help_code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "class BlockHeavy:\n"
        "    blocked = {'joblib', 'numpy', 'pandas', 'lightgbm', 'sklearn', 'shapely'}\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in self.blocked:\n"
        "            raise ModuleNotFoundError(f'blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockHeavy())\n"
        f"sys.argv = [{script_path!r}, '--help']\n"
        f"runpy.run_path({script_path!r}, run_name='__main__')\n"
    )
    help_proc = subprocess.run(
        [sys.executable, "-c", help_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, (
        f"ingest_obs_piura --help failed with heavy deps blocked:\n"
        f"stdout={help_proc.stdout}\nstderr={help_proc.stderr}"
    )
    assert "--backfill-only" in help_proc.stdout


def main() -> None:
    tests = [
        test_piura_geo_and_metadata,
        test_piura_h3_bundle,
        test_piura_model_artifact,
        test_piura_isolation_from_lima_stuck_stations,
        test_dashboards_html_and_js,
        test_ingest_obs_piura_minimal_deps,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"OK: {len(tests)}/{len(tests)} Piura core checks passed")


if __name__ == "__main__":
    main()
