import numpy as np
from scipy.io.wavfile import write
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import os, json

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

SHP_PATH = "ne_10m_admin_0_disputed_areas/ne_10m_admin_0_disputed_areas.shp"
SAMPLE_RATE = 44100
DURATION = 4

TYPE_MAP = {
    "disputed":     {"color": "#D85A30", "label": "Disputed / occupied"},
    "unrecognized": {"color": "#534AB7", "label": "Government, unrecognized"},
    "merger":       {"color": "#1D9E75", "label": "Seeking merger"},
}

# 手動補充資料：衝突持續年數、涉及國家數、聯合國決議數
# 沒有列出的地區會用預設值
EXTRA_DATA = {
    # 東亞
    "Taiwan":                  {"conflict_years": 75, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Dokdo":                   {"conflict_years": 70, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},
    "Scarborough Reef":        {"conflict_years": 30, "parties": 3, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Spratly Is.":             {"conflict_years": 70, "parties": 6, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 1},
    "Paracel Is.":             {"conflict_years": 50, "parties": 3, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Korean DMZ (north)":      {"conflict_years": 70, "parties": 2, "un_resolutions": 4, "active_conflict": 0, "military_tension": 1},
    "Korean DMZ (south)":      {"conflict_years": 70, "parties": 2, "un_resolutions": 4, "active_conflict": 0, "military_tension": 1},
    "Korean islands under UN jurisdiction":  {"conflict_years": 70, "parties": 2, "un_resolutions": 4, "active_conflict": 0, "military_tension": 1},
    "Nansei-shoto":            {"conflict_years": 70, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},

    # 南亞
    "India":                   {"conflict_years": 76, "parties": 2, "un_resolutions": 5, "active_conflict": 0, "military_tension": 1},
    "Pakistan":                {"conflict_years": 76, "parties": 3, "un_resolutions": 18,  "active_conflict": 1, "military_tension": 1},
    "Siachen Glacier":         {"conflict_years": 40, "parties": 2, "un_resolutions": 0,   "active_conflict": 1, "military_tension": 1},
    "Bhutan":                  {"conflict_years": 60, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},

    # 中東
    "Gaza":                    {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "West Bank":               {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "East Jerusalem":          {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "Palestine":               {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "No Man's Land (Jerusalem)": {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "No Man's Land (Fort Latrun)": {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "Mount Scopus":            {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "Israel":                  {"conflict_years": 2, "parties": 2, "un_resolutions": 10, "active_conflict": 1, "military_tension": 1},
    "UNDOF Zone":              {"conflict_years": 50, "parties": 2, "un_resolutions": 9,   "active_conflict": 0, "military_tension": 1},
    "Golan Heights":           {"conflict_years": 57, "parties": 2, "un_resolutions": 9,   "active_conflict": 0, "military_tension": 1},
    "Shebaa Farms":            {"conflict_years": 24, "parties": 3, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 1},
    "Tiran and Sanafir Is.":   {"conflict_years": 10, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Iran":                    {"conflict_years": 45, "parties": 2, "un_resolutions": 5,   "active_conflict": 0, "military_tension": 1},

    # 非洲
    "W. Sahara":               {"conflict_years": 49, "parties": 3, "un_resolutions": 50,  "active_conflict": 0, "military_tension": 1},
    "Somaliland":              {"conflict_years": 33, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},
    "Halayib Triangle":        {"conflict_years": 70, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},
    "Bir Tawil":               {"conflict_years": 120,"parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Sudan":                   {"conflict_years": 14, "parties": 2, "un_resolutions": 6,   "active_conflict": 1, "military_tension": 1},
    "S. Sudan":                {"conflict_years": 12, "parties": 2, "un_resolutions": 8,   "active_conflict": 1, "military_tension": 1},
    "Kenya":                   {"conflict_years": 50, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Doumera I.":              {"conflict_years": 50, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 1},
    "Gabon":                   {"conflict_years": 20, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Morocco":                 {"conflict_years": 49, "parties": 3, "un_resolutions": 50,  "active_conflict": 0, "military_tension": 1},
    "Mayotte":                 {"conflict_years": 50, "parties": 2, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 0},
    "Glorioso Is.":            {"conflict_years": 60, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Tromelin I.":             {"conflict_years": 60, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Juan De Nova I.":         {"conflict_years": 60, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Bassas da India":         {"conflict_years": 60, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Europa Island":           {"conflict_years": 60, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},

    # 歐洲
    "Kosovo":                  {"conflict_years": 30, "parties": 4, "un_resolutions": 8,   "active_conflict": 0, "military_tension": 1},
    "N. Cyprus":               {"conflict_years": 50, "parties": 2, "un_resolutions": 12,  "active_conflict": 0, "military_tension": 1},
    "Cyprus U.N. Buffer Zone": {"conflict_years": 50, "parties": 2, "un_resolutions": 12,  "active_conflict": 0, "military_tension": 1},
    "Dragonja River":          {"conflict_years": 30, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Transnistria":            {"conflict_years": 33, "parties": 3, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 1},
    "Moldova":                 {"conflict_years": 33, "parties": 3, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 1},
    "Georgia":                 {"conflict_years": 32, "parties": 3, "un_resolutions": 5,   "active_conflict": 0, "military_tension": 1},
    "South Ossetia":           {"conflict_years": 32, "parties": 3, "un_resolutions": 5,   "active_conflict": 0, "military_tension": 1},
    "Abkhazia":                {"conflict_years": 32, "parties": 3, "un_resolutions": 4,   "active_conflict": 0, "military_tension": 1},
    "Azerbaijan":              {"conflict_years": 35, "parties": 2, "un_resolutions": 4,   "active_conflict": 0, "military_tension": 1},
    "Nagorno-Karabakh":        {"conflict_years": 35, "parties": 2, "un_resolutions": 4,   "active_conflict": 0, "military_tension": 1},
    "Ukraine":                 {"conflict_years": 3, "parties": 3, "un_resolutions": 7,  "active_conflict": 1, "military_tension": 1},
    "Crimea":                  {"conflict_years": 3, "parties": 2, "un_resolutions": 7,  "active_conflict": 1, "military_tension": 1},
    "Vojvodina":               {"conflict_years": 30, "parties": 2, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 0},
    "Scotland":                {"conflict_years": 15, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},

    # 西班牙領土
    "Spain":                   {"conflict_years": 300,"parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "Gibraltar":               {"conflict_years": 300,"parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "Ceuta":                   {"conflict_years": 300,"parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Melilla":                 {"conflict_years": 300,"parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "China":                   {"conflict_years": 70, "parties": 3, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 1},

    # 美洲
    "Falkland Is.":            {"conflict_years": 42, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "Venezuela":               {"conflict_years": 60, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Guyana":                  {"conflict_years": 60, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Essequibo":               {"conflict_years": 60, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Belize":                  {"conflict_years": 40, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Navassa I.":              {"conflict_years": 130,"parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Bajo Nuevo Bank":         {"conflict_years": 50, "parties": 4, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Serranilla Bank":         {"conflict_years": 50, "parties": 4, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Sapodilla Cayes":         {"conflict_years": 40, "parties": 3, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Corner of Artigas":       {"conflict_years": 30, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Brazilian I.":            {"conflict_years": 30, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Fr. Guiana":              {"conflict_years": 30, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Southern Patagonian Ice Field": {"conflict_years": 30, "parties": 2, "un_resolutions": 0, "active_conflict": 0, "military_tension": 0},
    "S. Georgia":              {"conflict_years": 42, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "S. Sandwich Is.":         {"conflict_years": 42, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "USNB Guantanamo Bay":     {"conflict_years": 120,"parties": 2, "un_resolutions": 2,   "active_conflict": 0, "military_tension": 1},

    # 大洋洲／其他
    "New Caledonia":           {"conflict_years": 40, "parties": 2, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 0},
    "American Samoa":          {"conflict_years": 30, "parties": 2, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 0},
    "Wake Atoll":              {"conflict_years": 80, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Greenland":               {"conflict_years": 20, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Malaysia":                {"conflict_years": 50, "parties": 3, "un_resolutions": 1,   "active_conflict": 0, "military_tension": 1},
    "Baikonur":                {"conflict_years": 30, "parties": 2, "un_resolutions": 0,   "active_conflict": 0, "military_tension": 0},
    "Br. Indian Ocean Ter.":   {"conflict_years": 55, "parties": 2, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 1},
    "Diego Garcia NSF":        {"conflict_years": 55, "parties": 2, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 1},
    "Russia":                  {"conflict_years": 80, "parties": 2, "un_resolutions": 3,   "active_conflict": 0, "military_tension": 1},
}

DEFAULT_EXTRA = {"conflict_years": 20, "parties": 2, "un_resolutions": 1}

def classify(row):
    name = str(row.get("NAME", "") or row.get("name", "")).lower()
    note = str(row.get("NOTE_BRK", "") or row.get("note_brk", "")).lower()
    brk  = str(row.get("BRK_NAME", "") or row.get("brk_name", "")).lower()
    merger_keywords = ["south ossetia", "abkhazia", "northern cyprus",
                       "crimea", "transnistria", "donbas", "luhansk", "donetsk"]
    unrecognized_keywords = ["taiwan", "kosovo", "somaliland", "western sahara",
                         "palestine", "sahrawi", "west bank", "gaza"]
    combined = name + note + brk
    for kw in merger_keywords:
        if kw in combined:
            return "merger"
    for kw in unrecognized_keywords:
        if kw in combined:
            return "unrecognized"
    return "disputed"

def get_extra(name):
    if name in EXTRA_DATA:
        return EXTRA_DATA[name]
    name_lower = name.lower()
    for key in EXTRA_DATA:
        if key.lower() == name_lower:
            return EXTRA_DATA[key]
    return DEFAULT_EXTRA

def get_vertices(geom, max_pts=24):
    coords = []
    if geom is None:
        return coords
    gtype = geom.geom_type
    if gtype == "Polygon":
        coords = list(geom.exterior.coords)
    elif gtype == "MultiPolygon":
        largest = max(geom.geoms, key=lambda g: g.area)
        coords = list(largest.exterior.coords)
    if len(coords) > max_pts:
        step = len(coords) // max_pts
        coords = coords[::step][:max_pts]
    return coords

def calc_irregularity(coords):
    if len(coords) < 3:
        return 0.0
    angles = []
    n = len(coords)
    for i in range(n):
        a = np.array(coords[(i - 1) % n])
        b = np.array(coords[i])
        c = np.array(coords[(i + 1) % n])
        v1, v2 = a - b, c - b
        denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9
        cos_a = np.dot(v1, v2) / denom
        angles.append(np.arccos(np.clip(cos_a, -1, 1)))
    return float(np.std(angles))

def data_to_sound_params(coords, extra, irregularity):
    """
    頻率由真實資料決定，不再用地理座標：

    基礎頻率  → 衝突持續年數（越久越低沉，範圍 80–400 Hz）
    泛音數量  → 涉及國家數（越多方，聲音層次越複雜）
    音調抖動  → 聯合國決議數（越多決議，抖動越明顯，代表國際關注）
    """
    years = extra["conflict_years"]
    parties = extra["parties"]
    un = extra["un_resolutions"]
    active = extra.get("active_conflict", 0)
    military = extra.get("military_tension", 0)

# D方案：tension高→高頻（刺耳），年數長→往低頻拉
    capped_years = min(years, 100)
    tension_score = active * 30 + military * 15 + parties * 5 + min(un / 50 * 10, 10)

# tension高的新衝突：頻率高（300-500Hz），聽起來緊繃
# 年數長的老爭議：頻率低（80-250Hz），聽起來沉重
    base_freq = 80 + (tension_score / 70) * 320 - (capped_years / 100) * 120
    base_freq = max(80, min(500, base_freq))

    # 泛音：每多一個涉及方加一層諧波
    freqs = [base_freq * i for i in range(1, parties + 2)]

    # 噪音量由不規則度決定
    extra_parties = max(0, parties - 2)
    noise_level = min(extra_parties * 0.12, 0.4)

    # 抖動（vibrato）由聯合國決議數決定
    vibrato_rate = 2 + min(un / 50 * 8, 8)
    vibrato_depth = min(un / 100 * 0.05, 0.05)

    return freqs, noise_level, vibrato_rate, vibrato_depth

def make_wave(freqs, noise_level, vibrato_rate, vibrato_depth):
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
    wave = np.zeros_like(t)
    for i, f in enumerate(freqs):
        vibrato = 1 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
        wave += (1.0 / (i + 1)) * np.sin(2 * np.pi * f * vibrato * t)
    wave += noise_level * np.random.randn(len(t))
    wave /= np.max(np.abs(wave)) + 1e-9
    return (wave * 32767).astype(np.int16)

def draw_map(records):
    fig, ax = plt.subplots(figsize=(16, 8), facecolor="#e8f0f7")
    ax.set_facecolor("#e8f0f7")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("World Sound — frequency driven by real conflict data", fontsize=13, pad=12, color="#333")

    world = gpd.read_file("https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip")
    world.plot(ax=ax, color="#d4e0c8", edgecolor="white", linewidth=0.3)

    for rec in records:
        color  = TYPE_MAP[rec["type"]]["color"]
        coords = rec["coords"]
        years  = rec["conflict_years"]
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        segments = [[(xs[i], ys[i]), (xs[i+1], ys[i+1])] for i in range(len(xs)-1)]
        if not segments:
            continue
        year_vals = np.full(len(segments), years)
        lc = LineCollection(segments, cmap="plasma",
                            norm=plt.Normalize(5, 80), linewidth=2.5, alpha=0.9)
        lc.set_array(year_vals)
        ax.add_collection(lc)
        cx, cy = np.mean(xs), np.mean(ys)
        ax.plot(cx, cy, "o", color=color, markersize=5, zorder=5)
        ax.annotate(rec["name"], xy=(cx, cy), xytext=(cx+1, cy+2),
                    fontsize=7, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.5), zorder=6)

    patches = [mpatches.Patch(color=v["color"], label=v["label"]) for v in TYPE_MAP.values()]
    ax.legend(handles=patches, loc="lower left", fontsize=9, framealpha=0.8)
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(5, 80))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        fraction=0.03, pad=0.02, aspect=40)
    cbar.set_label("Conflict duration (years)  —  brighter = longer", fontsize=9)

    os.makedirs("output", exist_ok=True)
    fig.savefig("output/boundary_map.png", dpi=150, bbox_inches="tight")
    print("Map saved: output/boundary_map.png")
    plt.show()

def main():
    os.makedirs("output", exist_ok=True)
    print("Reading shapefile...")
    gdf = gpd.read_file(SHP_PATH)
    print(f"Found {len(gdf)} disputed regions\n")

    records = []
    print(f"{'Region':<28} {'Type':<12} {'Yrs':>4} {'Parties':>8} {'UN res':>7} {'Base Hz':>8} {'Irreg':>7}")
    print("-" * 78)

    for _, row in gdf.iterrows():
        name   = str(row.get("NAME") or row.get("name") or "Unknown")
        rtype  = classify(row)
        coords = get_vertices(row.geometry)
        if len(coords) < 3:
            continue
        extra = get_extra(name)
        irr   = calc_irregularity(coords)
        freqs, noise, vib_rate, vib_depth = data_to_sound_params(coords, extra, irr)
        base_freq = int(freqs[0])
        capped_years = min(extra["conflict_years"], 100)
        tension = min(99, max(0, int(
        extra.get("active_conflict", 0) * 30 +
        extra.get("military_tension", 0) * 30 +
        extra["parties"] * 5 -
        capped_years * 0.1
        )))
        wave      = make_wave(freqs, noise, vib_rate, vib_depth)
        safe_name = name.replace("/", "-").replace(" ", "_")
        write(f"output/{safe_name}.wav", SAMPLE_RATE, wave)

        records.append({
            "name": name, "type": rtype,
            "coords": coords, "freqs": freqs,
            "irregularity": round(irr, 3),
            "base_freq": base_freq,
            "tension": tension,
            "conflict_years": extra["conflict_years"],
            "parties": extra["parties"],
            "un_resolutions": extra["un_resolutions"],
        })

        label = TYPE_MAP[rtype]["label"]
        print(f"{name:<28} {label:<12} {extra['conflict_years']:>4} {extra['parties']:>8} {extra['un_resolutions']:>7} {base_freq:>7} Hz {irr:>7.3f}")

    with open("output/regions.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2, cls=NpEncoder)
    print(f"\nAudio saved to output/ ({len(records)} .wav files)")
    print("Data saved: output/regions.json")
    print("\nDrawing map...")
    draw_map(records)

if __name__ == "__main__":
    main()