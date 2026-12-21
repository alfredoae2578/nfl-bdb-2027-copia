import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

np.random.seed(42)
DATOS = Path("data/nfl_bdb_2027/nfl-big-data-bowl-2027")
FIG = Path("figuras_eda_idea2")
FIG.mkdir(exist_ok=True)
VEL_MAX = 12.5  # yardas por segundo; arriba de esto son errores del sensor

AZUL, AZUL_CLARO, GRIS, TEXTO = "#1d3f6e", "#9dbce8", "#a3acb8", "#1b2430"
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a94a3", "axes.labelcolor": TEXTO, "xtick.color": TEXTO, "ytick.color": TEXTO,
    "figure.dpi": 150, "savefig.bbox": "tight",
})
cifras = {}


def guardar(fig, nombre):
    fig.savefig(FIG / nombre, dpi=200)
    plt.close(fig)


# 1. Archivos del dataset
archivos = {}
for f in ["players", "combine_results", "combine_tracking", "player_career_successes", "player_play", "games"]:
    with open(DATOS / f"{f}.csv", "rb") as h:
        archivos[f] = sum(1 for _ in h) - 1
for anio in [2023, 2024, 2025]:
    with open(DATOS / f"game_tracking_{anio}.csv", "rb") as h:
        archivos[f"game_tracking_{anio}"] = sum(1 for _ in h) - 1
cifras["archivos"] = archivos

players = pd.read_csv(DATOS / "players.csv")
combine = pd.read_csv(DATOS / "combine_results.csv")
games = pd.read_csv(DATOS / "games.csv")
cifras["jugadores"] = len(players)
cifras["no_elegidos"] = int(players["draft_round"].isna().sum())
cifras["por_generacion"] = players["draft_year"].value_counts().sort_index().to_dict()
cifras["partidos_por_tipo"] = games["season_type"].value_counts().to_dict()

# 2. Posiciones: etiqueta fina del roster contra grupo del Combine
fina = players["nfl_position"].value_counts()
grupo = combine["combine_position"].value_counts()
cifras["nfl_position"] = fina.to_dict()
cifras["combine_position"] = grupo.to_dict()
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [17, 7]})
colores = [AZUL if v >= 30 else GRIS for v in fina.values]
a.bar(fina.index, fina.values, color=colores)
a.axhline(30, color="#b3261e", linewidth=1, linestyle="--")
a.text(len(fina) - 0.5, 32, "30 jugadores", ha="right", fontsize=8, color="#b3261e")
a.set_title("Por posición del roster (nfl_position)")
a.set_ylabel("Jugadores")
a.tick_params(axis="x", rotation=60, labelsize=8)
b.bar(grupo.index, grupo.values, color=AZUL)
b.axhline(30, color="#b3261e", linewidth=1, linestyle="--")
b.set_title("Por grupo del Combine")
for i, v in enumerate(grupo.values):
    b.text(i, v + 2, str(v), ha="center", fontsize=8)
for i, v in enumerate(fina.values):
    a.text(i, v + 1.5, str(v), ha="center", fontsize=7)
guardar(fig, "01_posiciones.png")

# 3. Datos faltantes en las pruebas del Combine
pruebas = ["combine_height", "combine_weight", "ten_yd_split", "forty", "vertical", "broad_jump",
           "short_shuttle", "bench_reps", "three_cone", "ngs_athleticism_score", "ngs_final_score"]
faltan = (combine[pruebas].isna().mean() * 100).sort_values()
cifras["faltantes"] = faltan.round(1).to_dict()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(faltan.index, faltan.values, color=[AZUL if v < 50 else GRIS for v in faltan.values])
for i, v in enumerate(faltan.values):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlim(0, 80)
ax.set_xlabel("% de jugadores sin el dato")
ax.set_title("Datos faltantes en combine_results")
guardar(fig, "02_faltantes.png")

# 4. Sensor del Combine en la carrera de 40 yardas
sensor = pd.read_csv(DATOS / "combine_tracking.csv", usecols=["nfl_id", "drill_name", "s", "event_id"])
cuarenta = sensor[sensor["drill_name"] == "FORTY_YARD_DASH"]
cifras["sensor_40_cuadros"] = len(cuarenta)
cifras["sensor_40_jugadores"] = int(cuarenta["nfl_id"].nunique())
cifras["sensor_40_intentos"] = int(cuarenta["event_id"].nunique())
cifras["sensor_40_sobre_max"] = int((cuarenta["s"] > VEL_MAX).sum())
cifras["sensor_40_vel_max_cruda"] = round(float(cuarenta["s"].max()), 1)
maximos_crudos = cuarenta.groupby("nfl_id")["s"].max()
cifras["jugadores_con_maximo_imposible"] = int((maximos_crudos > VEL_MAX).sum())
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.hist(maximos_crudos.clip(upper=27), bins=60, color=AZUL)
ax.axvline(VEL_MAX, color="#b3261e", linestyle="--", linewidth=1)
ax.text(VEL_MAX + 0.2, ax.get_ylim()[1] * 0.85, "Límite: 12.5 yd/s", color="#b3261e", fontsize=8)
ax.set_xlabel("Velocidad máxima registrada en la carrera de 40 (yardas por segundo)")
ax.set_ylabel("Jugadores")
ax.set_title("Velocidad máxima por jugador antes de limpiar el sensor")
guardar(fig, "03_sensor_crudo.png")

vel_combine = cuarenta[cuarenta["s"] <= VEL_MAX].groupby("nfl_id")["s"].max().rename("vel_combine")
cifras["con_vel_combine"] = len(vel_combine)

# 5. Velocidad en partido: máxima por jugador y partido de temporada regular
pedazos = []
for anio in [2023, 2024, 2025]:
    for trozo in pd.read_csv(DATOS / f"game_tracking_{anio}.csv", usecols=["game_id", "nfl_id", "s"], chunksize=3_000_000):
        trozo = trozo[trozo["s"] <= VEL_MAX]
        pedazos.append(trozo.groupby(["nfl_id", "game_id"])["s"].max())
vel_partido = pd.concat(pedazos).groupby(level=[0, 1]).max().rename("vel_partido").reset_index()
jugadas = pd.read_csv(DATOS / "player_play.csv", usecols=["game_id", "nfl_id"])
jugadas = jugadas.merge(games[["game_id", "season_type"]], on="game_id")
jugadas = jugadas[jugadas["season_type"] == "REG"]
por_partido = jugadas.groupby(["nfl_id", "game_id"]).size().rename("jugadas").reset_index()
vel_partido = vel_partido.merge(por_partido, on=["nfl_id", "game_id"])
vel_partido = vel_partido[vel_partido["jugadas"] >= 10]

GRUPOS = {"WR": "Receptores", "TE": "Alas cerradas", "CB": "Defensivos de pase", "SS": "Defensivos de pase",
          "FS": "Defensivos de pase", "DB": "Defensivos de pase", "DE": "Línea defensiva", "DT": "Línea defensiva",
          "NT": "Línea defensiva", "OLB": "Línea defensiva", "ILB": "Línea defensiva", "MLB": "Línea defensiva",
          "T": "Línea ofensiva", "G": "Línea ofensiva", "C": "Línea ofensiva"}
idea2 = vel_partido.groupby("nfl_id")["vel_partido"].agg(["median", "size"]).rename(columns={"median": "vel_tipica", "size": "partidos"})
cifras["con_algun_partido"] = int(idea2.index.nunique())
idea2 = idea2[idea2["partidos"] >= 5].join(vel_combine, how="inner").reset_index()
idea2 = idea2.merge(players[["nfl_id", "nfl_position", "draft_year", "draft_round"]], on="nfl_id")
idea2["grupo"] = idea2["nfl_position"].map(GRUPOS)
idea2 = idea2.dropna(subset=["grupo"])
idea2["uso"] = idea2["vel_tipica"] / idea2["vel_combine"] * 100
cifras["muestra_final"] = len(idea2)
cifras["muestra_por_grupo"] = idea2["grupo"].value_counts().to_dict()

# Embudo de la muestra
pasos = [("Jugadores en el dataset", len(players)), ("Con carrera de 40 válida en el sensor", len(vel_combine)),
         ("Con 5 o más partidos de 10+ jugadas", len(idea2))]
fig, ax = plt.subplots(figsize=(8, 2.2))
ax.barh([p[0] for p in pasos][::-1], [p[1] for p in pasos][::-1], color=[AZUL, AZUL_CLARO, GRIS])
for i, (_, v) in enumerate(pasos[::-1]):
    ax.text(v + 5, i, str(v), va="center", fontsize=9)
ax.set_xlim(0, 600)
ax.set_title("De 510 jugadores a la muestra de la idea 2")
ax.spines["bottom"].set_visible(False)
ax.set_xticks([])
guardar(fig, "04_embudo.png")

# 6. Distribuciones de las dos velocidades
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
a.hist(idea2["vel_combine"], bins=25, color=AZUL)
a.axvline(idea2["vel_combine"].median(), color="#b3261e", linestyle="--", linewidth=1)
a.set_title("Velocidad máxima en el Combine")
a.set_xlabel("Yardas por segundo")
a.set_ylabel("Jugadores")
b.hist(idea2["vel_tipica"], bins=25, color=AZUL_CLARO, edgecolor=AZUL, linewidth=0.4)
b.axvline(idea2["vel_tipica"].median(), color="#b3261e", linestyle="--", linewidth=1)
b.set_title("Velocidad típica en partido")
b.set_xlabel("Yardas por segundo")
guardar(fig, "05_velocidades.png")
cifras["vel_combine_mediana"] = round(float(idea2["vel_combine"].median()), 2)
cifras["vel_tipica_mediana"] = round(float(idea2["vel_tipica"].median()), 2)

# 7. Porcentaje de uso por grupo
orden = idea2.groupby("grupo")["uso"].median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(8, 3.4))
datos = [idea2.loc[idea2["grupo"] == g, "uso"] for g in orden]
cajas = ax.boxplot(datos, vert=False, widths=0.55, patch_artist=True, showfliers=True,
                   medianprops=dict(color="#b3261e", linewidth=1.5), flierprops=dict(marker="o", markersize=3, markerfacecolor=GRIS, markeredgecolor=GRIS))
for c in cajas["boxes"]:
    c.set(facecolor=AZUL_CLARO, edgecolor=AZUL)
ax.set_yticks(range(1, len(orden) + 1), [f"{g} (n={len(d)})" for g, d in zip(orden, datos)])
for i, d in enumerate(datos, start=1):
    ax.text(d.median(), i + 0.36, f"{d.median():.0f}%", ha="center", fontsize=8, color="#b3261e")
ax.set_xlabel("% de su velocidad del Combine que alcanza en un partido típico")
ax.set_title("Velocidad usada en partido, por grupo de posición")
guardar(fig, "06_uso_por_grupo.png")
cifras["uso_mediana_por_grupo"] = idea2.groupby("grupo")["uso"].median().round(1).to_dict()
q1, q3 = idea2["uso"].quantile([0.25, 0.75])
cifras["uso_atipicos"] = int(((idea2["uso"] < q1 - 1.5 * (q3 - q1)) | (idea2["uso"] > q3 + 1.5 * (q3 - q1))).sum())
cifras["uso_sobre_100"] = int((idea2["uso"] > 100).sum())

# 8. Relación entre la velocidad del Combine y la de partido
corredores = idea2[idea2["grupo"].isin(["Receptores", "Defensivos de pase"])]
rapida = corredores["vel_combine"] >= corredores["vel_combine"].median()
cifras["corredores_n"] = len(corredores)
cifras["rapida_mediana"] = round(float(corredores.loc[rapida, "vel_tipica"].median()), 2)
cifras["lenta_mediana"] = round(float(corredores.loc[~rapida, "vel_tipica"].median()), 2)
cifras["rapida_lenta_p"] = round(float(mannwhitneyu(corredores.loc[rapida, "vel_tipica"], corredores.loc[~rapida, "vel_tipica"]).pvalue), 4)
cifras["corr_corredores"] = round(float(spearmanr(corredores["vel_combine"], corredores["vel_tipica"]).statistic), 2)
cifras["corr_por_grupo"] = {g: [round(float(spearmanr(d["vel_combine"], d["vel_tipica"]).statistic), 2),
                                round(float(spearmanr(d["vel_combine"], d["vel_tipica"]).pvalue), 4), len(d)]
                            for g, d in idea2.groupby("grupo")}
fig, ax = plt.subplots(figsize=(8, 4))
otros = idea2[~idea2.index.isin(corredores.index)]
ax.scatter(otros["vel_combine"], otros["vel_tipica"], s=14, color=GRIS, alpha=0.7, label="Línea ofensiva, línea defensiva y alas cerradas")
ax.scatter(corredores["vel_combine"], corredores["vel_tipica"], s=16, color=AZUL, alpha=0.85, label="Receptores y defensivos de pase")
z = np.polyfit(corredores["vel_combine"], corredores["vel_tipica"], 1)
xs = np.linspace(corredores["vel_combine"].min(), corredores["vel_combine"].max(), 50)
ax.plot(xs, np.polyval(z, xs), color=AZUL, linewidth=1.2)
ax.set_xlabel("Velocidad máxima en el Combine (yd/s)")
ax.set_ylabel("Velocidad típica en partido (yd/s)")
ax.set_title("Cada punto es un jugador")
ax.legend(fontsize=8, frameon=False, loc="upper left")
guardar(fig, "07_combine_vs_partido.png")

# 9. Estabilidad entre generaciones
estab = idea2.pivot_table(index="grupo", columns="draft_year", values="uso", aggfunc="median").loc[orden]
cuenta = idea2.pivot_table(index="grupo", columns="draft_year", values="uso", aggfunc="size").loc[orden]
cifras["uso_por_generacion"] = {g: {int(k): round(float(v), 1) for k, v in fila.items()} for g, fila in estab.iterrows()}
cifras["n_por_generacion"] = {g: {int(k): int(v) for k, v in fila.items() if not pd.isna(v)} for g, fila in cuenta.iterrows()}
fig, ax = plt.subplots(figsize=(8, 3.2))
anchos = 0.26
tonos = {2023: AZUL, 2024: AZUL_CLARO, 2025: GRIS}
for j, anio in enumerate(estab.columns):
    ax.barh(np.arange(len(orden)) + (j - 1) * anchos, estab[anio].values, height=anchos, color=tonos[anio], label=str(anio))
ax.set_yticks(range(len(orden)), orden)
ax.set_xlim(50, 95)
ax.set_xlabel("Mediana del % de velocidad usada")
ax.set_title("El patrón se repite en cada generación del Draft")
ax.legend(frameon=False, fontsize=8, loc="lower right")
guardar(fig, "08_generaciones.png")

Path("cifras_eda_idea2.json").write_text(json.dumps(cifras, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
idea2.to_csv("tabla_idea2.csv", index=False)
print(json.dumps(cifras, ensure_ascii=False, indent=1, default=str))
