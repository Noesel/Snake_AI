"""Build an offline interactive comparison from the saved evaluation metrics."""

import argparse
import html
import json
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/dense-comparison/manifest.json"
COLORS = {
    "a2c": "#2a9d8f",
    "a3c": "#f4a261",
    "ppo": "#5b8def",
    "reinforce": "#dd6386",
    "neat": "#a47cf3",
}


def read_run(path: Path, label: str | None = None):
    path = path.resolve()
    config = json.loads((path / "config.json").read_text())
    method = config["method"].lower()
    if method not in COLORS:
        raise ValueError(f"Unbekannte Methode: {method}")
    points = []
    lines = (path / "metrics.jsonl").read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # Only the final line may be an incomplete concurrent write.
            if index == len(lines) - 1:
                continue
            raise
        ev = row.get("evaluation")
        if ev and ev.get("mean_score") is not None:
            points.append((row["progress"], ev["mean_score"], row["unit"], ev["episodes"]))
    if not points:
        raise ValueError(f"Keine Bewertungsmesspunkte in {path}")
    units = {p[2] for p in points}
    if len(units) != 1 or not units <= {"env_steps", "generations"}:
        raise ValueError(f"Unbekannte oder gemischte Fortschrittseinheiten in {path}: {units}")
    local = bool(config["env"]["local_awareness"])
    return {
        "method": method,
        "local": local,
        "path": path,
        "points": points,
        "label": label
        or f"{method.upper()} · {'mit' if local else 'ohne'} Nahbereich · {path.name}",
        "config": config,
    }


def figure(runs, unit, title):
    fig = go.Figure()
    for run in runs:
        pts = run["points"]
        if pts[0][2] != unit:
            continue
        method = run["method"]
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                customdata=[[p[3]] for p in pts],
                name=run["label"],
                mode="lines",
                line={
                    "color": COLORS[method],
                    "width": 2.5,
                    "dash": "solid" if run["local"] else "dash",
                },
                visible=True if run["local"] else "legendonly",
                hovertemplate=(
                    "%{fullData.name}<br>Fortschritt: %{x:,}<br>"
                    "Ø Score: %{y:.2f}<br>Bewertungsspiele: %{customdata[0]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=650,
        margin={"l": 75, "r": 25, "t": 70, "b": 75},
        hovermode="closest",
        legend={"orientation": "h", "y": -0.25},
        xaxis_title="Trainingsschritte" if unit == "env_steps" else "NEAT-Generation",
        yaxis_title="Durchschnittlicher Score (Bewertungsspiele)",
        xaxis={"rangemode": "tozero"},
        yaxis={"rangemode": "tozero"},
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--add-run",
        action="append",
        default=[],
        type=Path,
        help="Zusätzliches Laufverzeichnis; mehrfach möglich",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "presentation/trainingskurven.html")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    runs = [read_run(ROOT / entry["path"]) for entry in manifest]
    known = {r["path"] for r in runs}
    for path in args.add_run:
        run = read_run(path)
        if run["path"] in known:
            raise ValueError(f"Lauf bereits enthalten: {path}")
        runs.append(run)
        known.add(run["path"])
    base = runs[0]["config"]
    mismatches = [
        r
        for r in runs
        if (
            r["config"].get("game") != base.get("game")
            or r["config"].get("evaluation") != base.get("evaluation")
            or r["config"].get("env", {}).get("max_episode_steps")
            != base.get("env", {}).get("max_episode_steps")
        )
    ]
    warning = ""
    if mismatches:
        names = ", ".join(html.escape(r["label"]) for r in mismatches)
        warning = (
            f'<p class="warning">Achtung: Spiel- oder Bewertungsbedingungen abweichend: {names}</p>'
        )
    config = {"responsive": True, "displaylogo": False, "scrollZoom": True}
    rl = pio.to_html(
        figure(runs, "env_steps", "RL-Verfahren · Trainingsverlauf"),
        full_html=False,
        include_plotlyjs=True,
        config=config,
    )
    neat = pio.to_html(
        figure(runs, "generations", "NEAT · Trainingsverlauf"),
        full_html=False,
        include_plotlyjs=False,
        config=config,
    )
    page = f"""<!doctype html><html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Snake AI - Trainingskurven</title><style>
body{{font:16px system-ui,sans-serif;color:#1d2939;background:#f4f7fb;margin:0}}
main{{max-width:1300px;margin:auto;padding:28px}}h1{{margin-bottom:8px}}
.panel{{background:white;border-radius:14px;margin:24px 0;padding:12px 18px;
box-shadow:0 4px 24px #172b4d12}}p{{line-height:1.5}}.warning{{color:#8b2700}}
</style></head><body><main><h1>Snake AI · Trainingskurven</h1>
<p>Bewertung während des Trainings: mittlerer Score auf festen Spielen.
Jede Linie steht für einen Lauf.
<b>Zoom:</b> Bereich ziehen oder Mausrad. <b>Linien:</b> Legende anklicken;
Doppelklick isoliert eine Linie. Doppelklick im Diagramm setzt den Zoom zurück.
Gestrichelt: ohne Nahbereich (anfangs ausgeblendet).
RL und NEAT haben getrennte Fortschrittseinheiten.</p>
{warning}<section class="panel">{rl}</section><section class="panel">{neat}</section>
<p>Momentaufnahme der gespeicherten Messpunkte. Neue Messpunkte erscheinen
nach erneutem Erzeugen der Datei.
Der höchste Bewertungspunkt ist nicht zwangsläufig ein gespeicherter Snapshot.</p>
</main></body></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"{len(runs)} Läufe → {args.output}")


if __name__ == "__main__":
    main()
