# Snake AI

Gemeinsame, headless Snake-Simulation, auf der fünf Verfahren trainiert und
verglichen werden: **NEAT, REINFORCE, A2C, A3C und PPO**. Alle sehen dieselbe
Beobachtung, wählen aus denselben relativen Aktionen (links, geradeaus, rechts)
und werden auf denselben festen Bewertungsspielen gemessen. Planung und
Entscheidungen liegen im Seminar-Vault (`../Presentation/`).

Status: Proof of Concept im Umbau (Branch `feature/shared-simulation`). Alle
fünf Trainer und die Demo laufen; Replays fehlen noch.

## Installation

Benötigt [uv](https://docs.astral.sh/uv/) und Python 3.14.

```bash
uv sync                    # Laufzeit + Entwicklungswerkzeuge
uv sync --extra render     # zusätzlich pygame-ce für Fenster
```

PyTorch kommt als CUDA-Build (etwa 5 GB). Die kleinen Netze trainieren auf
der CPU schneller; siehe `docs/performance.md`.

## Benutzung

```bash
uv run snake-ai play                       # selbst spielen: Pfeiltasten/A-D, R neu, Esc
uv run snake-ai train ppo                  # ppo | a2c | a3c | reinforce | neat
uv run snake-ai evaluate runs/<verfahren>/<lauf>/snapshots/<stand>
uv run snake-ai watch runs/<verfahren>/<lauf>/snapshots/<stand>
uv run snake-ai demo                       # alle fünf Verfahren nebeneinander
```

### Demo

`demo` zeigt NEAT, REINFORCE, A2C, A3C und PPO nebeneinander. Alle Felder
spielen dasselbe Spiel; die Spiele sind die festen Bewertungsspiele aus
`configs/evaluation.toml`, damit das Bild zu den Bewertungszahlen passt. Sind
alle Felder fertig, geht es nach zwei Sekunden mit dem nächsten Spiel weiter.

**Auswahl der Läufe:** Ohne `--runs` sucht `demo` nach `runs/` und
`experiments/*/runs/`. Gibt es mehrere, fragt es im Terminal, welche gezeigt
werden sollen, benannt nach dem Trainingsbudget aus der `config.json` der Läufe:

```text
Which runs should the demo show?
  1) 3M steps / 300 generations    (10 runs, runs)
  2) 10M steps / 1000 generations  (15 runs, experiments/long-comparison/runs)
Choice [1]:
```

Enter nimmt `runs/`. Mit `--runs <ordner>` oder ohne interaktives Terminal
wird nicht gefragt (Standard dann `runs/`).

Pro Verfahren wird der neueste Lauf genommen, dessen Snapshots zur aktuellen
Spielkonfiguration und Beobachtungsversion passen. Ältere oder inkompatible
Läufe werden mit Hinweis übersprungen; fehlt ein Verfahren, bleibt sein Feld
leer und ist beschriftet.

| Taste | Wirkung |
| --- | --- |
| ←/→ | früherer/späterer Snapshot im markierten Feld; das Spiel startet dort neu |
| 1–5, Tab | Feld markieren |
| N/P | nächstes/vorheriges Bewertungsspiel für alle Felder |
| R | aktuelles Spiel neu starten |
| Leertaste | Pause |
| +/− | Geschwindigkeit verdoppeln/halbieren |
| Esc | beenden |

Optionen: `--runs <ordner>` (Laufordner ohne Rückfrage), `--start first|last|best` (Startstand pro Feld; `best` = höchster
Bewertungsmittelwert, gesucht über alle passenden Läufe des Verfahrens, nicht nur
den neuesten), `--best-games` (siehe unten), `--run ppo=runs/ppo/<lauf>` (bestimmten Lauf nehmen,
wiederholbar), `--methods neat,ppo` (Auswahl und Reihenfolge), `--game 3`,
`--fps`, `--cell-size`.

**Bestenliste statt fairer Vergleich:** Mit

```bash
uv run snake-ai demo --start best --best-games
```

spielt jedes Verfahren seinen besten Stand (über alle Läufe) und davon sein
**bestes** der 20 Bewertungsspiele; N/P gehen zum zweit-, drittbesten usw.
Jedes Feld spielt dabei ein eigenes Spiel (Titel: „game 7/20“), deshalb ist das
eine Highlight-Rolle, kein Vergleich auf gleichen Spielen. Beim Start und nach
einem Snapshot-Wechsel werden die 20 Spiele einmal im Hintergrund durchgespielt,
um die Reihenfolge zu bestimmen.

`train` läuft ohne Fenster. Jeder Lauf legt unter
`runs/<verfahren>/<zeit>_<id>/` ab:

- `config.json`: effektive Konfiguration (Spiel, Beobachtung, Training, Bewertung)
- `versions.json`: Python, Bibliotheken, Simulations- und Beobachtungsversion, Git-Commit
- `metrics.jsonl`: Bewertungen und Trainingskennzahlen zu regelmäßigen Messpunkten
- `training.jsonl`: jedes abgeschlossene Trainingsspiel; A3C speichert je Worker eine Datei
- `evaluation-games.jsonl`: jedes einzelne Spiel der festen Bewertungen
- `snapshots/<einheit>_<fortschritt>/`: Modell und `meta.json`

Fortschritt zählt bei RL in Environment Steps und bei NEAT in Generationen.
Die Zahlen sind nicht direkt vergleichbar.

## Konfiguration

| Datei | Inhalt |
| --- | --- |
| `configs/game.toml` | Spielregeln: Feldgröße, Startlänge, Energie, Rewards |
| `configs/evaluation.toml` | feste Bewertungsspiele, für alle Verfahren gleich |
| `configs/ppo.toml`, `a2c.toml` | Stable-Baselines3-Training und Hyperparameter |
| `configs/reinforce.toml` | REINFORCE (PyTorch) |
| `configs/neat.toml`, `neat.ini` | NEAT-Lauf und neat-python-Einstellungen |
| `configs/a3c.toml` | A3C (PyTorch-Multiprocessing) |

Die Anzahl der Worker und Threads ist pro Verfahren einstellbar. Vorgabe ist
höchstens 80 % CPU-Last auf dem Trainingsrechner.

## Aufbau

```
src/snake_ai/
  core/        Regeln, Zustand, Beobachtung; keine Grafik- oder ML-Importe
  envs/        Gymnasium-Adapter
  trainers/    sb3 (PPO, A2C), reinforce, neat_trainer, a3c, networks
  render/      pygame-Ansicht, liest nur den Zustand
  demo.py      Demo-Modell: Snapshot-Auswahl, gemeinsame Spiele (ohne pygame)
  evaluation.py, runs.py, settings.py, policies.py, cli.py
```

## Entwicklung

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```

Die Tests prüfen gezielt Spielregeln, das Beobachtungsformat und für jeden
Trainer die Kette Training → Snapshot → Laden → Bewertung.

### Ergebnisse im Dashboard ansehen

```bash
uv run snake-ai dashboard
```

Im Browser `http://127.0.0.1:8765` öffnen. Das Dashboard durchsucht das
Projektverzeichnis nach gespeicherten `metrics.jsonl`-Dateien. Links können
beliebige Läufe ausgewählt und nach Verfahren und Nahbereich gefiltert werden;
„Neueste je Verfahren“ wählt den jeweils neuesten gefundenen Lauf. Kennzahl und
X-Achse lassen sich im Diagramm ändern. Die Tabelle zeigt alle Bewertungspunkte oder den besten gespeicherten
Modellstand (nach durchschnittlichem Bewertungsscore) beziehungsweise den
letzten gespeicherten Modellstand je ausgewähltem Lauf. Ein Klick auf eine Zeile zeigt Kennzahlen, einzelne Bewertungsspiele und
die Konfiguration. Die aktuell angezeigte Zusammenfassung beziehungsweise Seite kann als CSV exportiert werden. „Aktualisieren“
liest die Daten erneut ein, auch während eines Trainings. Diagramme lassen sich
zoomen und verschieben; ein Hinweis am Punkt zeigt Lauf, Fortschritt und Wert.

NEAT-Generationen und RL-Umgebungsschritte erscheinen auf getrennten
Diagrammen. Vergleiche nur Läufe mit passenden Spiel- und
Bewertungsbedingungen. Angezeigt werden gespeicherte Messwerte; separate
Auswertungen, die nicht in den Laufdateien gespeichert wurden, fehlen.
Das Dashboard spielt die Modelle nicht selbst ab; dafür gibt es `demo` und
`watch`. Mit Strg+C wird der lokale Server beendet.

Andere Verzeichnisse können explizit angegeben werden (mehrfach möglich):

```bash
uv run snake-ai dashboard --root runs --root experiments --port 8765
```

Trainingsspiele werden einzeln in `training.jsonl` (bei A3C pro Worker)
gespeichert: Score, Schritte, Reward und Endgrund. Das Dashboard kann diese
Einzelwerte oder Mittelwerte über 20, 100 oder 500 Spiele anzeigen. Einzelwerte
werden seitenweise mit jeweils 5.000 Spielen pro Lauf geladen. Bei NEAT
werden zusätzlich Generation, Genom und Spiel-Seed gespeichert. Die X-Achse
zeigt bei NEAT die Generation; viele Spiele derselben Generation haben daher
denselben X-Wert. Die gespeicherten Rohdaten bleiben unverändert.

Daneben werden Modelle separat bewertet: alle 10.000 Umgebungsschritte
beziehungsweise nach jeder NEAT-Generation auf den festen Bewertungsspielen.
Modell-Snapshots werden seltener gespeichert (`snapshot_every`); ein besonders
guter Bewertungspunkt muss daher nicht als abspielbares Modell vorliegen.
Für Trainingsspiele und Bewertungen gelten unterschiedliche Bedingungen;
sie sollten nicht als gleichartige Messwerte interpretiert werden.
Bestehende Läufe enthalten keine nachträglich erfundenen Einzelspiele.
