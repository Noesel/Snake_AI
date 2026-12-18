# NEAT-Benchmark

Ausführen im Projektverzeichnis mit Zugriff auf GPU und Multiprocessing:

```bash
.venv/bin/python benchmarks/neat_benchmark.py --generations 5
```

Der Benchmark gibt JSON-Zeilen aus und verwendet temporäre Laufverzeichnisse, die nach jeder CPU-Messung entfernt werden. Standardmäßig misst er Populationen 256, 1.024 und 2.048 mit je 5 und 20 Spielen pro Genom. Mit `--gpu-only` oder `--training-only` kann ein Teil separat ausgeführt werden; `--populations`, `--episodes`, `--generations`, `--workers` und `--iterations` ändern die Einstellungen.

## Erste Messung: 29. November 2026

CPU: vollständiges aktuelles NEAT-Training mit 24 Workern und 20 festen Bewertungsspielen je Generation; fünf Generationen, Seed 0. Wandzeit umfasst auch Prozessstart, Evolution, Bewertung und Schreiben temporärer Dateien. Je Kombination wurde einmal gemessen. Kurze frühe Läufe sagen nicht zuverlässig voraus, wie schnell spätere Generationen mit anderen Netzstrukturen und Spiellängen sind.

| Population | Spiele pro Genom | Gesamtzeit für 5 Generationen | Simulierte Trainingsschritte |
|---:|---:|---:|---:|
| 256 | 5 | 2,98 s | 376.780 |
| 256 | 20 | 4,75 s | 1.397.407 |
| 1.024 | 5 | 10,74 s | 1.455.933 |
| 1.024 | 20 | 17,81 s | 5.706.241 |
| 2.048 | 5 | 21,34 s | 2.992.906 |
| 2.048 | 20 | 36,15 s | 11.630.140 |

GPU: RTX 5090, PyTorch 2.15.0+cu132. Synthetische, dichte 110→3-Netze ohne versteckte Knoten mit tanh und Aktionsauswahl. Die Gewichte und Beobachtungen liegen bereits auf der GPU und werden 500-mal wiederverwendet; nach Warm-up wird synchronisiert. Jeder Batch enthält die angegebene Anzahl Genome × Spiele.

| Population | Spiele pro Genom | Batchgröße | Mikrosekunden pro Batch |
|---:|---:|---:|---:|
| 256 | 5 | 1.280 | 20,97 |
| 256 | 20 | 5.120 | 19,89 |
| 1.024 | 5 | 5.120 | 20,78 |
| 1.024 | 20 | 20.480 | 39,81 |
| 2.048 | 5 | 10.240 | 19,42 |
| 2.048 | 20 | 40.960 | 75,28 |

**Keine CPU-GPU-Gesamtvergleiche aus diesen Tabellen ableiten:** Der GPU-Test enthält weder Snake-Simulation, Datentransfers, evolutionäre Schritte, Logging noch variable Netzwerktopologien oder Veränderungen von Beobachtungen. Er misst kein GPU-NEAT-Training und belegt keinen Trainings-Speedup. Für einen fairen Vergleich ist eine korrekte gebündelte Implementierung der Simulation und der gewachsenen NEAT-Netze nötig; sie muss mit der bestehenden Simulation verglichen und anschließend Ende-zu-Ende gemessen werden.

## Experimenteller GPU-Rollout mit Snake-Simulation

Die frühere Mikrobenchmark-Variante implementierte eine tensorisierte Snake-Simulation und verpackt unterschiedlich gewachsene Feed-forward-Netze mit tanh/Summenaggregation aus neat-python. Diese ursprüngliche Messung umfasste kein NEAT-Trainingsbackend: Reproduktion, Speziesbildung, Trainingsschleife, Schnappschüsse, Checkpoints und Zeitlimit fehlen. Bei dieser Messung nutzte die GPU einen eigenen Zufallsgenerator für gleichverteiltes Futter; identische Seeds erzeugen deshalb nicht dieselben Spiele wie der bestehende Python-Generator. Fitnesswerte und Evolutionsverläufe sind nicht direkt reproduzierbar. Es wird pro Schritt synchronisiert, um das Spielende zu erkennen; das ist ein einfacher Prototyp, keine ausoptimierte Implementierung.

Die Referenztests vergleichen Beobachtungen, Spielzustände, Rewards und Endgründe unter vorgegebenem Futter sowie Netzausgaben für unterschiedlich mutierte Genome mit der bestehenden CPU-Implementierung. Auf CPU und RTX 5090 wurden je 7 Tests bestanden. Das deckt ausgewählte Randfälle ab und ersetzt keine umfassende Validierung oder einen Vergleich ganzer Trainingsergebnisse.

Erste einzelne Messungen auf der RTX 5090, frische Netze der Generation 0, maximal 1.000 Schritte, fünf beziehungsweise 20 Spiele je Genom. Setup verpackt die bereits erzeugte Population und initialisiert die Spiele; Rollout enthält Beobachtung, Netzwerk, Spielregeln und GPU-Synchronisation. Alle Spiele waren beendet. CPU-Initialisierung der Population, vollständige Evolution, feste Bewertung und Speichern sind nicht enthalten.

| Population | Spiele pro Genom | Setup | GPU-Rollout | Simulierte Schritte |
|---:|---:|---:|---:|---:|
| 256 | 5 | 0,622 s | 0,273 s | 46.588 |
| 1.024 | 5 | 1,077 s | 0,270 s | 189.133 |
| 2.048 | 20 | 1,674 s | 0,496 s | 1.450.452 |

Die CPU-Tabelle oben enthält zusätzliche Arbeit und andere Zufallsverläufe; daraus darf kein End-to-End-Speedup abgeleitet werden. Wiederholung und Messung späterer, gewachsener Netze sind nötig.

```bash
.venv/bin/pytest -q benchmarks/test_gpu_prototype.py
.venv/bin/python benchmarks/gpu_rollout_benchmark.py --population 1024 --episodes 5
```

Für GPU-Messungen müssen CUDA und der Treiber für den Prozess zugänglich sein. `--device cpu` erlaubt einen Funktionstest ohne GPU.

## Integrierter CUDA-Trainer: vollständiger Kurzvergleich

Der aktuelle Trainer unterstützt optional `backend = "cuda"` und `gpu_batch_size` in `[train]`. Das CPU-Backend bleibt die Voreinstellung. Die Beispielkonfiguration `benchmarks/neat-cuda.toml` verwendet die bestehende 256er-Population; die Population wird in der referenzierten INI eingestellt. `gpu_batch_size` ist die Anzahl gleichzeitig ausgewerteter Genome, nicht die Populationsgröße.

Der integrierte Auswerter verwendet je Spiel dieselbe Python-Zufallssequenz wie die CPU und synchronisiert zur Futterplatzierung. Float64-Auswertung und unterschiedliche Summationsreihenfolgen garantieren bei nahezu gleichen Aktionswerten dennoch keine identischen Entscheidungen. Ein Test über zwei Generationen verglich die gespeicherten Einzelspiele beider Backends erfolgreich.

Zwei vollständige Generationen, fünf Trainingsspiele pro Genom, Seed 0, CPU mit 24 Workern, RTX 5090, GPU-Batches von 2.048 Genomen. Ein Durchlauf pro Kombination; Gesamtzeit inklusive Prozessstart, Packen, Training, Evolution, laufender Bewertung und Speicherung. Die summierten Trainingsschritte waren in jeder gemessenen Kombination auf CPU und GPU gleich.

| Population | CPU | GPU |
|---:|---:|---:|
| 256 | 1,36 s | 2,72 s |
| 1.024 | 4,50 s | 6,25 s |
| 2.048 | 8,69 s | 11,12 s |
| 8.192 | 34,61 s | 41,23 s |

Ein zusätzlicher Lauf mit 8.192 Genomen in einem GPU-Batch dauerte 39,82 s. Diese kurzen Startgenerationen liefern keinen Beleg für spätere Generationen oder andere Hardware; im vorliegenden Test ist der integrierte CUDA-Trainer langsamer. Genompakete werden je Generation neu gebaut und pro Spielzug wird mit der CPU synchronisiert. Ein umfangreicherer GPU-Umbau wäre nötig, um diesen Overhead zu reduzieren.

```bash
.venv/bin/python benchmarks/neat_benchmark.py --training-only --training-backend cuda --gpu-batch-size 2048 --generations 2 --populations 256 1024 2048 8192 --episodes 5
.venv/bin/snake-ai train neat --config benchmarks/neat-cuda.toml
```

Das CUDA-Backend ist experimentell; der Trainer hat derzeit weder ein automatisches 12-Stunden-Limit noch fortsetzbare Checkpoints für die ganze Population. Gespeicherte Modell-Snapshots erlauben die Auswertung, aber keine Wiederaufnahme der Evolution. Nicht unbeaufsichtigt als 12-Stunden-Lauf starten.
