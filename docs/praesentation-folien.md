# Drei Folien zu den Snake-KI-Trainings

Die Folien ergänzen die Videos der besten Läufe. Die Zahlen stammen aus dem Experiment `dense-comparison`; die beiden Bewertungssätze auf Folie 2 und 3 sind unterschiedlich und sollten nicht direkt miteinander verwechselt werden.

## Folie 1 – So wurden die Modelle trainiert

**Fünf Verfahren, dieselbe Snake-Umgebung**

- Verfahren: **A2C, A3C, PPO, REINFORCE und NEAT**.
- Alle Modelle erhalten dieselbe grundlegende Spielbeobachtung und wählen zwischen links, geradeaus und rechts.
- Pro Verfahren zwei Varianten: **mit und ohne Nahbereich**. Der Nahbereich ergänzt drei Gefahrensignale für die nächsten Felder geradeaus, links und rechts.
- Trainingsbudget: bei den RL-Verfahren rund **3 Millionen Umgebungsschritte**, bei NEAT **300 Generationen**.
- Während des Trainings wurde regelmäßig auf **20 festen Spielen** bewertet.

**Sprechhinweis:** NEAT-Generationen und RL-Umgebungsschritte messen Unterschiedliches. Das gemeinsame Spiel und die Bewertungen ermöglichen einen Leistungsvergleich, die Budgets sind aber nicht direkt gleichzusetzen.

## Folie 2 – Lernen verläuft nicht immer geradlinig

**Bewertung während des Trainings – jeweils mit Nahbereich**

| Verfahren | Höchster gemessener Durchschnitt | Am Trainingsende | Zeitpunkt des Höchstwerts |
| --- | ---: | ---: | --- |
| A2C | 23,25 | 20,55 | 2,64 Mio. Schritte |
| A3C | 22,40 | 20,05 | ca. 2,23 Mio. Schritte |
| PPO | 24,40 | 22,05 | 2,04 Mio. Schritte |
| REINFORCE | 18,10 | 16,00 | ca. 2,71 Mio. Schritte |
| NEAT | 11,50 | 11,45 | Generation 218 |

**Kernaussage:** Der höchste gemessene Wert lag bei allen fünf Läufen vor dem Trainingsende. Längeres Training bedeutete hier also nicht automatisch einen höheren Bewertungsscore.

**Visualisierungsidee:** Pro Verfahren zwei Balken für Höchstwert und Trainingsende; die Zeitpunkte als kleine Beschriftung ergänzen. Scores sind Mittelwerte über 20 feste Bewertungsspiele, keine Einzelspiel-Rekorde. Der höchste Messpunkt muss nicht als abspielbarer Snapshot vorliegen.

## Folie 3 – Was brachten die Gefahrensignale?

**Separate Testauswertung der ausgewählten Modellstände – je 100 Spiele**

| Verfahren | Ohne Nahbereich: Ø Score | Mit Nahbereich: Ø Score | Bester Test-Score mit Nahbereich |
| --- | ---: | ---: | ---: |
| A2C | 9,90 | **20,78** | 37 |
| PPO | 7,55 | **19,69** | 41 |
| A3C | 4,87 | **17,09** | 28 |
| REINFORCE | 5,29 | **16,44** | 32 |
| NEAT | 5,59 | **8,99** | 19 |

- Mit Nahbereich war der durchschnittliche Testscore in allen fünf Vergleichen höher.
- **A2C** erzielte hier den höchsten Durchschnitt; **PPO** erreichte mit 41 den höchsten Einzelspiel-Score.
- Auch mit Nahbereich blieb der eigene Körper eine zentrale Schwierigkeit: Bei PPO endeten alle 100 Testspiele durch eine Selbstkollision.

**Visualisierungsidee:** Gruppiertes Balkendiagramm für die Durchschnittsscores mit und ohne Nahbereich. Den PPO-Rekord als separate Zahl hervorheben.

**Einordnung:** Je Verfahren und Variante liegt ein Trainingslauf vor. Die getesteten Modellstände stammen aus unterschiedlichen Trainingszeitpunkten; die Unterschiede belegen daher keine allgemeingültige Überlegenheit. Der höchste Wert aus der laufenden Bewertung auf Folie 2 ist nicht derselbe Messwert wie der separate 100-Spiele-Test auf Folie 3.

## Datengrundlage

- Zuordnung der Läufe und Varianten: `experiments/dense-comparison/manifest.json`.
- Bewertungen während des Trainings: `runs/<verfahren>/<lauf>/metrics.jsonl`.
- Separate Testergebnisse und getesteter Modellstand: `runs/<verfahren>/<lauf>/test-evaluation.json`.
- Ein Score entspricht der Anzahl gefressener Nahrung. Die Testspiele nutzen für alle Varianten denselben Test-Seed.
