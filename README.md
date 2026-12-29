# Objektdetektion in Wärmebildern – FLIR ADAS

Vergleich von YOLOv3, YOLOv8 und Faster R-CNN auf thermischen Verkehrsbildern. Das Gruppenprojekt entstand im Masterstudiengang Angewandte Informatik an der Hochschule Worms (2026).

## Fragestellung

Wie unterscheiden sich einstufige und zweistufige Objektdetektoren bei der Erkennung von Personen, Fahrrädern und Autos anhand thermischer Bilder? Untersucht wurden Detektionsgüte und Inferenzgeschwindigkeit.

## Vorgehen

- Exploration des FLIR-ADAS-Datensatzes und Auswertung der COCO-ähnlichen Annotationen
- Aufteilung in Trainings-, Validierungs- und Testdaten (70/15/15, Seed 42)
- Implementierung der Datenpipeline mit PyTorch und TorchVision; Konvertierung der Annotationen für YOLO
- Fine-Tuning von Faster R-CNN (ResNet-50-FPN), YOLOv8n und YOLOv3 mit jeweils 20 Epochen
- Vergleich anhand von mAP, Precision/Recall, Inferenzzeiten, Konfusionsmatrizen und qualitativen Beispielen

## Ergebnisse des ursprünglichen Experiments

Die folgenden Zahlen stammen aus den gespeicherten Testausgaben des ursprünglichen Notebooks. Es handelt sich nicht um neu reproduzierte Messwerte.

| Modell | mAP@0,50 | mAP@0,50:0,95 | Precision | Recall | ms/Bild* |
|---|---:|---:|---:|---:|---:|
| Faster R-CNN | 84,16 % | – | – | – | 24,98 |
| YOLOv8 | 83,56 % | 53,71 % | 85,26 % | 75,83 % | 7,98 |
| YOLOv3 | 85,10 % | 55,80 % | 83,88 % | 80,59 % | 14,92 |

In diesem Lauf erzielte YOLOv3 die höchste mAP@0,50, während YOLOv8 im notebookinternen Geschwindigkeitsvergleich die geringste mittlere Zeit pro Bild aufwies.

\* Die Zeitmessungen unterscheiden sich hinsichtlich ihrer Implementierung und Messbedingungen. Sie sind als indikative Werte dieses Experiments zu verstehen und nicht als allgemeingültiger Hardware-Benchmark. Für die Detektionsgüte ist außerdem zu beachten, dass die Bildaufteilung zufällig erfolgte; bei aufeinanderfolgenden Videoaufnahmen ist eine Aufteilung nach Sequenzen für eine belastbare Bewertung sinnvoll. Fehlende Bilder werden im ursprünglichen Loader durch Platzhalter ersetzt bzw. bei der YOLO-Konvertierung übersprungen; für erneute Experimente sollte der Datensatz vollständig bereitstehen.

## Ausführung

1. Python-Umgebung einrichten (ursprünglicher Lauf: Python 3.13.5, PyTorch 2.9.1 mit CUDA 12.8 und Ultralytics 8.3.235). Eine kompatible PyTorch/CUDA-Installation für die eigene Hardware verwenden.
2. Abhängigkeiten installieren:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. FLIR-ADAS-Datensatz separat aus einer berechtigten Quelle beziehen. Erwartete Struktur:

   ```text
   data/
     FLIR_ADAS_1_3/
       video/
         thermal_annotations.json
         ...
   ```

   Alternativ kann das Wurzelverzeichnis über die Umgebungsvariable `FLIR_DATASET_DIR` angegeben werden.

4. Jupyter starten, `flir_detection.ipynb` öffnen und die Zellen in Reihenfolge ausführen.

   ```bash
   jupyter lab
   ```

   Eine GPU ist für das Training empfehlenswert. Die Modelle benötigen beim ersten Lauf ggf. einen Download der vortrainierten Gewichte. Datensatz, Gewichte und erzeugte Ausgaben sind nicht Bestandteil dieses Repositories.

## Projektstruktur

- `flir_detection.ipynb`: ursprüngliche Experimentpipeline, für die Veröffentlichung bereinigt
- `requirements.txt`: verwendete Python-Abhängigkeiten
- `.gitignore`: schließt Daten, Modellgewichte, lokale Umgebungen und erzeugte Ergebnisse aus

## Autorenschaft

Gemeinsames Studienprojekt von **Elom Akakpovi, Esdras Batha und Junior Fomba**. Die dargestellten Ergebnisse und die Pipeline sind ein Gemeinschaftswerk. Die Version für das Portfolio enthält keine personenbezogenen Matrikelnummern, internen Datenpfade oder Bildausgaben des Datensatzes.

## Hinweise zur Veröffentlichung und Reproduzierbarkeit

Die Ausgaben wurden entfernt, lokale Datenpfade durch eine konfigurierbare Datenquelle ersetzt und die Schlüssel für die YOLO-mAP@0,50-Auswertung an die protokollierten Ergebnisfelder angepasst. Die Trainingslogik und archivierten Ergebniswerte stammen aus dem ursprünglichen Projekt. Der bereinigte Notebook-Code wurde syntaktisch überprüft, aber das vollständige Training nicht erneut ausgeführt.

Der FLIR-Datensatz und Modellgewichte unterliegen ihren jeweiligen Nutzungsbedingungen und werden hier nicht mitverteilt.
