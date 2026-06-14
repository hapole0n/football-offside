# YOLO11n Football Offside-Risk Analyzer

Projekt laczy detekcje YOLO11n z dwoma metodami uczenia nienadzorowanego:

- K-Means - podzial wykrytych zawodnikow na dwie druzyny na podstawie dominujacego koloru koszulki,
- DBSCAN - przestrzenne grupowanie zawodnikow na podstawie ich polozenia na obrazie.

Projekt lokalny w Pythonie do analizy sytuacji spornych pod kątem ryzyka spalonego. Program używa modelu YOLO11n z biblioteki Ultralytics do wykrywania zawodników oraz piłki, a następnie wykonuje prostą analizę geometryczną linii spalonego.

## Ważna uwaga

YOLO11n nie jest modelem, który samodzielnie rozstrzyga przepisy piłkarskie. Model wykrywa obiekty na obrazie. Decyzja `onside`, `borderline` albo `high_risk_offside` jest obliczana później na podstawie:

- wykrytych zawodników,
- przybliżonego podziału zawodników na dwie drużyny,
- kierunku ataku,
- pozycji drugiego od końca obrońcy,
- pozycji potencjalnego odbiorcy podania,
- pozycji piłki, jeżeli została wykryta.

Dlatego projekt należy traktować jako narzędzie analityczne, a nie jako oficjalny system VAR.

## Struktura projektu

```text
football-offside-yolo11n/
  main.py
  requirements.txt
  README.md
  config/
    default.yaml
  data/
    input/
  models/
  runs/
  src/
    offside_analyzer/
      config.py
      detector.py
      io_utils.py
      offside.py
      processor.py
      spatial_clustering.py
      team_classifier.py
      visualization.py
```

## Instalacja w PyCharm

1. Otwórz folder `football-offside-yolo11n` jako projekt.
2. Utwórz środowisko wirtualne Python 3.10 lub nowsze.
3. W terminalu PyCharm zainstaluj zależności:

```powershell
pip install -r requirements.txt
```

4. Włóż zdjęcia albo filmy do folderu:

```text
data/input
```

5. Uruchom analizę:

```powershell
python main.py --source data/input --output runs/test --direction right
```

Przy pierwszym uruchomieniu Ultralytics może pobrać plik `yolo11n.pt`. Jeżeli komputer nie ma internetu, pobierz wagę ręcznie i umieść ją w folderze `models`, a potem uruchom:

```powershell
python main.py --source data/input --output runs/test --model models/yolo11n.pt --direction right
```

## Najważniejsze parametry

```powershell
python main.py --source data/input --output runs/test --direction right --attacking-team auto --attacker-index auto
```

- `--direction right` oznacza, że drużyna atakuje w prawo.
- `--direction left` oznacza, że drużyna atakuje w lewo.
- `--attacking-team auto` wybiera drużynę najbardziej wysuniętego zawodnika.
- `--attacking-team team_a` albo `team_b` pozwala ręcznie poprawić wybór drużyny.
- `--attacker-index auto` wybiera najbardziej wysuniętego atakującego.
- `--attacker-index 7` wskazuje konkretnego zawodnika po numerze widocznym na obrazie wynikowym.
- `--conf 0.35` zwiększa próg pewności detekcji.
- `--frame-step 10` dla filmu analizuje co dziesiątą klatkę.

## Typowy sposób pracy

1. Uruchom program z ustawieniami automatycznymi.
2. Otwórz obraz wynikowy z folderu `runs/test`.
3. Sprawdź numery zawodników `P0`, `P1`, `P2` itd.
4. Jeżeli program wybrał zły kierunek ataku, zmień `--direction`.
5. Jeżeli program wybrał złą drużynę, użyj `--attacking-team team_a` albo `team_b`.
6. Jeżeli program wybrał złego potencjalnego odbiorcę podania, użyj `--attacker-index`.

Przykład poprawionego uruchomienia:

```powershell
python main.py --source data/input/sytuacja_01.jpg --output runs/sytuacja_01 --direction right --attacking-team team_b --attacker-index 5
```

## Wyniki

Program zapisuje:

- obrazy z naniesionymi ramkami detekcji,
- linię drugiego od końca obrońcy,
- obszar ryzyka spalonego,
- etykiety drużyn z K-Means,
- klastry przestrzenne zawodników z DBSCAN,
- plik `summary.csv`,
- plik `summary.json`.

Statusy:

- `onside` - zawodnik prawdopodobnie nie jest na spalonym,
- `borderline` - sytuacja graniczna,
- `high_risk_offside` - wysokie ryzyko spalonego,
- `unknown` - za mało danych do oceny.

## Ograniczenia

Analiza na pojedynczym zdjęciu nie zawsze pozwala poznać dokładny moment podania. YOLO11n może też nie wykryć piłki, szczególnie gdy jest mała, zasłonięta albo rozmyta. Z tego powodu raport powinien opisywać system jako metodę wspomagającą analizę sytuacji, a nie jako pełny automatyczny system sędziowski.

## Źródło modelu

Projekt korzysta z biblioteki Ultralytics i modelu YOLO11n:

https://docs.ultralytics.com/models/yolo11/
