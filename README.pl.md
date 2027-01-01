[English](README.md) | Polski

# football-offside

![Symulowany atak: linia spalonego idzie za obroną i robi się czerwona, gdy napastnik ją minie, obok boisko z góry](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/football-offside/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/football-offside/actions/workflows/ci.yml)
[![Licencja: MIT](https://img.shields.io/badge/license-MIT-000080)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)

Program dostaje jedno zdjęcie z meczu, znajduje na nim boisko, rysuje linię spalonego w perspektywie i podaje, o ile centymetrów napastnik ją wyprzedza. Podaje też, jak duży może być błąd tej liczby. Gdy przewaga jest mniejsza od błędu, odpowiedź brzmi `close`, czyli za blisko, żeby rozstrzygnąć.

Wszystko jest tu symulowane albo narysowane, tej wersji nie sprawdzono na żadnym zdjęciu z prawdziwego meczu. W 10 000 symulowanych sytuacji podane były punkty boiska (z błędem 1,5 px), ramki zawodników (z błędem 2 px), drużyny i napastnik. Połowa zmierzonych przewag różni się od prawdy najwyżej o 12 cm, a 95 % najwyżej o 40 cm. Jednoznaczna decyzja była błędna w 17 sytuacjach (0,17 %), a 24 % program zostawił bez rozstrzygnięcia. Pierwsza wersja z czerwca 2026 myliła się w 33 % tych samych sytuacji. Gdy program musi sam znaleźć wszystko na narysowanych obrazach, nie rozstrzyga 86 % z nich.

![Dwa ataki, jeden bez spalonego i jeden ze spalonym, ze zmierzoną przewagą, pasem błędu i prawdziwą przewagą](docs/assets/attack.webp)

Każda klatka tego filmu jest narysowana, a potem oceniona z samych pikseli przez ten sam kod, którego używa `offside check`. Kolorowe słupki na wykresie to zmierzona przewaga z błędem, a czarne punkty to prawda. Drużyny, zawodnicy i stadion są zmyśleni, nie ma tu żadnych zdjęć z prawdziwych meczów.

## Jak dokładne jest jedno zdjęcie

![Błąd przewagi w zależności od kąta kamery i od wielkości zawodników](docs/assets/error.png)

| Kamera, ramki z błędem 2 px, 1920 x 1080 | Mediana błędu | 95 % poniżej |
|---|---:|---:|
| na wysokości linii spalonego | 9 cm | 30 cm |
| 20 stopni z boku | 13 do 14 cm | 39 do 42 cm |
| 50 stopni z boku | 24 cm | 75 do 78 cm |

Nawet przy idealnych ramkach i kamerze stojącej na wysokości linii 95-procentowy błąd wynosi 28 cm. Ramka pokazuje, gdzie człowiek kończy się na zdjęciu, ale nie mówi, czy na jej brzegu jest but, bark czy ręka, a ręce się nie liczą.

Program sam przewiduje błąd dla każdego zdjęcia. Prawda mieściła się w zapowiedzianym pasie 95 % w 93,8 % z 10 000 sytuacji, więc pas jest trochę za wąski. Najmniej pewny jest przy kamerze stojącej na wysokości linii, gdzie prawda mieściła się w nim w około 90 do 92 % sytuacji.

![Ta sama chwila z różnych miejsc na trybunie, błąd rośnie z kątem](docs/assets/seats.webp)

To jest jedna chwila, 40 cm spalonego, widziana z różnych miejsc. Ramki w tym filmie pochodzą z symulacji, a nie z detektora.

## Wtedy i teraz

![Decyzje dobre, nierozstrzygnięte i błędne w pierwszej i w obecnej wersji](docs/assets/decisions.png)

Obie wersje dostały te same ramki, dobrze podzielone drużyny i właściwego napastnika. Pierwsza porównywała środki ramek w pikselach, więc jej linia była na zdjęciu pionowa. To się zgadza tylko wtedy, gdy kamera stoi dokładnie na wysokości linii, a tutaj stoi do 35 stopni z boku. Progi pierwszej wersji są w pikselach, dlatego jej ramki przeskalowano do obrazu o szerokości 1280 px.

## Jak to działa

```mermaid
flowchart LR
    A[zdjęcie] --> B[białe linie]
    B --> C[homografia i jej kowariancja]
    P[wskazane punkty] -.-> C
    A --> D[ramki zawodników i piłki]
    D --> E[drużyny według koloru koszulek]
    C --> F[pozycje w metrach z błędami]
    D --> F
    E --> G[artykuł 11 przepisów]
    F --> G
    G --> H[offside, close, onside, cannot tell]
```

![Szukanie boiska krok po kroku: trawa, białe linie, próby, dopasowane boisko](docs/assets/find_lines.webp)

**Boisko.** Program bierze dwie płaskie i dwie strome białe linie i sprawdza je jako każdą możliwą parę prawdziwych linii boiska. Jedna próba daje cztery przecięcia, a z nich homografię. Próby, które wymagałyby niemożliwej kamery, odpadają, a pozostałe program porównuje z białymi pikselami i najlepszą dopasowuje do nich wszystkich. Na 600 narysowanych obrazach znalazł boisko w 569, w 29 odmówił, a w 2 pomylił się o ponad 50 cm i niczego nie rozstrzygnął. Linia spalonego była przesunięta o 2,5 cm (mediana), w 95 % przypadków o mniej niż 14,0 cm.

**Błąd.** Dopasowanie daje osiem liczb i ich kowariancję. Błąd kamery przesuwa napastnika i obrońcę prawie tak samo, dlatego błąd przewagi jest liczony dla różnicy, a nie dla każdego z nich osobno. Do tego dochodzą brzegi ramek i nieznana część ciała, dopasowana na 4005 symulowanych zawodnikach z innym ziarnem losowym.

**Przepis.** Plik [rule.py](src/offside/rule.py) nic nie wie o zdjęciach. Dostaje przewagi z błędami i sprawdza własną połowę, piłkę i przedostatniego przeciwnika, którym może być także bramkarz. Jeśli dwóch obrońców stoi prawie równo, przewaga musi być wystarczająca nad oboma. Brak piłki daje `cannot tell` tylko wtedy, gdy to ona by rozstrzygała.

**Zawodnicy.** Detektorem może być wszystko, co zwraca ramki. Dołączony detektor szuka na trawie rzeczy, które nie są trawą, i jest przeznaczony do narysowanych obrazów. Do zdjęć służy adapter modeli YOLO w formacie ONNX i drugi dla biblioteki Ultralytics.

Z samych pikseli, z tym prostym detektorem, 600 narysowanych obrazów z sędzią, które pokazują od 30 do 50 m boiska, dało 87 dobrych decyzji, żadnej błędnej i 513 nierozstrzygniętych. Przy tak małej liczbie jednoznacznych decyzji prawdziwy udział błędów może jednak sięgać 3,4 % (granica jednostronna, Clopper-Pearson, 95 %; przedział dwustronny kończy się na 4,2 %). W 84 z tych 87 wypisana przewaga różniła się od prawdy najwyżej o swój błąd. W 263 nierozstrzygniętych ktoś bliżej linii bramkowej jest zasłonięty albo nie należy do żadnej drużyny, na przykład sędzia. W 170 program nikogo nie znalazł przy piłce, więc nie było wiadomo, kto atakuje, a w 31 nie było pewne, kto jest bramkarzem. Wcześniejsze przebiegi na innych obrazach dawały błędne decyzje. Ich przyczyny są usunięte (tabela niżej), a pomiar powtórzono na nowych obrazach.

## Co poszło nie tak i co zmieniłem

| Gdzie | Błąd | Teraz |
|---|---|---|
| czerwiec 2026 | pionowa linia przez środek ramki | linia w perspektywie, najbardziej wysunięty punkt na ziemi |
| czerwiec 2026 | progi 25 i 55 pikseli bez względu na zbliżenie | centymetry i błąd liczony dla każdego zdjęcia |
| czerwiec 2026 | za atakującą uchodziła drużyna najbardziej wysuniętego zawodnika, a gdy na zdjęciu był bramkarz, zwykle jego | drużyna zawodnika przy piłce albo `--team` |
| czerwiec 2026 | piłki nie znaleziono, a wynik i tak mówił o wysokim ryzyku spalonego | `cannot tell` |
| czerwiec 2026 | bramkarz i sędzia trafiali na siłę do jednej z dwóch drużyn | trzeci kolor nie należy do żadnej drużyny, a każda osoba w tym kolorze może być bramkarzem albo sędzią |
| ta wersja | dwóch zawodników w jednej ramce miało pomieszany kolor koszulki, program brał ich za sędziego i pewnie ogłaszał brak spalonego | zasłaniający się zawodnicy blokują decyzję, `tests/test_picture.py` |
| ta wersja | trzech zawodników w jednej ramce: liczył się tylko ten z przodu, choć ten z tyłu był bliżej bramki | ramka sięga tak daleko, jak może stać jej ostatni zawodnik |
| ta wersja | bramkarz wzięty za zawodnika z pola był liczony dwa razy, raz na zdjęciu i raz poza nim | program rozstrzyga osobno dla każdego możliwego bramkarza, na zdjęciu i poza nim, a decyzja jest jednoznaczna tylko wtedy, gdy wszystkie wyniki są takie same |
| ta wersja | sędzia był liczony jako bramkarz albo program nie znalazł bramkarza na tle siatki, a błędna odpowiedź i tak była jednoznaczna | to samo sprawdzenie, a gdy wyniki się różnią, `cannot tell`, `tests/test_last_men.py` |
| ta wersja | białe spodenki na linii boiska znikały razem z farbą, więc program gubił ostatniego obrońcę i nic o tym nie mówił | luka między koszulką a getrami jest wypełniana, a każdy inny kolorowy kawałek od pół metra wysokości liczy się jako zasłonięty zawodnik, chyba że ucina go brzeg obrazu |
| ta wersja | gdy nie było pewne, kto jest bramkarzem, linia przechodziła przez niewłaściwego obrońcę, choć decyzja była dobra | linia dla bramkarza stojącego blisko swojej bramki i dopisek przy decyzji, `tests/test_last_men_2.py` |
| ta wersja | homografia nie ma skali, a kod rysujący oczekiwał metrów, więc linie boiska uchodziły za zawodników | skala jest ustalana przed rysowaniem |

## Uruchomienie

```bash
git clone https://github.com/hapole0n/football-offside
cd football-offside
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
offside simulate --out runs/sim --count 1 --seed 11
offside check runs/sim/scene_00.png --out runs/sim/checked.png
pytest
```

Odpowiedź dla tego obrazu, na którym napastnik jest naprawdę cofnięty o 111 cm względem linii:

```text
onside: two opponents are closer to the goal line or level
104 cm behind the second last opponent, error 34 cm (95 %)
```

Jeśli program nie znajdzie linii, wskaż co najmniej cztery punkty, które nie leżą wszystkie na jednej prostej. Ich nazwy wypisuje `offside points`.

```bash
offside check runs/sim/scene_00.png --points corner-far=814,218 box-front-far=567,264 box-front-near=955,502 area-front-near=1142,382
```

Z modelem YOLO11 wyeksportowanym do ONNX: `pip install -e ".[onnx]"`, a potem `--model yolo11n.onnx`. Opcja `--attack left` jest dla bramki po lewej stronie, a `--boxes plik.json` przyjmuje własne ramki, w których można nazwać bramkarza i sędziego (`"team": "keeper"` albo `"referee"`).

Polecenie `offside study` powtarza wszystkie liczby z tej strony i zapisuje je w [results.json](results.json). Na dwóch współdzielonych rdzeniach trwa to około 20 minut. Notatnik [notebooks/offside.ipynb](notebooks/offside.ipynb) pokazuje jedną sytuację z obrazami.

## Struktura

```text
src/offside/  pitch, camera, calibration, finder (linie), detect, teams, measure (błędy), rule, check, study, wiersz poleceń
              figure, scene, draw: symulowani zawodnicy, sytuacje i obrazy
original/     pierwsza wersja, czerwiec 2026, bez zmian
tests/        przepis, geometria, kowariancja, cała droga od pikseli, liczby z tej strony
tools/        films.py, match.py i make_assets.py rysują obrazy
```

## Ograniczenia

- Program był sprawdzany tylko na obrazach symulowanych i narysowanych. Na zdjęciach z prawdziwych meczów nie był sprawdzany, a z prawdziwym detektorem i prawdziwymi koszulkami wynik będzie gorszy. Adapter ONNX był sprawdzony na małym sztucznym modelu, a nie na YOLO.
- Zdjęcie musi pokazywać moment podania, program go nie szuka.
- Gdy nie jest pewne, kto jest bramkarzem, program podaje decyzję tylko wtedy, gdy każda możliwość prowadzi do tej samej. Linia i przewaga są wtedy liczone dla bramkarza stojącego blisko swojej bramki. Opcja `--unseen` podaje, ilu przeciwników stojących bliżej linii bramkowej niż napastnik jest poza obrazem albo nie zostało znalezionych. Bez niej program zakłada, że brakuje najwyżej jednego, bramkarza.
- Zawodnika uciętego brzegiem obrazu program może nie znaleźć i o tym nie informuje. Gdy nie znajdzie obrońcy stojącego za napastnikiem, decyzja o spalonym jest nadal dobra, ale przewaga może być zawyżona.
- Program ocenia samą pozycję. Nie wie, czy zawodnik bierze udział w grze ani czy piłkę zagrano z rzutu od bramki, z wrzutu albo z rzutu rożnego, przy których spalonego nie ma.
- Nie uwzględnia zniekształceń obiektywu i zakłada boisko 105 x 68 m.
- Przyjmuje, że piłka leży na ziemi.
- Kamera musi stać przy dłuższym boku boiska, a linie muszą być białe na zielonym.

Pomysły na później: rozdzielanie zawodników, którzy się zasłaniają, druga kamera i wykrywanie pozy, żeby znaleźć najbardziej wysuniętą część ciała.

## O projekcie

To mały własny projekt. Pierwsza wersja jest z 14 czerwca 2026: YOLO11n znajdował zawodników i piłkę, algorytm k-średnich dzielił ich na drużyny, a linia przechodziła przez przedostatniego obrońcę. Wszystko poza `original/` powstało w grudniu 2026 i styczniu 2027. Cztery obrazy testowe pierwszej wersji były klatkami z transmisji telewizyjnych, dlatego ich tu nie ma.

Pliki z `original/` trafiły do gita w grudniu 2026, a każdy commit ma datę swoich plików. Wszystko inne ma datę dnia, w którym powstało.

Kod jest na licencji MIT. Biblioteka Ultralytics i jej modele są na licencji AGPL-3.0, więc nie są dołączone i nie są potrzebne. Jeśli zainstalujesz dodatek `yolo` albo użyjesz ich modelu, tej części dotyczy ich licencja. Czcionki w `tools/style/fonts` są na licencji SIL Open Font License.

Filmy w pełnej jakości są w [wydaniu](https://github.com/hapole0n/football-offside/releases/tag/v1.0.0).

Oleh Kropyva, mail@kropyva.com
