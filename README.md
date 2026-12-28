# Wi-Fi Coverage Simulator (Indoor 3D)

Aplikacja desktopowa w języku Python do symulacji propagacji sygnału Wi-Fi (2.4 GHz / 5 GHz) w wielopiętrowym środowisku wewnątrzbudynkowym (indoor 3D) oraz wspomagania optymalnego rozmieszczenia punktów dostępowych (Access Pointów).

## Główne funkcje

- Interaktywny edytor wielopiętrowy 3D (`1–10` kondygnacji, zmienna siatka `6×6` do `60×60`, domyślnie `24×24`) z malowaniem ścian LPM/PPM, zaznaczaniem prostokątów (`Shift`/`Ctrl`) oraz konfiguracją wysokości piętra i materiałów stropów.
- 4 typy materiałów przegród i stropów (`0` powietrze, `1` szkło/G-K, `2` drewno/cegła, `3` beton/żelbet) i gotowe mapy 2D/3D w `data/maps/`.
- Silnik propagacji wewnątrzbudynkowej **COST 231 Multi-Wall (Keenan–Motley 3D)** z algorytmem Bresenhama 3D, tłumieniem stropów, agregacją `MAX` i `SUM` (w skali liniowej mW) oraz automatycznym przydziałem kanałów `{1, 6, 11}` dla 2.4 GHz (kolorowanie grafu kolizji 3D metodą Welsh–Powella).
- Optymalizacja rozmieszczenia nadajników w przestrzeni 3D: algorytm zachłanny (**Greedy**) oraz **Symulowane Wyżarzanie (SA)** z przenoszeniem AP między piętrami, wykresem zbieżności i benchmarkiem.
- 5-kolorowa heatmapa RSSI [dBm] z oznaczeniem ścian (`1–3`), podwójny panel KPI (aktywne piętro + cały budynek), podgląd 3D / przekrój pionowy X–Z, zapis/odczyt JSON (2D i 3D) oraz eksport wyników do CSV.

## Instalacja i uruchomienie

```bash
git clone https://github.com/RonaldKing275/wifi-coverage-simulator.git
cd wifi-coverage-simulator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Uruchomienie aplikacji GUI:

```bash
python -m src.gui.app
```

Uruchomienie wszystkich testów:

```bash
pytest -v
```

## Struktura projektu

- `data/maps/` – gotowe pliki map JSON 2D/3D (`biuro`, `hala`, `mieszkanie`, `zelbet`)
- `src/model/` – kontrakty danych 2D/3D, materiały, walidacja, serializacja JSON (`MapRepository`)
- `src/propagation/` – silnik propagacji 3D `MultiWallEngine`, raytracing 3D (`bresenham_line_3d`), przydział kanałów 3D (`ChannelAssigner`), metryki KPI (`calculate_kpi`)
- `src/optimization/` – algorytmy 3D `GreedyOptimizer`, `SimulatedAnnealingOptimizer` i `BenchmarkRunner`
- `src/gui/` – wielopiętrowy interfejs graficzny Tkinter + Matplotlib i podgląd 3D
- `tests/` – testy jednostkowe, integracyjne i funkcjonalne E2E