# Wi-Fi Coverage Simulator (Indoor)

Aplikacja desktopowa w języku Python do symulacji propagacji sygnału Wi-Fi (2.4 GHz / 5 GHz) w środowisku wewnątrzbudynkowym oraz wspomagania optymalnego rozmieszczenia punktów dostępowych (Access Pointów).

## Główne funkcje

- Interaktywny edytor siatki 2D o zmiennym rozmiarze (`6×6` do `60×60`, domyślnie `24×24`) z malowaniem ścian LPM/PPM oraz zaznaczaniem prostokątów (`Shift`/`Ctrl`).
- 4 typy materiałów (`0` powietrze, `1` szkło/G-K, `2` drewno/cegła, `3` beton/żelbet) i 4 gotowe mapy pięter w `data/maps/`.
- Silnik propagacji wewnątrzbudynkowej **COST 231 Multi-Wall** z algorytmem Bresenhama (2D/3D), agregacją `MAX` i `SUM` (w skali liniowej mW) oraz automatycznym przydziałem kanałów `{1, 6, 11}` dla 2.4 GHz (kolorowanie grafu kolizji).
- Optymalizacja rozmieszczenia nadajników: algorytm zachłanny (**Greedy**) oraz **Symulowane Wyżarzanie (SA)** z wykresem zbieżności i benchmarkiem.
- 5-kolorowa heatmapa RSSI [dBm] z oznaczeniem ścian (`1–3`), panel metryk jakości (KPI) na żywo, zapis/odczyt JSON oraz eksport wyników do CSV.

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

- `data/maps/` – gotowe pliki map JSON (`biuro`, `hala`, `mieszkanie`, `zelbet`)
- `src/model/` – kontrakty danych, materiały, walidacja, serializacja JSON (`MapRepository`)
- `src/propagation/` – silnik propagacji `MultiWallEngine`, raytracing (Bresenham), przydział kanałów (`ChannelAssigner`), metryki KPI
- `src/optimization/` – algorytmy `GreedyOptimizer`, `SimulatedAnnealingOptimizer` i `BenchmarkRunner`
- `src/gui/` – interfejs graficzny Tkinter + Matplotlib
- `tests/` – testy jednostkowe, integracyjne i funkcjonalne