# SIGK – Projekt 3: Rendering neuralny
## Lokalny projekt + trening Google Colab

Projekt realizuje wszystkie wymagania i wskazówki z dostarczonego PDF.

### Zgodność z instrukcją
- **Python + PyTorch:** prosty warunkowy GAN (`Generator` z `Linear -> Upsample + Conv2d`, `Discriminator` konwolucyjny).
- **Scena:** jedna kula (`sphere.obj`), jedno punktowe źródło światła, stała kamera z programu (`[5, 5, 15]` patrząca na `[0, 0, 0]`), brak skalowania i obrotu.
- **Zbiór danych:** `128x128`, `3000` obrazów (`2400` train / `600` test w `dataset/split.json`).
- **Parametry:** pozycja obiektu i światła z `[-20, 20]`, kolor diffuse RGB z `[0, 255]`, shininess z `[3, 20]`; stałe ambient/specular obiektu (`[76,76,76]`, `[255,255,255]`) i światła (`[25,25,25]`, `[255,255,255]`, `[255,255,255]`) w oryginalnym shaderze `phong.frag`.
- **Wskazówka 1 (reprezentacja parametrów):** `utils/config.py` (`encode_condition(..., mode="relative")`, 13 cech) przelicza współrzędne kulki na pozycję na ekranie + głębię oraz wektory względne światła (`light - obj`) i kamery (`camera - obj`) z równania Phonga (dostępny też tryb `--cond-mode raw`).
- **Wskazówki 2–4:** kula losowana w całym polu widzenia kamery (nie zawsze w środku), z odrzuceniem położeń poza frustumem / za kamerą oraz światła wewnątrz kuli (`||light - obj|| > sphere_radius + 0.1`).
- **Spięcie sieci z rendererem:** `renderer/SIGK___Projekt_3/src/neural_window.py` (`NeuralPhongWindow` uruchamiane przez `scripts/run_neural_renderer.py`) renderuje scenę w OpenGL (`PhongWindow`) i równolegle przez sieć PyTorch na tych samych parametrach.
- **Ewaluacja na 600 obrazach:** oficjalny `NVlabs FLIP` (`flip-evaluator`), `LPIPS`, `SSIM`, oraz odległość Hausdorffa na krawędziach `cv2.Canny`.

---

### 1. Instalacja lokalna (Windows, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Przygotowanie danych lokalnie
Generacja podglądu / pełnego zbioru (jeśli jeszcze nie wygenerowany) oraz podziału `train/test`:
```powershell
python scripts\generate_dataset.py --count 3000 --seed 42
python scripts\preview_dataset.py
python scripts\prepare_split.py
```

### 3. Trening na Google Colab (GPU)
1. Prześlij cały folder projektu na Google Drive do `Mój dysk/SIGK3` (`dataset/` musi zawierać `images/`, `conditions.csv`, `split.json`).
2. Otwórz `colab/train.ipynb` w Google Colab, włącz akcelerator **GPU** i uruchom komórki (notebook kopiuje dataset na lokalny dysk VM `/content/dataset` i włącza `--cache-ram`, dzięki czemu trening nie jest blokowany przez I/O Google Drive).
3. Pobierz `checkpoints/best.pt` (oraz `checkpoints/training_history.csv`) z Drive do lokalnego folderu `checkpoints/`.

### 4. Ewaluacja lokalna i podgląd spięty z rendererem
Obliczenie metryk na 600 obrazach testowych:
```powershell
python evaluation\evaluate.py --limit 600
```
Wyniki zapisują się w `results/metrics.csv`, `results/summary.csv`, `results/report_table.md`, `results/comparison_grid.png`, `results/training_curves.png` oraz `results/examples/`.

Uruchomienie interaktywnego renderera OpenGL spiętego z wytrenowaną siecią:
```powershell
python scripts\run_neural_renderer.py --checkpoint checkpoints\best.pt
```
Sterowanie w oknie: `SPACE` = nowa losowa scena, `S` = zapis zrzutu porównawczego.
