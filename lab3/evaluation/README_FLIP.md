# FLIP (NVlabs)

Projekt używa oficjalnego pakietu **`flip-evaluator`** publikowanego przez NVlabs (`https://github.com/NVlabs/flip`).

Instalacja (jest też w `requirements.txt` i `requirements-colab.txt`):
```powershell
pip install flip-evaluator
```

Adapter `flip_metric` w `evaluation/metrics.py` konwertuje obrazy RGB `uint8` (`128x128`) do zakresu `[0.0, 1.0]` (`float32`) i wywołuje `flip_evaluator.evaluate(..., "LDR", inputsRGB=True)`.
