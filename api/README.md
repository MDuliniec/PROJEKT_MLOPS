# API: wykrywanie ataków w ruchu sieciowym

Usługa REST (FastAPI). Przyjmuje opis jednego połączenia sieciowego i odpowiada, czy to atak.

## Jak to działa

```
klient -> API (sprawdza dane) -> model z MLflow -> {"label": "BENIGN"} albo {"label": "ATTACK"}
```

- Przy starcie API pobiera z MLflow model `ids-model@champion`. Bez modelu nie wystartuje.
- Listę wymaganych kolumn bierze z sygnatury modelu, więc zmiana modelu nie wymaga zmian w kodzie.
- API sprawdza dane, ale ich nie zmienia. Złe dane odrzuca z kodem 422.

## Adresy

| Adres | Co robi |
|---|---|
| `GET /health` | czy usługa działa |
| `POST /predict` | ocena połączenia, przykład danych: `tests/sample_flow.json` |
| `GET /metrics` | liczniki dla Prometheusa |
| `GET /docs` | dokumentacja do wypróbowania w przeglądarce |

## Ustawienia (zmienne środowiskowe)

| Zmienna | Domyślnie |
|---|---|
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` |
| `MODEL_NAME` | `ids-model` |
| `MODEL_ALIAS` | `champion` |

## Uruchomienie lokalne (Windows, Python 3.12)

Z głównego folderu repo:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
cd api
pip install -r requirements-dev.txt
```

MLflow w osobnym terminalu, w folderze poza repo:

```
mlflow server --host 127.0.0.1 --port 5000
```

Model zastępczy (gdy nie ma jeszcze prawdziwego) i start API:

```
python scripts/register_dummy_model.py
uvicorn app.main:create_app --factory
```

Dokumentacja: http://127.0.0.1:8000/docs

## Docker

```
docker build -t ids-api:test .
docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=http://ADRES_MLFLOW:5000 ids-api:test
```

Gotowe obrazy publikuje GitHub Actions: `ghcr.io/mduliniec/projekt_mlops-api:<numer commita>`.

## Testy

```
ruff check .
ruff format --check .
python -m pytest -v
```

Testy używają udawanego modelu, więc MLflow nie jest potrzebny.

## Test obciążeniowy

```
locust -f loadtest/locustfile.py --host http://127.0.0.1:8000
```

Panel: http://localhost:8089

## Pliki

| Plik | Co to |
|---|---|
| `app/main.py` | kod usługi |
| `app/features.json` | lista 77 cech z CIC-IDS2017, używana w testach |
| `tests/` | testy i przykładowe połączenie |
| `scripts/` | wyciąganie cech z CSV, rejestracja modelu zastępczego |
| `loadtest/` | test obciążeniowy w Locuście |
| `Dockerfile` | przepis na obraz |