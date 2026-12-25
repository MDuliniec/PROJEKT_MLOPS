FROM python:3.12-slim

# Nie zapisuj plików .pyc i nie buforuj logów (system plików w podzie jest tylko do odczytu)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

# Najpierw zależności, żeby ta warstwa trafiała do cache, gdy zmienia się tylko kod
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Użytkownik bez uprawnień roota, to samo UID/GID co runAsUser w chartcie
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001:10001

EXPOSE 8000

# create_app() to fabryka (w main.py nie ma gotowego obiektu app), stąd --factory
# --timeout-keep-alive 120: dłużej niż 90 s w Traefiku, inaczej zdarzają się błędy 502
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "120"]