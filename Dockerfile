FROM python:3.12-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc && rm -rf /var/lib/apt/lists/*

# Python deps
# Versiones fijas: las mismas con las que corren los tests (evita que un rebuild
# traiga versiones nuevas incompatibles, p.ej. SQLAlchemy 2.1 sin greenlet o
# scikit-learn que no abre el modelo guardado).
RUN pip install --no-cache-dir \
    "ccxt==4.5.45" "pydantic==2.12.5" "pyyaml==6.0.3" "python-dotenv==1.2.2" \
    "pandas==2.3.3" "numpy==2.2.6" "sqlalchemy[asyncio]==2.0.48" "greenlet==3.3.2" \
    "aiosqlite==0.22.1" "orjson==3.11.7" "scikit-learn==1.7.2" "joblib==1.5.3" \
    "fastapi==0.135.2" "uvicorn[standard]==0.42.0" "jinja2==3.1.6" "python-multipart==0.0.22" \
    "aiohttp==3.13.3"

# App code (despues de las dependencias: cambiar codigo no reinstala librerias)
COPY . .

# Create data dir for SQLite
RUN mkdir -p /app/data

ENV PYTHONPATH=/app

EXPOSE 8080

CMD ["python", "scripts/run_web.py"]
