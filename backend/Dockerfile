FROM python:3.13-slim
WORKDIR /srv
COPY pyproject.toml README.md ./
COPY src src
# The CPU build of PyTorch keeps the image small. Swap the index for CUDA hosts.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e ".[api]"
COPY backend backend
COPY data/examples data/examples
COPY data/splits data/splits
COPY experiments experiments
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
