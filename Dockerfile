# CPU-only serving image for the GenProvenance API.
FROM python:3.12-slim

WORKDIR /app

# CPU torch wheels keep the image small enough for free-tier builds.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 \
    && pip install --no-cache-dir \
        fastapi uvicorn requests pillow cryptography numpy

COPY shared/ shared/
COPY api/ api/
COPY models/ models/

ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
