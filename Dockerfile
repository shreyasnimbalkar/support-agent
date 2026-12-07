FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# tau2-bench supplies the retail/airline stores, tools and policies.
ARG TAU2_COMMIT=65e418b
RUN git clone https://github.com/sierra-research/tau2-bench /opt/tau2-bench \
 && git -C /opt/tau2-bench checkout ${TAU2_COMMIT} \
 && pip install --no-cache-dir -e /opt/tau2-bench
ENV TAU2_DATA_DIR=/opt/tau2-bench/data

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[service]"

ENV SUPPORTAGENT_DATA=/data PYTHONUTF8=1
EXPOSE 8000
CMD ["uvicorn", "supportagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
