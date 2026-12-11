FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY groundtruth/ groundtruth/
COPY tools/ tools/
COPY goldens/ goldens/
COPY docs/ docs/

ENV GT_DATA_DIR=/data
VOLUME /data
EXPOSE 8100

CMD ["python", "-m", "groundtruth.app"]
