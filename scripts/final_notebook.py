"""Generate the standalone Pair A4 notebook from the same sources as the CLI."""

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/final_solution.ipynb"


def payload():
    modules = """__init__ candidates data decoder_backend dialogue_presence encoder_ranker
        final from_csv metrics pair_ablation pair_eval pair_fusion pair_io pair_llm
        pair_mix pair_pool pair_qa price_classifier ranking search_ner stage4_store"""
    files = [f"avito_price/{name}.py" for name in modules.split()] + [
        "avito_price/conf/pair.yaml",
        "avito_price/conf/baseline.yaml",
        "scripts/run_pair.sh",
        "requirements-encoder.txt",
        "requirements-train.txt",
        "requirements-pair.txt",
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in files:
            archive.writestr(
                zipfile.ZipInfo(path), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED
            )
    return buf.getvalue()


def build():
    cells = []

    def add(name, source, markdown=False, hidden=False):
        cell = dict(
            id=name,
            cell_type="markdown" if markdown else "code",
            metadata={},
            source=source.strip().splitlines(True),
        )
        if not markdown:
            cell.update(outputs=[], execution_count=None)
        if hidden:
            cell["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    add(
        "intro",
        """# Максимальная цена покупателя · Pair A4

Положите **train.csv**, **val.csv**, **test.csv** рядом с ноутбуком или в папку **data**. Выберите **Run All**. Внутри уже есть код и зависимости в виде списков пакетов. Пакеты и публичные веса скачаются при запуске.

Нужны Linux x86-64, Python 3.10 или 3.11 с venv, CUDA 11.8 и GPU с BF16. Ориентир для полной модели — A100 80 ГБ и более 100 ГБ свободного диска. Для повторного запуска после прерывания сохраните исходные CSV и каталог запуска.

## 1. Входные файлы и хранилище

По умолчанию используется persistent_volume, если он доступен. Для другого расположения укажите абсолютные пути в первой ячейке. Не публикуйте каталог запуска с промежуточными данными.""",
        True,
    )
    add(
        "paths",
        """from pathlib import Path
import os, sys, shutil, json, hashlib, subprocess

DATA_DIR = None
STORAGE_DIR = None
RUN_NAME = "pair_from_csv"
PYTHON = sys.executable

cwd = Path.cwd()
volumes = [cwd / "persistent_volume", Path.home() / "persistent_volume"]
volume = (Path(STORAGE_DIR).expanduser().resolve() if STORAGE_DIR
          else next((p for p in volumes if p.is_dir()), cwd))
files = ("train.csv", "val.csv", "test.csv")
folders = [cwd, cwd/"data", volume/"data", volume]
if cwd.name == "notebooks":
    folders.append(cwd.parent/"data")
if DATA_DIR:
    folders = [Path(DATA_DIR).expanduser().resolve()]
data = next((p for p in folders if all((p/f).is_file() for f in files)), None)
if data is None:
    raise FileNotFoundError("Укажите в DATA_DIR папку с train.csv, val.csv и test.csv")
output = volume / "runs" / RUN_NAME
output.parent.mkdir(parents=True, exist_ok=True)
print("Данные", data, "Результаты", output, sep="\\n")
print("Свободно ГиБ", round(shutil.disk_usage(volume).free / 2**30, 1))""",
    )
    add(
        "bundle-info",
        """## 2. Подготовка кода

В скрытой ячейке содержится копия модулей проекта, конфигураций и скрипта установки. Перед распаковкой проверяется SHA-256. Веса, диалоги и прогнозы в ноутбук не включены.""",
        True,
    )
    raw = payload()
    add(
        "bundle",
        f'''import base64, io, zipfile
packed = base64.b64decode("{base64.b64encode(raw).decode()}")
signature = "{hashlib.sha256(raw).hexdigest()}"
if hashlib.sha256(packed).hexdigest() != signature:
    raise ValueError("Повреждён встроенный код")
code = volume / "runs" / ".pair_code" / (signature[:12] + "-" + sys.implementation.cache_tag)
with zipfile.ZipFile(io.BytesIO(packed)) as archive:
    archive.extractall(code)
print("Код готов", code)''',
        hidden=True,
    )
    add(
        "method",
        """## 3. Обучение и оценка

На train обучаем CatBoost, TF-IDF с логистической регрессией для всего диалога, E5-small (10 эпох) и ruRoBERTa-large (3 эпохи). Регулярные выражения и ruRoBERTa находят фрагменты покупателя. E5 отбирает до восьми уникальных цен. Qwen3.5-9B и T-lite-it-2.1 без дообучения оценивают один список с вариантом NONE.

На val итоговая логистическая регрессия объединяет оценки. Каждый прогноз для проверки получаем на одном из пяти отложенных фолдов с группировкой одинаковых диалогов. После этого обучаем классификатор на всех допустимых строках val и формируем ответ для test. Оценка на val исследовательская, поскольку на ней сравнивались подходы.

Журнал сохраняется рядом с каталогом результатов. При повторном Run All завершённые этапы пропускаются. Для нового эксперимента измените RUN_NAME.""",
        True,
    )
    add(
        "run",
        """env = dict(os.environ, PYTHON=PYTHON, HF_HOME=str(volume/"runs"/"pair_from_csv_hf"),
           PIP_PROGRESS_BAR="off", PIP_RETRIES="6", PYTHONUNBUFFERED="1")
log = output.parent / (RUN_NAME + ".log")
print("Журнал", log, flush=True)
command = ["bash", "scripts/run_pair.sh", "--data", str(data), "--output", str(output)]
with log.open("a", encoding="utf-8") as stream:
    with subprocess.Popen(command, cwd=code, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace",
                          start_new_session=True) as process:
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                if not line.startswith("Requirement already satisfied") and ("%|" not in line or "100%|" in line):
                    print(line, end="", flush=True)
        except BaseException:
            import signal
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            raise
        if process.wait():
            raise RuntimeError(f"Код выхода {process.returncode}. Подробности в {log}")""",
    )
    add(
        "results-info",
        """## 4. Проверка и скачивание

Macro-F1 — среднее F1 четырёх категорий при точном совпадении цены. Ориентиры исходного запуска — 0,90380 на val и 0,91591 на Stepik. При новом обучении результат может отличаться. На Stepik загружайте только answer.csv.""",
        True,
    )
    add(
        "results",
        """from IPython.display import FileLink, display
metrics = json.loads((output/"metrics.json").read_text())
answer = output/"answer.csv"
if hashlib.sha256(answer.read_bytes()).hexdigest() != metrics["sha256"]:
    raise ValueError("Контрольная сумма answer.csv не совпала")
print(f"Macro-F1 на val {metrics['val']['macro_f1']:.5f}")
for name, row in metrics["val"]["by_vertical"].items():
    print(f"{name:12} {row['f1']:.5f}")
print("Строк", metrics["rows"], "Цен", metrics["prices"], "NONE", metrics["rows"]-metrics["prices"])
print("Совпадение с исходной отправкой", metrics["matches_historical_submission"])
for name in ("answer.csv", "metrics.json", "seconds.json"):
    display(FileLink(os.path.relpath(output/name)))""",
    )
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")),
    )


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n")
