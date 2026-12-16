"""Build the portable code-only A100 notebook. Private inputs stay in a separate ZIP."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def bundle():
    buf = io.BytesIO()
    modules = [
        "__init__",
        "data",
        "candidates",
        "metrics",
        "ranking",
        "price_classifier",
        "dialogue_presence",
        "pair_io",
        "pair_qa",
        "pair_eval",
        "encoder_ranker",
        "stage4_store",
        "stage5_model",
        "stage5_eval",
        "stage5_train",
        "budget",
        "budget_models",
        "budget_eval",
    ]
    with zipfile.ZipFile(buf, "w") as z:

        def add(name, data):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)

        for name in modules:
            path = Path("avito_price") / (name + ".py")
            add(str(path), path.read_bytes())
        add("supervisor.py", Path("scripts/budget_runner.py").read_bytes())
        add(
            "launch.py",
            """import transformers.utils.import_utils as u
u._torchvision_available = u._torchaudio_available = u._librosa_available = False
import runpy
runpy.run_module('avito_price.budget',run_name='__main__')
""",
        )
    return buf.getvalue()


cells = []


def add(source, markdown=False):
    cell = dict(
        cell_type="markdown" if markdown else "code",
        metadata={},
        source=source.strip().splitlines(True),
    )
    if not markdown:
        compile(source, "cell", "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


with zipfile.ZipFile(sys.argv[1]) as z:
    manifest_hash = hashlib.sha256(z.read("manifest.json")).hexdigest()
code = bundle()
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
add(
    """# Этап 5 · A100 · до 8 часов без Qwen и T-lite

1. Загрузите этот ноутбук и **stage5_8h_inputs.zip** в persistent_volume. Распаковывать архив не нужно.
2. Выберите отдельное ядро Python 3.10 или 3.11 с CUDA и BF16 на A100 80 ГБ. Оставьте около 45 ГиБ свободного места.
3. Нажмите **Run All** сразу после запуска сессии. Пакеты и недостающие энкодеры скачиваются при первом запуске.
4. После обрыва снова выполните Run All с тем же RUN. Не запускайте две копии одновременно.

Обучение заканчивается не позднее семи часов от старта. Последний час отведён на выбор модели, прогнозы и проверку ZIP.
Время работы суммируется между запусками одного RUN. Статус каждой фазы хранится в status.json. Промежуточный stage5_report.zip обновляется
после этапов. Полное завершение отмечается файлом complete.json. Файлы приватные.
""",
    True,
)
add("""import time
started = time.time()
RUN = 'stage5_v2'
VOLUME = None
FINISH_ONLY = False  # True завершает эксперимент с уже готовыми моделями
""")
add(
    """# Настройка путей и проверка входов
import base64, fcntl, hashlib, json, os, runpy, shutil, sys, zipfile
from pathlib import Path
assert sys.version_info[:2] in ((3,10),(3,11),(3,12))
paths = {(p/n).resolve() for p in (Path.cwd(),Path.home(),Path('/home/jovyan'),Path('/'))
         for n in ('persistent_volume','persistnet_volume') if (p/n).is_dir()}
if VOLUME is None and len(paths)!=1:
    raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
volume = Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else paths.pop()
assert RUN.isidentifier() and RUN not in ('stage5_v1','search_v1')
root = volume/'runs'/'stage5'/RUN
root.mkdir(parents=True,exist_ok=True)
if 'budget_lock' in globals(): budget_lock.close()
budget_lock = (root/'run.lock').open('a')
fcntl.flock(budget_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
print(root,'Свободно ГиБ',round(shutil.disk_usage(root).free/2**30,1))
payload = base64.b64decode(%r)
manifest_sha = %r
config = dict(git=%r,source=hashlib.sha256(payload).hexdigest(),inputs=manifest_sha,
              seed=42,training_hours=7,total_hours=8,folds=3)
cfg = root/'config.json'
if cfg.exists() and json.loads(cfg.read_text())!=config:
    raise RuntimeError('Код или данные изменились. Укажите новый RUN.')
cfg.with_suffix('.tmp').write_text(json.dumps(config))
cfg.with_suffix('.tmp').replace(cfg)
(root/'source.zip').write_bytes(payload)
with zipfile.ZipFile(root/'source.zip') as z:
    z.extractall(root/'src')
supervisor = runpy.run_path(str(root/'src/supervisor.py'))
sha = supervisor['sha']
inputs = root/'inputs'
manifest = inputs/'manifest.json'
if not (root/'unpacked.ok').exists():
    archive = next((p/'stage5_8h_inputs.zip' for p in (volume,Path.cwd(),Path.home(),Path('/home/jovyan'))
                    if (p/'stage5_8h_inputs.zip').is_file()),None)
    if not archive: raise FileNotFoundError('Положите stage5_8h_inputs.zip в persistent_volume')
    with zipfile.ZipFile(archive) as z:
        data = z.read('manifest.json')
        assert hashlib.sha256(data).hexdigest()==manifest_sha,'Нужен исходный stage5_8h_inputs.zip'
        for name in [*json.loads(data),'manifest.json']: z.extract(name,inputs)
assert sha(manifest)==manifest_sha
for name,value in json.loads(manifest.read_text()).items():
    if sha(inputs/name)!=value:
        (root/'unpacked.ok').unlink(missing_ok=True)
        raise ValueError(f'Повреждён файл {name}. Повторите Run All для распаковки.')
(root/'unpacked.ok').touch()
print('Входные файлы проверены. Исходные веса Q0 заменены прогнозами Pair.')
"""
    % (base64.b64encode(code).decode(), manifest_hash, revision)
)
add(
    """## Обучение и оценка

- Q0 воспроизводит старые прогнозы QA. Q1 и Q2 обучают ruRoBERTa с разными learning rate.
- O0–O2 получают отложенные фрагменты на train. R0 и V0 проверяют старые модели на новом пуле.
- R1–R3 обучают ранжировщики. V1 и V2 проверяют кандидатов. P1–P3 оценивают наличие цены.
- L1 и L2 выбирают сумму или NONE. Варианты с Presence и без него сравниваются при одинаковом пуле.
- Логистическая регрессия и CatBoost обучаются на отдельной части train. Пороги и основная модель
  выбираются на другой части train. Только затем выполняется инференс на test.

Если расчёт остановлен вручную, FINISH_ONLY позволяет зафиксировать готовые результаты.
После фиксации выбор сохраняется. Для нового обучения после этого потребуется отдельный RUN.
""",
    True,
)
add("""try:
    supervisor['run'](root,volume,budget_lock,started,FINISH_ONLY)
finally:
    budget_lock.close()
""")
add("""from IPython.display import FileLink, display
import csv
result = json.loads((root/'complete.json').read_text())
print('Итог',result)
if (root/'comparison.csv').is_file():
    with (root/'comparison.csv').open() as f:
        for i,row in enumerate(csv.DictReader(f)):
            if i>=15: break
            print(f"{row['name']:26} cal {float(row['cal_macro']):.5f}   val {float(row['macro_f1']):.5f}   Services {float(row['Services']):.5f}")
for name in ['stage5_report.zip','stage5_weights.zip',*result['submissions']]:
    path = root/name
    if name.endswith('.csv'): assert sha(path)==result['submissions'][name]
    print(path,round(path.stat().st_size/2**20,2),'МиБ')
    if path.is_relative_to(Path.cwd()): display(FileLink(str(path.relative_to(Path.cwd()))))
""")
Path("notebooks/stage5_8h.ipynb").write_text(
    json.dumps(
        dict(
            cells=cells,
            nbformat=4,
            nbformat_minor=4,
            metadata=dict(
                kernelspec=dict(name="python3", language="python", display_name="Python 3")
            ),
        ),
        ensure_ascii=False,
        indent=1,
    )
)
