"""Bundle project sources into a JupyterLab notebook. Private data stay separate."""

import hashlib
import json
import sys
from pathlib import Path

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


add(
    """# Этап 4 · Решение о выдаче цены на A100
Положите stage4_inputs.zip рядом с ноутбуком или в persistent_volume. Нажмите Run All.
Нужны доступ к PyPI и Hugging Face при первом запуске и подключённый постоянный диск.
Если сессия прервалась, снова выполните Run All. Одновременно запускайте только одну копию.
Для новой независимой попытки измените RUN. В каталоге results сохраняются веса, прогнозы,
пороги и stage4_report.zip. Архив отчёта не содержит весов. Исходные данные приватные.

Сравниваем этап 3, общий порог, D (пороги по вертикалям), C (CatBoost),
A (E5 на диалоге) и B (E5 с отмеченной суммой). Для выбора порогов зарезервирован fold 0.
Валидация исследовательская. Тестовые данные не используются.""",
    True,
)
files = ["__init__", "candidates", "data", "metrics", "encoder_ranker", "stage4_store", "stage4"]
sources = {f"avito_price/{n}.py": Path(f"avito_price/{n}.py").read_text() for n in files}
sha = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
code_hash = hashlib.sha256(json.dumps(sources).encode()).hexdigest()
add(
    """from pathlib import Path
import os, sys, shutil, hashlib, zipfile, subprocess, json, time, tempfile, fcntl
RUN = 'stage4_v1'
VOLUME = None  # при необходимости укажите существующий путь вручную
def find_volume():
    paths = { (p/name).resolve() for p in (Path('/home/jovyan'),Path.home(),Path.cwd(),Path('/'))
             for name in ('persistent_volume','persistnet_volume') if (p/name).is_dir() }
    if len(paths) != 1:
        raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
    return paths.pop()
volume = Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else find_volume()
assert RUN and RUN.isidentifier()
root = volume / 'runs' / 'stage4' / RUN
root.mkdir(parents=True, exist_ok=True)
print('Рабочий каталог', root)
if 'lock' in globals(): lock.close()
lock = (root/'run.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
free = shutil.disk_usage(root).free / 2**30
print('Свободно ГиБ', round(free,1))
archive = root/'stage4_inputs.zip'
expected = %r
def verified(p):
    return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == expected
if not verified(archive):
    src = next((p/'stage4_inputs.zip' for p in (Path.cwd(),volume,Path.home(),Path('/home/jovyan'))
                if verified(p/'stage4_inputs.zip')),None)
    if src is None: raise FileNotFoundError('Нужен оригинальный stage4_inputs.zip рядом с ноутбуком')
    shutil.copyfile(src,root/'input.tmp')
    (root/'input.tmp').replace(archive)
assert verified(archive)
fingerprint = expected + '-' + %r
stamp = root/'fingerprint.txt'
if stamp.exists() and stamp.read_text()!=fingerprint:
    raise RuntimeError('Код или данные изменились. Укажите новое имя RUN')
stamp.write_text(fingerprint)
with zipfile.ZipFile(archive) as z:
    for name in ['train.csv','val.csv','scores.json']:
        (root/name).write_bytes(z.read(name))
print('Данные проверены')
"""
    % (sha, code_hash)
)
add(
    "SOURCES = "
    + repr(sources)
    + """
# Исключаем необязательные аудио- и видеомодули системной conda.
SOURCES['launch.py'] = 'import transformers.utils.import_utils as u; u._torchvision_available = u._librosa_available = u._torchaudio_available = False; import runpy; runpy.run_module("avito_price.stage4", run_name="__main__")'
code = root/'source'
for name, text in SOURCES.items():
    path = code/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
"""
)
add(r"""env = dict(os.environ, USE_TF='0', USE_FLAX='0', USE_TORCH='1', TOKENIZERS_PARALLELISM='false',
           HF_HOME=str(volume/'runs/stage4/hf_cache'), HF_HUB_DISABLE_XET='1', PYTHONNOUSERSITE='1',
           HF_HUB_DOWNLOAD_TIMEOUT='120', OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1')
deps = root / ('deps-' + sys.implementation.cache_tag)
env['PYTHONPATH'] = os.pathsep.join([str(code),str(deps)])
python = sys.executable
def logged(args, name):
    path = root/(name+'.log')
    print('Журнал',path,flush=True)
    with path.open('a', encoding='utf-8') as out:
        print(time.ctime(),file=out,flush=True)
        with subprocess.Popen([python,*args], cwd=code, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace',pass_fds=(lock.fileno(),)) as proc:
            try:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    out.write(line)
                    out.flush()
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise RuntimeError(f'{name} завершился с кодом {proc.returncode}. Журнал {path}')
if not (root/'results/complete.json').exists():
    logged(['-c',"import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print('VRAM GiB',torch.cuda.mem_get_info()[0]/2**30)"],'setup')
    if not (deps/'.ok').exists():
        logged(['-m','pip','install','--disable-pip-version-check','--progress-bar','off','--upgrade',
                '--target',str(deps),'--index-url','https://pypi.org/simple','--only-binary=:all:',
                'numpy==1.26.4','pandas==2.3.3','scipy==1.13.1','transformers==4.51.3',
                'huggingface-hub==0.34.4','tokenizers==0.21.4','sentencepiece==0.2.0',
                'catboost==1.2.8','matplotlib==3.9.4','plotly==5.24.1'],'setup')
        (deps/'.ok').touch()
    logged(['-c','import torch, transformers, catboost; import transformers.utils.import_utils as u; u._torchvision_available = u._librosa_available = u._torchaudio_available = False; from transformers import XLMRobertaForSequenceClassification; print(torch.__version__, transformers.__version__, catboost.__version__)'],'setup')
    print('Свободно после установки, ГиБ',round(shutil.disk_usage(root).free/2**30,1))""")
add("""if not (root/'results/complete.json').exists():
    logged(['-u','launch.py',str(root)],'training')
else:
    print('Все этапы уже выполнены')""")
add("""from IPython.display import FileLink, display
results = root/'results'
metrics = json.loads((results/'metrics.json').read_text())
print('Модель          Macro     Goods    Realty  Services Transport')
for name, m in metrics.items():
    values = [m['macro_f1']] + [m['by_vertical'][v]['f1'] for v in ['Goods','Realty','Services','Transport']]
    print(f'{name:14}', ' '.join(f'{v:8.5f}' for v in values))
report = results/'stage4_report.zip'
with zipfile.ZipFile(report) as z: assert z.testzip() is None
print('Отчёт',report)
print('Веса',list(results.glob('*.pt')))
if report.is_relative_to(Path.cwd()): display(FileLink(str(report.relative_to(Path.cwd()))))
lock.close()""")
Path("notebooks/stage4_a100.ipynb").write_text(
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
