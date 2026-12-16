"""Build the single JupyterHub launcher. No training data in the notebook."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

cells = []


def add(source, md=False):
    cell = dict(
        cell_type="markdown" if md else "code", metadata={}, source=source.strip().splitlines(True)
    )
    if not md:
        compile(source, "cell", "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


archive = Path(sys.argv[1])
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
bundle = io.BytesIO()
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [
        Path("requirements-pair.txt"),
        Path("avito_price/conf/pair.yaml"),
        *sorted(Path("avito_price").glob("*.py")),
    ]:
        z.writestr(str(f), f.read_bytes())
add(
    """# Этап 4 · Encoder + Decoder · отдельная A100 80 ГБ

Загрузите этот файл и pair_inputs.zip в persistent_volume. Выберите отдельное ядро Python 3.10 или 3.11.
Run All автоматически проверяет контроль, выполняет smoke на 80 диалогах, затем fast и full.
Ручная распаковка не нужна. Не запускайте две копии с одинаковым RUN.
При остановке повторите Run All. Обучение QA восстанавливается с контрольной точки раз в 50 шагов,
инференс сохраняет каждый готовый батч. Результаты полностью отделены от stage4_v1.

- smoke проверяет два декодера на сохранённом ранжировании
- fast выполняет smoke и весь прогон без обучения QA
- full дополнительно обучает QA и сравнивает расширенный пул
- ensemble_only пересчитывает метрики на CPU из готовых прогнозов
- submission использует зафиксированный выбор и готовые кеши

В smoke нет отправки. В fast и full формируется answer.csv. Ноутбук ничего не отправляет на Stepik.
Валидация исследовательская. Зафиксированные базовые модели уже видели train.""",
    True,
)
add(
    """from pathlib import Path
import os, sys, hashlib, json, shutil, fcntl, zipfile, subprocess, base64, time
MODE = 'full'
RUN = 'pair_v1'
VOLUME = None
OVERRIDES = []  # например ['batch=8']. Для изменения конфигурации используйте новый RUN.
assert MODE in ('smoke','fast','full','ensemble_only','submission')
assert RUN.isidentifier()
paths = {(p/n).resolve() for p in (Path.cwd(),Path.home(),Path('/home/jovyan'),Path('/'))
         for n in ('persistent_volume','persistnet_volume') if (p/n).is_dir()}
if VOLUME is None and len(paths)!=1:
    raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
volume = Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else paths.pop()
root = volume/'runs'/'pair'/RUN
root.mkdir(parents=True,exist_ok=True)
if 'lock' in globals(): lock.close()
lock=(root/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
print(root,'Свободно ГиБ',round(shutil.disk_usage(root).free/2**30,1))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
expected=%r
git_sha=%r
"""
    % (sha, subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
)
add(
    """# Контроль целостности и распаковка только локальных входов проекта
source_bytes=base64.b64decode(%r)
source_hash=hashlib.sha256(source_bytes).hexdigest()
stamp=root/'run.json'
signature=dict(code=source_hash,archive=expected,overrides=OVERRIDES)
if stamp.exists() and json.loads(stamp.read_text())!=signature:
    raise RuntimeError('Для другого кода или конфигурации измените RUN')
stamp.write_text(json.dumps(signature))
(root/'source.zip').write_bytes(source_bytes)
code=root/'src'
with zipfile.ZipFile(root/'source.zip') as z: z.extractall(code)
files=[p/'pair_inputs.zip' for p in (volume,Path.cwd(),Path.home(),Path('/home/jovyan'))]
archive=next((x for x in files if x.is_file() and sha(x)==expected),None)
if archive is None: raise FileNotFoundError('Нужен исходный pair_inputs.zip в persistent_volume')
if not (root/'unpacked.ok').exists():
    with zipfile.ZipFile(archive) as z: z.extractall(root)
    (root/'unpacked.ok').touch()
for name,checksum in json.loads((root/'manifest.json').read_text()).items():
    assert sha(root/name)==checksum,name
assert sha(root/'checkpoint/model.safetensors')==json.loads((root/'control_metrics.json').read_text())['hashes']['model.safetensors']
print('Входные файлы проверены',git_sha)
"""
    % base64.b64encode(bundle.getvalue()).decode()
)
add(r'''# Изолированное окружение. Не меняем torch, CUDA и torchaudio соседнего эксперимента.
logs=root/'logs'
logs.mkdir(exist_ok=True)
runtime=volume/'runs'/'pair'/('env-'+sys.implementation.cache_tag+'-'+source_hash[:8])
python=str(runtime/'bin/python')
env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONPATH=str(code),USE_TF='0',USE_TORCH='1',
         HYDRA_FULL_ERROR='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
         HF_HOME=str(volume/'runs/pair/hf'),AVITO_DECODER_HUB_CACHE=str(volume/'runs/pair/hf/hub'),
         HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_DISABLE_XET='1',PYTHONUNBUFFERED='1')
def logged(cmd,name):
    start=time.monotonic()
    path=logs/(name+'.log')
    print('Журнал',path,flush=True)
    with path.open('a') as log:
        print(time.ctime(),file=log,flush=True)
        with subprocess.Popen(cmd,cwd=code,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              pass_fds=(lock.fileno(),),text=True,errors='replace') as p:
            try:
                last=0
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    if '%' not in line or time.monotonic()-last>8 or '100%' in line:
                        print(line,end='',flush=True)
                        last=time.monotonic()
            except BaseException:
                p.terminate()
                raise
            if p.wait():
                raise RuntimeError(f'{name} завершился с кодом {p.returncode}. {path}\n'+path.read_text()[-2400:])
    print('Секунд',round(time.monotonic()-start,1))
if not (runtime/'ready').exists():
    logged([sys.executable,'-m','venv',str(runtime)],'setup')
    pip=[python,'-m','pip','install','--progress-bar','off','--index-url','https://pypi.org/simple','--retries','6']
    logged(pip+['--upgrade','pip','setuptools','wheel','typing-extensions'],'setup')
    logged(pip+['torch==2.7.1+cu118','--extra-index-url','https://download.pytorch.org/whl/cu118',
                'nvidia-cuda-cupti-cu11==11.8.87'],'torch')
    logged(pip+['-r','requirements-pair.txt'],'deps')
lib=runtime/'lib'/('python'+str(sys.version_info.major)+'.'+str(sys.version_info.minor))/'site-packages'
env['LD_LIBRARY_PATH']=':'.join([str(p) for p in (lib/'nvidia').glob('*/lib')]+[str(lib/'torch/lib'),os.getenv('LD_LIBRARY_PATH','')])
probe="""import torch, json, transformers, catboost, importlib.metadata as md
from transformers import AutoModelForImageTextToText, RobertaForQuestionAnswering, RobertaTokenizerFast, XLMRobertaForSequenceClassification
print(torch.__version__,transformers.__version__)
versions={d.metadata['Name']:d.version for d in md.distributions()}
"""
if MODE not in ('ensemble_only','submission'):
    probe+="""assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(0),'free GiB',torch.cuda.mem_get_info()[0]/2**30)
assert torch.cuda.mem_get_info()[0]>30*2**30, 'Выберите отдельную A100 80 ГБ'
"""
probe+=f"json.dump(dict(git={git_sha!r},packages=versions),open({str(root/'versions.json')!r},'w'))"
logged([python,'-c',probe],'probe')
(runtime/'ready').touch()
def phase(name,split='val',variant='fast'):
    logged([python,'-u','-m','avito_price.pair',f'root="{root}"','phase='+name,'split='+split,
            'variant='+variant,*OVERRIDES],f'{split}_{variant}_{name}')
def show(variant):
    import csv
    folder=root/'val'/variant
    report=json.loads((folder/'metrics.json').read_text())
    with (folder/'comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['method','macro','Goods','Realty','Services','Transport','delta','low','high'])
        for name,m in sorted(report['metrics'].items(),key=lambda x:-x[1]['macro_f1']):
            vals=[m['macro_f1']]+[m['by_vertical'][v]['f1'] for v in ['Goods','Realty','Services','Transport']]
            writer.writerow([name,*vals,m['delta'],*m['ci95']])
            print(name,*[round(x,5) for x in vals])
    print('Выбран',report['selected'])
phase('control')''')
add("""# Smoke. Каждый вызов phase завершается вместе со своим CUDA-процессом.
if MODE in ('smoke','fast','full'):
    for job in ['pool','qwen','tlite','evaluate']: phase(job,'smoke')
    phase('export')""")
add("""# Fast. Замороженные E5, CatBoost и dialogue_presence
if MODE in ('fast','full'): phase('pool')""")
for name in ["qwen", "tlite"]:
    add(f"""if MODE in ('fast','full'): phase('{name}')""")
add("""# Первые ансамбли и независимый отчёт до обучения QA
if MODE in ('fast','full','ensemble_only'):
    phase('evaluate')
    show('fast')
    phase('lock')
    phase('export')""")
add("""# QA. Проверка на 80 строках, затем обучение с возобновлением
if MODE=='full':
    phase('qa','smoke','full')
    phase('pool','smoke','full')
    phase('qa','val','full')""")
for name in ("pool", "qwen", "tlite"):
    add(f"""if MODE=='full': phase('{name}','val','full')""")
add("""# Оценка расширенного пула
if MODE=='full' or MODE=='ensemble_only' and (root/'val/full/pool.json').exists():
    phase('evaluate','val','full')
    show('full')
    phase('lock','val','full')
    phase('export')""")
add("""# Тест только после фиксации конфигурации
if MODE in ('full','fast','submission'):
    print((root/'selection.json').read_text())
    for name in ['qa','pool','qwen','tlite','submit']: phase(name,'test')
    print((root/'submission.json').read_text())""")
add("""phase('export')
from IPython.display import FileLink,display
for filename in ('pair_report.zip','answer.csv'):
    f=root/filename
    if f.exists():
        print(f)
        if f.is_relative_to(Path.cwd()): display(FileLink(str(f.relative_to(Path.cwd()))))
lock.close()""")
Path("notebooks/pair_a100.ipynb").write_text(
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
