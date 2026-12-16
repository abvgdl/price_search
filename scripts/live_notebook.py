"""Build the self-contained full inference notebook using Pair's tested CUDA setup."""

import ast
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml


def bundle():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:

        def add(name, data):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)

        for p in sorted(Path("avito_price").glob("*.py")):
            add(str(p), p.read_bytes())
        add("requirements-pair.txt", Path("requirements-pair.txt").read_bytes())
        for module in ("budget_runner", "end2end_runner", "live_runner"):
            add(
                ("supervisor" if module == "budget_runner" else module) + ".py",
                Path("scripts", module + ".py").read_bytes(),
            )
        add(
            "launch.py",
            """import transformers.utils.import_utils as u
u._torchvision_available = u._torchaudio_available = u._librosa_available = False
import runpy
runpy.run_module('avito_price.live',run_name='__main__')
""",
        )
    return buf.getvalue()


cells = []


def add(source, md=False):
    cell = dict(
        cell_type="markdown" if md else "code", metadata={}, source=source.strip().splitlines(True)
    )
    if not md:
        compile(source, "cell", "exec")
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


with zipfile.ZipFile(sys.argv[1]) as z:
    manifest = json.loads(z.read("manifest.json"))
cfg = yaml.safe_load(Path("avito_price/conf/pair.yaml").read_text())
cfg.pop("hydra")
cfg.update(fresh=True, variant="full", examples=[], shots=["zero"], export_model=True)
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
add(
    """# Live · полный инференс на A100 80 ГБ

Загрузите live_inputs.zip и этот ноутбук в persistent_volume. Выберите Python 3.10 или 3.11 и Run All.
Требуются модели Stage 5 (папка stage5_v2 или stage5_weights.zip) и доступ к Hugging Face и PyPI.
При отсутствии исходного qa/best.pt обучается QA на train. Если сохранён исходный файл, его можно
положить в persistent_volume/qa/best.pt до старта. Qwen и T-lite скачиваются автоматически при отсутствии в кеше.
Планируйте около 70 ГиБ свободного места для новой среды.

R3 сортирует весь пул. Обе LLM читают новый список из максимум восьми цен и NONE.
После обрыва снова выполните Run All с тем же RUN. Новый RUN создаёт независимый запуск.
Валидация исследовательская. answer.csv формируется и при ухудшении качества. Автоотправки нет.
""",
    True,
)
add("""from pathlib import Path
import os, sys, hashlib, json, shutil, fcntl, zipfile, subprocess, base64, time
RUN = 'live_v1'
VOLUME = None
WEIGHTS = None  # при необходимости путь к stage5_weights.zip или папке stage5_v2
assert RUN.isidentifier() and RUN.startswith('live_')
paths = {(p/n).resolve() for p in (Path.cwd(),Path.home(),Path('/home/jovyan'),Path('/'))
         for n in ('persistent_volume','persistnet_volume') if (p/n).is_dir()}
if VOLUME is None and len(paths)!=1:
    raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
volume = Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else paths.pop()
root = volume/'runs'/'pair'/RUN
root.mkdir(parents=True,exist_ok=True)
archive=next((p/'live_inputs.zip' for p in (volume,Path.cwd(),Path.home(),root)
              if (p/'live_inputs.zip').is_file()),None)
if not archive: raise FileNotFoundError('Нужен live_inputs.zip')
if 'lock' in globals(): lock.close()
lock=(root/'run.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
print(root,'Свободно ГиБ',round(shutil.disk_usage(root).free/2**30,1))
""")
add(
    "source_bytes=base64.b64decode("
    + repr(base64.b64encode(bundle()).decode())
    + ")\nmanifest="
    + repr(manifest)
    + "\ngit_sha="
    + repr(revision)
    + "\ncfg="
    + repr(cfg)
)
add("""import importlib.util
source_hash=hashlib.sha256(source_bytes).hexdigest()
if (root/'identity.json').exists() and json.loads((root/'identity.json').read_text())['source']!=source_hash:
    raise ValueError('Выберите новый RUN для изменённого кода')
(root/'source.zip').write_bytes(source_bytes)
code=root/'src'
with zipfile.ZipFile(root/'source.zip') as z: z.extractall(code)
for name in ('supervisor','end2end_runner','live_runner'):
    spec=importlib.util.spec_from_file_location(name,code/(name+'.py'))
    runner=importlib.util.module_from_spec(spec)
    sys.modules[name]=runner
    spec.loader.exec_module(runner)
weights=runner.prepare(volume,root,WEIGHTS,archive,manifest,git_sha)
if (root/'config.json').exists() and runner.read(root/'config.json')!=cfg:
    raise ValueError('Изменились параметры. Выберите новый RUN.')
runner.write(root/'config.json',cfg)
""")
tree = ast.parse(Path("scripts/pair_notebook.py").read_text())
setup = next(
    n.value
    for n in ast.walk(tree)
    if isinstance(n, ast.Constant)
    and isinstance(n.value, str)
    and n.value.startswith("# Изолированное окружение")
)
setup = setup.split("def phase(")[0]
add("MODE='full'\n" + setup + "\nenv['HF_HUB_CACHE']=env['AVITO_DECODER_HUB_CACHE']")
add(Path("scripts/live_encoder_cell.py").read_text())
add("""from IPython.display import FileLink, display
print((root/'comparison.csv').read_text())
print(runner.read(root/'complete.json'))
for name in ('live_report.zip','answer.csv'):
    display(FileLink(os.path.relpath(root/name)))
lock.close()
""")
Path("notebooks/live_a100.ipynb").write_text(
    json.dumps(
        dict(
            cells=cells,
            metadata=dict(
                kernelspec=dict(display_name="Python 3", language="python", name="python3")
            ),
            nbformat=4,
            nbformat_minor=4,
        ),
        ensure_ascii=False,
        indent=1,
    )
    + "\n"
)
