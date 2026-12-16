"""Build the portable code-only A100 notebook. Private inputs stay in a separate ZIP."""

import base64
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def bundle(small_gpu=False):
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
        "compact",
    ]
    with zipfile.ZipFile(buf, "w") as z:

        def add(name, data):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)

        for name in modules:
            path = Path("avito_price") / (name + ".py")
            add(str(path), path.read_bytes())
        add("end2end_runner.py", Path("scripts/end2end_runner.py").read_bytes())
        add("runner.py", Path("scripts/compact_runner.py").read_bytes())
        add("supervisor.py", Path("scripts/budget_runner.py").read_bytes())
        add(
            "launch.py",
            ("import os\nos.environ['COMPACT_20GB']='1'\n" if small_gpu else "")
            + """import transformers.utils.import_utils as u
u._torchvision_available = u._torchaudio_available = u._librosa_available = False
import runpy
runpy.run_module('avito_price.compact',run_name='__main__')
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
small_gpu = "--20gb" in sys.argv[2:]
code = bundle(small_gpu)
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
add(
    """# Compact · Regex + QA → R3 → L2
В persistent_volume нужны compact_inputs.zip и исходные модели Q1, R3, L2 из stage5_v2 или stage5_weights.zip.
Запустите Run All в ядре Stage 5 на A100. После перезапуска используйте тот же RUN.
Для папки моделей оставьте около 3 ГиБ дополнительно, для распаковки весов из ZIP ещё 5 ГиБ.

Два варианта L2 выбирают сумму или NONE. Для выбора эпохи используются meta и cal внутри train.
Финальное дообучение каждого варианта заново использует обе части. Оценка val исследовательская.
В секции live отдельная проверка на сохранённых списках из прошлого запуска.
compact_weights.zip содержит изменённые параметры и требует исходного L2 для восстановления.
""",
    True,
)
add("""RUN = 'compact_v1'
VOLUME = None
WEIGHTS = None  # при необходимости путь к stage5_weights.zip или папке stage5_v2
INPUT = None    # при необходимости путь к compact_inputs.zip
""")
add("""from pathlib import Path
import base64, fcntl, hashlib, sys, zipfile, subprocess
paths = {(p/n).resolve() for p in (Path.cwd(),Path.home(),Path('/home/jovyan'),Path('/'))
         for n in ('persistent_volume','persistnet_volume') if (p/n).is_dir()}
if VOLUME is None and len(paths)!=1:
    raise RuntimeError(f'Укажите VOLUME вручную. Найдено {paths}')
volume = Path(VOLUME).expanduser().resolve(strict=True) if VOLUME else paths.pop()
assert RUN.isidentifier()
root = volume/'runs'/'pair'/RUN
root.mkdir(parents=True,exist_ok=True)
archive = Path(INPUT).expanduser().resolve() if INPUT else next((p/'compact_inputs.zip'
    for p in (volume,Path.cwd(),Path.home(),root) if (p/'compact_inputs.zip').is_file()),None)
if not archive or not archive.is_file():
    raise FileNotFoundError('Поместите compact_inputs.zip в persistent_volume или задайте INPUT')
print(root,archive)
""")
add(
    "source = base64.b64decode("
    + repr(base64.b64encode(code).decode())
    + ")\nmanifest = "
    + repr(manifest_hash)
    + "\nrevision = "
    + repr(revision)
)
add("""import importlib.util
with (root/'run.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root/'identity.json').exists() and json.loads((root/'identity.json').read_text())['code']!=hashlib.sha256(source).hexdigest():
        raise ValueError('Выберите другой RUN для нового кода')
    (root/'source.zip').write_bytes(source)
    with zipfile.ZipFile(root/'source.zip') as z:
        z.extractall(root/'src')
    sys.path.insert(0,str(root/'src'))
    try:
        for name in ('supervisor','end2end_runner','runner'):
            spec = importlib.util.spec_from_file_location(name,root/'src'/(name+'.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        mod.run(volume,root,lock,WEIGHTS,archive,manifest,revision)
    finally:
        sys.path.pop(0)
""")
add("""import json
print(json.loads((root/'complete.json').read_text()))
from IPython.display import FileLink, display
import os
for name in ('compact_report.zip','compact_weights.zip','answer.csv'):
    display(FileLink(os.path.relpath(root/name)))
""")
if small_gpu:
    cells[0]["source"] = [
        "# Compact · A100 20 ГБ\n",
        "BF16, микробатч 4, эффективный батч 16. Инференс начинается с 8. "
        "Пик памяти PyTorch записывается в vram.json.\n",
        *cells[0]["source"][1:],
    ]
    cells[1]["source"][0] = "RUN = 'compact_20gb_v1'\n"
    add("""print(json.loads((root/'vram.json').read_text()))""")
output = "compact_a100_20gb.ipynb" if small_gpu else "compact_a100.ipynb"
(Path("notebooks") / output).write_text(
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
