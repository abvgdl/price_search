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
        "pair_pool",
        "pair_mix",
        "pair_ablation",
        "pair_fusion",
        "end2end",
    ]
    with zipfile.ZipFile(buf, "w") as z:

        def add(name, data):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)

        for name in modules:
            path = Path("avito_price") / (name + ".py")
            add(str(path), path.read_bytes())
        add("runner.py", Path("scripts/end2end_runner.py").read_bytes())
        add("supervisor.py", Path("scripts/budget_runner.py").read_bytes())
        add(
            "launch.py",
            """import transformers.utils.import_utils as u
u._torchvision_available = u._torchaudio_available = u._librosa_available = False
import runpy
runpy.run_module('avito_price.end2end',run_name='__main__')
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
    """# Pair + R3, V2, P3, L2 · A100
Положите end2end_inputs.zip рядом с ноутбуком или в persistent_volume. Нажмите Run All в ядре Stage 5.
Веса читаются из stage5_v2 или stage5_weights.zip. Распаковка автоматическая.
Сохранённые оценки QA, E5, CatBoost, Qwen и T-lite привязаны к этим данным.
После обрыва снова выполните Run All. Готовые оценки каждой модели сохраняются отдельно.
Финальный CSV создаётся для Full даже при снижении качества. Сравните результаты перед отправкой на Stepik.
""",
    True,
)
add("""RUN = 'end2end_v1'
VOLUME = None
WEIGHTS = None  # при необходимости путь к stage5_weights.zip или папке stage5_v2
INPUT = None    # при необходимости путь к end2end_inputs.zip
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
archive = Path(INPUT).expanduser().resolve() if INPUT else next((p/'end2end_inputs.zip'
    for p in (volume,Path.cwd(),Path.home(),root) if (p/'end2end_inputs.zip').is_file()),None)
if not archive or not archive.is_file():
    raise FileNotFoundError('Поместите end2end_inputs.zip в persistent_volume или задайте INPUT')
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
    (root/'source.zip').write_bytes(source)
    with zipfile.ZipFile(root/'source.zip') as z:
        z.extractall(root/'src')
    sys.path.insert(0,str(root/'src'))
    try:
        for name in ('supervisor','runner'):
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
for name in ('end2end_report.zip','answer.csv'):
    display(FileLink(os.path.relpath(root/name)))
""")
Path("notebooks/end2end_a100.ipynb").write_text(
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
