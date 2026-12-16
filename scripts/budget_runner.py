"""Standard library supervisor for a single A100 notebook. One process per model."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def archive(root, weights=False, deadline=None):
    target = root / ("stage5_weights.zip" if weights else "stage5_report.zip")
    tmp = target.with_suffix(".tmp")
    if weights:
        files = [
            root / "config.json",
            root / "source.zip",
            root / "selection.json",
            root / "inputs/Q0_info.json",
            root / "inputs/Q0_val.json",
            root / "inputs/Q0_test.json",
        ]
        files += list(root.glob("*.joblib")) + list(root.glob("rules.json"))
        for info in root.glob("models/*/trained.json"):
            if info.parent.name.startswith("O"):
                continue
            files += [
                info,
                info.parent / "best.pt",
                *(p for p in info.parent.glob("architecture/*") if p.is_file()),
            ]
        files += [
            root / "inputs/B_validator.pt",
            root / "inputs/checkpoint/model.safetensors",
            *root.glob("inputs/architecture/*"),
            *root.glob("inputs/tokenizer/*"),
        ]
    else:
        files = [root / "source.zip", root / "inputs/manifest.json"]
        for pattern in (
            "*.json",
            "*.csv",
            "logs/*.log",
            "models/*/trained.json",
            "models/*/history.json",
        ):
            files.extend(root.glob(pattern))
    with zipfile.ZipFile(
        tmp,
        "w",
        zipfile.ZIP_STORED if weights else zipfile.ZIP_DEFLATED,
        compresslevel=None if weights else 1,
        allowZip64=True,
    ) as z:
        for p in sorted(set(files)):
            if not p.is_file():
                raise FileNotFoundError(p)
            if deadline and time.time() >= deadline:
                raise TimeoutError("ZIP time limit")
            with (
                p.open("rb") as src,
                z.open(str(p.relative_to(root)), "w", force_zip64=True) as dst,
            ):
                while True:
                    data = src.read(4 * 2**20)
                    if not data:
                        break
                    if deadline and time.time() >= deadline:
                        raise TimeoutError("ZIP time limit")
                    dst.write(data)
    with zipfile.ZipFile(tmp) as z:
        for info in z.infolist():
            with z.open(info) as f:
                while f.read(4 * 2**20):
                    if deadline and time.time() >= deadline:
                        raise TimeoutError("ZIP verification time limit")
    tmp.replace(target)
    return target


def process(root, env, lock, title, args, until):
    path = root / "logs" / (title + ".log")
    print("Запуск", title, "лимит, мин", round((until - time.time()) / 60, 1), path, flush=True)
    with path.open("ab") as log:
        pos = log.tell()
        with subprocess.Popen(
            [sys.executable, *args],
            cwd=root / "src",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
            start_new_session=True,
        ) as proc:
            try:
                while proc.poll() is None:
                    if time.time() >= until:
                        raise TimeoutError(title)
                    try:
                        proc.wait(timeout=min(12, max(0.1, until - time.time())))
                    except subprocess.TimeoutExpired:
                        pass
                    with path.open("rb") as f:
                        f.seek(max(pos, path.stat().st_size - 2500))
                        lines = f.read().decode(errors="replace").splitlines()
                        pos = f.tell()
                    if lines:
                        print(title, " ".join(lines[-2:])[-440:], flush=True)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            if proc.returncode:
                raise RuntimeError(
                    f"{title} exit {proc.returncode}\n"
                    + path.read_bytes()[-2000:].decode(errors="replace")
                )


def setup(root, volume, lock, limit):
    deps = volume / "runs/stage5" / ("budget-v1-" + sys.implementation.cache_tag)
    cache = volume / "runs/pair/hf"
    if not cache.exists():
        cache = volume / "runs/stage5/hf"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(root / "src"), str(deps)]),
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DOWNLOAD_TIMEOUT="120",
        PYTHONNOUSERSITE="1",
        TOKENIZERS_PARALLELISM="false",
        USE_TF="0",
        USE_TORCH="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    process(
        root,
        env,
        lock,
        "device",
        [
            "-c",
            """import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Требуется CUDA с BF16'
print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info()[0]/2**30)""",
        ],
        limit,
    )
    if not (deps / ".ok").exists():
        process(
            root,
            env,
            lock,
            "setup",
            [
                "-m",
                "pip",
                "install",
                "--only-binary=:all:",
                "--progress-bar",
                "off",
                "--target",
                str(deps),
                "--upgrade",
                "--index-url",
                "https://pypi.org/simple",
                "--retries",
                "4",
                "numpy==1.26.4",
                "pandas==2.3.3",
                "scipy==1.13.1",
                "scikit-learn==1.6.1",
                "joblib==1.5.3",
                "transformers==4.51.3",
                "huggingface-hub==0.34.4",
                "tokenizers==0.21.4",
                "sentencepiece==0.2.0",
                "tqdm==4.67.1",
                "catboost==1.2.8",
            ],
            limit,
        )
    process(
        root,
        env,
        lock,
        "probe",
        [
            "-c",
            """import transformers.utils.import_utils as u
u._torchvision_available=u._torchaudio_available=u._librosa_available=False
import torch, sklearn, transformers, catboost, numpy, pandas
from transformers import RobertaForQuestionAnswering, BertForSequenceClassification
print(torch.__version__,sklearn.__version__,transformers.__version__,catboost.__version__)""",
        ],
        limit,
    )
    (deps / ".ok").touch()
    return env


def run(root, volume, lock, start, finish_only=False):
    if (root / "complete.json").exists():
        print("Уже завершено", read(root / "complete.json"))
        return
    clock = root / "elapsed.json"
    previous = read(clock)["seconds"] if clock.exists() else 0
    origin = start - previous
    stop = threading.Event()

    def tick():
        while not stop.wait(10):
            write(clock, dict(seconds=time.time() - origin))

    worker = threading.Thread(target=tick, daemon=True)
    worker.start()
    try:
        schedule(root, volume, lock, origin, finish_only)
    finally:
        stop.set()
        worker.join()
        write(clock, dict(seconds=time.time() - origin))


def schedule(root, volume, lock, start, finish_only):
    end = start + 8 * 3600 - 90
    train_end = start + 7 * 3600
    print("Осталось минут до общего лимита", round((end - time.time()) / 60, 1))
    if time.time() >= end:
        raise TimeoutError("Восьмичасовой бюджет этого RUN исчерпан. Прогресс сохранён.")
    (root / "logs").mkdir(exist_ok=True)
    env = setup(root, volume, lock, min(time.time() + 1800, end))
    state = root / "status.json"
    events = read(state) if state.exists() else []

    def done(name):
        return (root / ("done_" + name + ".json")).is_file()

    def job(name, limit, required=False):
        if done(name):
            print("Готово ранее", name)
            return True
        now = time.time()
        try:
            if now + 5 >= limit:
                raise TimeoutError("Нет времени на " + name)
            process(root, env, lock, name, ["-u", "launch.py", str(root), name, str(limit)], limit)
            if not done(name):
                raise ValueError("Нет маркера завершения " + name)
            status = "ok"
        except (RuntimeError, TimeoutError, ValueError) as exc:
            status = str(exc)
            print("Остановлен этап", name, status, flush=True)
            if required:
                raise
        finally:
            events.append(
                dict(
                    name=name,
                    start=now,
                    seconds=time.time() - now,
                    status=locals().get("status", "interrupted"),
                )
            )
            write(state, events)
        if name not in ("primary", "leader", "qa"):
            archive(root, deadline=end)
        return done(name)

    job("control", min(end, time.time() + 240), True)
    if not (root / "selection.json").exists():
        if not finish_only and time.time() + 240 < train_end:
            job("smoke", min(train_end, time.time() + 240), True)

            def train(name, minutes, minimum=180):
                if done(name):
                    return True
                if time.time() + minimum >= train_end:
                    print("Пропуск по времени", name)
                    events.append(dict(name=name, status="budget"))
                    write(state, events)
                    return False
                return job(name, min(train_end, time.time() + minutes * 60))

            if not done("pool"):
                train("Q1", 32)
                train("Q2", 32)
            if done("Q1") or done("Q2"):
                job("pool", min(time.time() + 120, end), True)
                train("P1", 6, 60)
                for k in ("R0", "V0"):
                    train(k, 6, 60)
                for k in ("O0", "O1", "O2"):
                    if not train(k, 28):
                        break
                if all(done(k) for k in ("O0", "O1", "O2")):
                    for name, minutes in [
                        ("R1", 20),
                        ("V1", 12),
                        ("L1", 22),
                        ("R2", 27),
                        ("P2", 14),
                        ("V2", 28),
                        ("L2", 35),
                        ("R3", 35),
                        ("P3", 17),
                    ]:
                        train(name, minutes)
                else:
                    print("OOF не завершён, оставляем только независимые модели")
                    train("P2", 14)
        if not done("pool") and (done("Q1") or done("Q2")):
            job("pool", min(time.time() + 120, end), True)
        job("finalize", min(time.time() + 900, end - 1800), True)
    policy = read(root / "selection.json")
    print("Решение зафиксировано", policy)
    job("primary", end - 650, True)
    archive(root, deadline=end)
    job("qa", end - 550, True)
    if policy["leader"] != policy["primary"]:
        job("leader", end - 490, True)
    artifacts = dict(primary="answer.csv", qa="answer_qa.csv")
    if policy["leader"] != policy["primary"]:
        artifacts["leader"] = "answer_best_val.csv"
    for role, filename in artifacts.items():
        record = read(root / (role + "_submission.json"))
        if (
            record["model"] != policy[role]
            or record["rows"] != 3349
            or record["sha256"] != sha(root / filename)
        ):
            raise ValueError("Invalid submission " + filename)
    archive(root, deadline=end)
    archive(root, weights=True, deadline=end)
    result = dict(
        policy=policy,
        seconds=time.time() - start,
        submissions={p.name: sha(p) for p in root.glob("answer*.csv")},
        fallback=policy["primary"] == "Q0",
    )
    result["skipped"] = sorted(
        {e["name"] for e in events if e["status"] != "ok" and not done(e["name"])}
    )
    if result["fallback"]:
        print("ВНИМАНИЕ. Доступен только архивный Q0. Для нового обучения задайте другой RUN.")
    write(root / "complete.json", result)
    print("Готово", result, flush=True)
