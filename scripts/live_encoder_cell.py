# Keep the original Live archive and run identity for interrupted sessions.
import time

encoder_env = runner.setup(root, volume, lock, time.time() + 1800)
encoder_env["HF_HUB_OFFLINE"] = "0"
encoder_env["TRANSFORMERS_OFFLINE"] = "0"

def live_step(cmd, tag):
    if tag in ("val_qa", "test_qa", "val_pool", "test_pool"):
        print(tag, "→ Stage 5 / Transformers 4.51.3", flush=True)
        return runner.process(root, encoder_env, lock, tag,
                              ["-u", "launch.py", *cmd[-4:]], time.time() + 8*3600)
    return logged(cmd, tag)

runner.run(volume, root, weights, lock, python, env, live_step)
