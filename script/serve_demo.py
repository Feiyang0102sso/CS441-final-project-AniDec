"""Start the original Gradio UI and record its actual local address."""
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
(ROOT / '.local_demo').mkdir(exist_ok=True)

import torch
torch.set_num_threads(4)
from app import build_ui

demo = build_ui()
_, url, _ = demo.launch(server_name='127.0.0.1', server_port=None,
                         prevent_thread_lock=True, inbrowser=False)
(ROOT / '.local_demo' / 'server_info.json').write_text(
    json.dumps({'pid': os.getpid(), 'url': url}), encoding='utf-8')
threading.Event().wait()
