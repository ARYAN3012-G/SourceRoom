"""Hugging Face Space entry point (Gradio SDK).

Free Spaces now need the Gradio SDK, which runs `python app.py` and expects a
web server on port 7860. This starts the normal SourceRoom FastAPI app there
and mounts a tiny Gradio status page at /gradio so the Space type is satisfied.
The SourceRoom pages and API are unchanged.
"""
import os

# Gradio 6 otherwise starts a Node.js server-side-rendering process on port
# 7860 itself, which leaves no room for SourceRoom. Must be set before import.
os.environ['GRADIO_SSR_MODE'] = 'false'

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

try:  # Present only on ZeroGPU hardware. SourceRoom itself runs on the CPU.
    import spaces

    @spaces.GPU
    def gpu_unused():
        """ZeroGPU needs one registered function at startup; SourceRoom never calls it."""
        return None
except ImportError:
    spaces = None

os.environ.setdefault('MODEL_DEVICE', 'cpu')
os.environ.setdefault('RAG_DATA_DIR', '/tmp/sourceroom')

from src.main import app  # noqa: E402  (after the environment defaults above)

with gr.Blocks(title='SourceRoom status') as status:
    gr.Markdown('SourceRoom is running. Open the [home page](/) to use it.')

app = gr.mount_gradio_app(app, status, path='/gradio')

def report_listeners():
    """Log which processes listen on TCP ports (Linux /proc), to diagnose port clashes."""
    try:
        listening = set()
        for table in ('/proc/net/tcp', '/proc/net/tcp6'):
            for line in open(table).read().splitlines()[1:]:
                parts = line.split()
                if parts[3] == '0A':  # LISTEN
                    listening.add((int(parts[1].split(':')[1], 16), parts[9]))
        owners = {}
        for pid in filter(str.isdigit, os.listdir('/proc')):
            try:
                for fd in os.listdir(f'/proc/{pid}/fd'):
                    link = os.readlink(f'/proc/{pid}/fd/{fd}')
                    if link.startswith('socket:['):
                        owners[link[8:-1]] = (pid, open(f'/proc/{pid}/cmdline').read().replace('\0', ' ')[:160])
            except OSError:
                pass
        print(f'[startup] pid={os.getpid()} argv={__import__("sys").argv}', flush=True)
        for port, inode in sorted(listening):
            print(f'[startup] listening port {port}: {owners.get(inode, ("?", "?"))}', flush=True)
    except Exception as exc:
        print(f'[startup] listener report failed: {exc!r}', flush=True)


print(f'[startup] app.py imported as {__name__}', flush=True)

if __name__ == '__main__':
    report_listeners()
    uvicorn.run(app, host='0.0.0.0', port=int(os.environ.get('PORT', '7860')), workers=1, proxy_headers=False)
