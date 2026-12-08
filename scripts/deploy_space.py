"""Deploy SourceRoom to a Hugging Face Space (Gradio SDK, free hardware).

Reads HF_TOKEN and the app's secrets from .env, uploads the code, stores the
secrets as hidden Space secrets and waits for the build. Never prints a secret.

Usage (PowerShell, from the project folder):
    .venv\\Scripts\\python.exe -m scripts.deploy_space [--space owner/name] [--no-wait]
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPACE = 'Aryan30122005/sourceroom'
# Hidden secrets: copied from .env when present. LangSmith is left out on purpose
# so a deployed site never sends users' prompts to a tracing service.
SECRETS = ('GEMINI_API_KEY', 'GOOGLE_CLIENT_ID', 'GOOGLE_CLIENT_SECRET', 'DATABASE_URL', 'ADMIN_EMAILS')
COPIED_VARIABLES = ('GEMINI_MODEL', 'GEMINI_FALLBACK_MODEL', 'LLM_PROVIDER', 'DAILY_MODEL_CALLS', 'MAX_USERS', 'FILE_STORE_MB')
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc')


def space_url(space):
    owner, name = space.split('/')
    return f'https://{owner.lower()}-{name.lower().replace("_", "-").replace(".", "-")}.hf.space'


def stage(folder):
    shutil.copytree(ROOT / 'src', folder / 'src', ignore=IGNORE)
    shutil.copytree(ROOT / 'web', folder / 'web', ignore=IGNORE)
    shutil.copy(ROOT / 'requirements.txt', folder / 'requirements.txt')
    for name in ('app.py', 'README.md'):
        shutil.copy(ROOT / 'deploy' / 'hf_space' / name, folder / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--space', default=DEFAULT_SPACE)
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args()
    env = {k: (v or '').strip() for k, v in dotenv_values(ROOT / '.env').items()}
    token = env.get('HF_TOKEN', '')
    if not token.startswith('hf_'):
        sys.exit('HF_TOKEN missing from .env. Create a Write token at https://huggingface.co/settings/tokens '
                 'and add the line HF_TOKEN=hf_... to .env.')
    api = HfApi(token=token)
    print(f'Signed in to Hugging Face as {api.whoami()["name"]}')
    url = space_url(args.space)

    for key in SECRETS:
        if env.get(key):
            api.add_space_secret(args.space, key, env[key])
            print(f'  secret   {key}: set')
        else:
            print(f'  secret   {key}: not in .env, skipped')
    variables = {key: env[key] for key in COPIED_VARIABLES if env.get(key)}
    variables.update({'PUBLIC_URL': url, 'COOKIE_SECURE': 'true', 'TRUSTED_CLIENT_IP_HEADER': 'X-Forwarded-For',
                      'MODEL_DEVICE': 'cpu', 'RAG_DATA_DIR': '/tmp/sourceroom', 'GRADIO_SSR_MODE': 'false'})
    for key, value in variables.items():
        api.add_space_variable(args.space, key, value)
        print(f'  variable {key}: set')

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stage(folder)
        commit = api.upload_folder(repo_id=args.space, repo_type='space', folder_path=folder,
                                   commit_message='Deploy SourceRoom',
                                   delete_patterns=['src/**', 'web/**', '*.py', 'requirements.txt'])
    print(f'Uploaded: {commit.commit_url}')
    if args.no_wait:
        return

    print('Waiting for the Space to build and start (first build takes several minutes)...')
    last = None
    for _ in range(120):
        runtime = api.get_space_runtime(args.space)
        if runtime.stage != last:
            print(f'  {runtime.stage} (hardware: {runtime.hardware})')
            last = runtime.stage
        if runtime.stage == 'RUNNING':
            break
        if runtime.stage in ('BUILD_ERROR', 'RUNTIME_ERROR', 'CONFIG_ERROR', 'NO_APP_FILE'):
            sys.exit(f'The Space failed ({runtime.stage}). See the logs at https://huggingface.co/spaces/{args.space}')
        time.sleep(15)
    else:
        sys.exit('Still not running after 30 minutes; check the Space page.')
    for _ in range(40):
        try:
            with urllib.request.urlopen(url + '/api/health', timeout=10) as response:
                body = json.loads(response.read())
            if body.get('status') == 'ok':
                print(f"Health check OK: storage={body.get('storage')}, google_enabled={body.get('google_enabled')}")
                break
            last_error = 'unexpected health response'
            time.sleep(15)
        except Exception as exc:
            last_error = type(exc).__name__
            time.sleep(15)
    else:
        sys.exit(f'Space is running but /api/health did not answer ({last_error}).')
    print(f'\nLive at {url}\nAdd this redirect URI in Google Cloud: {url}/auth/callback')


if __name__ == '__main__':
    main()
