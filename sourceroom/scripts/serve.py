"""Start the laptop demo with GPU retrieval and optional HTTPS-only cookies."""
import argparse
import os


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--warm', action='store_true')
    parser.add_argument('--model', default=None)
    args = parser.parse_args()
    os.environ['MODEL_DEVICE'] = 'cpu' if args.cpu else 'cuda'
    os.environ['COOKIE_SECURE'] = 'true' if args.public else 'false'
    if args.warm:
        os.environ['WARM_MODELS'] = 'true'
    if args.model:
        os.environ['GEMINI_MODEL'] = args.model
    import uvicorn
    uvicorn.run('src.main:app', host='127.0.0.1', port=8000, workers=1, proxy_headers=False)
