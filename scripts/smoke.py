"""HTTP end-to-end smoke check against a running app, using a harmless test file.

Usage: python -m scripts.smoke --url http://127.0.0.1:8000
Makes one generation request. Deletes its own test source and chat afterwards.
"""
import argparse
import json
import time

import httpx


def run(url, extended=False):
    with httpx.Client(base_url=url, timeout=120) as client:
        client.post('/api/session').raise_for_status()
        response = client.post('/api/upload', files={'file':('smoke-test.txt', b'The fictional Aurora research project uses 42 sensors. Its lead researcher is Mira. The project started in 2024.')})
        response.raise_for_status()
        source = response.json()['id']
        try:
            for _ in range(90):
                rows = client.get('/api/sources').json()
                record = next(r for r in rows if r['id'] == source)
                if record['status'] == 'error':
                    raise RuntimeError(record['error'])
                if record['status'] == 'ready':
                    break
                time.sleep(2)
            else:
                raise RuntimeError('Ingestion timed out.')
            start = time.perf_counter()
            first_received = None
            done = None
            with client.stream('POST', '/api/chat', json={'question':'How many sensors does Aurora use?', 'mode':'fast', 'rerank':True}) as stream:
                stream.raise_for_status()
                for line in stream.iter_lines():
                    event = json.loads(line)
                    if event['type'] == 'token' and first_received is None:
                        first_received = round((time.perf_counter()-start)*1000)
                    if event['type'] == 'error':
                        raise RuntimeError(event['text'])
                    if event['type'] == 'done':
                        done = event
            if not done or '42' not in done['answer'] or not done['sources']:
                raise RuntimeError('Answer did not contain the expected fact and citation.')
            print(json.dumps({'status':'passed', 'answer':done['answer'], 'metrics':done['metrics'],
                              'http_first_token_ms':first_received, 'citations':len(done['sources'])}, indent=2))
        finally:
            client.delete('/api/sources/' + source)
        if extended:
            extended_checks(client)


def extended_checks(client):
    import io
    from PIL import Image, ImageDraw
    pending = []
    try:
        response = client.post('/api/web', json={'url':'https://example.com'})
        response.raise_for_status(); pending.append(response.json()['id'])
        picture = Image.new('RGB', (800, 350), 'white')
        draw = ImageDraw.Draw(picture)
        draw.text((45,50), 'Aurora experiment: 42 sensors', fill='black', font_size=32)
        draw.rectangle((50,130,350,200), fill='steelblue')
        draw.text((45,230), 'Status: operational', fill='black', font_size=28)
        data = io.BytesIO(); picture.save(data, format='PNG')
        response = client.post('/api/upload', files={'file':('smoke-diagram.png', data.getvalue(), 'image/png')})
        response.raise_for_status(); pending.append(response.json()['id'])
        response = client.post('/api/upload', files={'file':('smoke-hindi.txt', 'Aurora परियोजना में 42 सेंसर हैं। परियोजना की प्रमुख मीरा हैं।'.encode('utf-8'))})
        response.raise_for_status(); pending.append(response.json()['id'])
        for _ in range(90):
            rows = [r for r in client.get('/api/sources').json() if r['id'] in pending]
            failed = [r for r in rows if r['status'] == 'error']
            if failed:
                raise RuntimeError(str([(r['name'],r['error']) for r in failed]))
            if len(rows) == len(pending) and all(r['status'] == 'ready' for r in rows):
                break
            time.sleep(2)
        else:
            raise RuntimeError('Extended ingestion timed out.')
        response = client.post('/api/chat', json={'question':'Compare the sensor count in the image and Hindi document. How many sensors are there?',
            'mode':'research', 'language':'Hindi', 'source_ids':pending[1:], 'rerank':True})
        response.raise_for_status()
        events = [json.loads(line) for line in response.text.splitlines()]
        if events[-1]['type'] == 'error':
            raise RuntimeError(events[-1]['text'])
        result = events[-1]
        assert result['type'] == 'done' and ('42' in result['answer'] or '४२' in result['answer'])
        assert any('\u0900' <= char <= '\u097f' for char in result['answer']), 'Hindi response missing'
        assert result['sources'], 'Sources missing'
        print(json.dumps({'extended_status':'passed','webpage':'ready','vision':'ready','multilingual':'Hindi',
                          'research_route':result['metrics']['route'], 'answer':result['answer']}, ensure_ascii=True, indent=2))
    finally:
        for source in pending:
            client.delete('/api/sources/' + source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    try:
        run(args.url, args.extended)
    except Exception as exc:
        # HTTP errors can contain the public base URL but never server credentials.
        print('Smoke check failed:', str(exc))
        raise SystemExit(1)
