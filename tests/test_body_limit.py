import asyncio

from src.body_limit import BodyLimitMiddleware


def test_chunked_upload_limit_before_parser():
    sent = []
    chunks = iter([{'type':'http.request','body':b'1234','more_body':True},
                   {'type':'http.request','body':b'5678','more_body':False}])
    async def receive():
        return next(chunks)
    async def send(message):
        sent.append(message)
    async def app(scope, receive, send):
        await receive()
        await receive()
        raise AssertionError('Oversized upload was not stopped')
    asyncio.run(BodyLimitMiddleware(app, 6)({'type':'http'}, receive, send))
    assert sent[0]['status'] == 413
