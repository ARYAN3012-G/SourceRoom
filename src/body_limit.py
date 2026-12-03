from starlette.responses import PlainTextResponse


class BodyTooLarge(Exception):
    pass


class BodyLimitMiddleware:
    """Enforce streamed body limits before multipart parsing, including chunked uploads."""
    def __init__(self, app, maximum):
        self.app, self.maximum = app, maximum

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        total = 0
        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get('body', b''))
            if total > self.maximum:
                raise BodyTooLarge()
            return message
        try:
            await self.app(scope, limited_receive, send)
        except BodyTooLarge:
            await PlainTextResponse('Upload exceeds 10 MB.', status_code=413)(scope, receive, send)
