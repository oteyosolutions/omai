import asyncio

import httpx


class RetryTransport(httpx.AsyncBaseTransport):

    def __init__(self, inner=None, retries: int = 3):
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.retries = retries

    async def handle_async_request(self, request):
        for attempt in range(self.retries + 1):
            response = await self.inner.handle_async_request(request)

            if response.status_code != 429 or attempt == self.retries:
                return response

            wait = float(response.headers.get("retry-after", 10))
            await response.aclose()
            await asyncio.sleep(min(wait, 60))