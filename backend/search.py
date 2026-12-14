import httpx


class TavilySearch:

    def __init__(self, api_key: str = "", transport=None):
        self.api_key = api_key
        self.transport = transport

    async def search(self, query: str) -> list[dict]:
        if self.api_key:
            headers = {"Authorization": f"Bearer {self.api_key}"}
        else:
            headers = {"X-Tavily-Access-Mode": "keyless"}

        async with httpx.AsyncClient(timeout=30, transport=self.transport) as client:
            response = await client.post(
                "https://api.tavily.com/search",
                headers=headers,
                json={"query": query[:400], "max_results": 3},
            )
            response.raise_for_status()

        return response.json()["results"]