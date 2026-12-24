"""Optional stdlib HTTP client and tool registration for EEG-Agent-RAG.

Uses only the Python standard library (urllib.request) so EEG-Agent-Core keeps
zero extra default dependencies.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import TYPE_CHECKING, Any

from .schema import RagRetrieveArgs

if TYPE_CHECKING:
    from .tools import EEGTools

RAG_TOOL_NAME = 'lookup_eeg_evidence'
RAG_EVIDENCE_NOTE = (
    'Retrieved literature/protocol excerpts; verify applicability to the current EEG recording.'
)


class RAGClient:
    """Minimal stdlib HTTP client for a standalone EEG-Agent-RAG service."""

    def __init__(self, base_url: str, api_key: str = '', timeout: float = 30.0):
        cleaned = (base_url or '').strip().rstrip('/')
        if not cleaned:
            raise ValueError('RAG base_url must be a non-empty URL')
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError(f'Invalid RAG base_url: {base_url!r}')
        if timeout <= 0:
            raise ValueError('RAG timeout must be positive')
        self.base_url = cleaned
        self.api_key = api_key or ''
        self.timeout = float(timeout)

    def _headers(self, *, has_body: bool = False) -> dict[str, str]:
        headers = {'Accept': 'application/json'}
        if has_body:
            headers['Content-Type'] = 'application/json'
        if self.api_key:
            headers['X-API-Key'] = self.api_key
        return headers

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f'{self.base_url}{path}'
        body = (
            json.dumps(payload, ensure_ascii=False).encode('utf-8')
            if payload is not None
            else None
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers=self._headers(has_body=body is not None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode('utf-8', errors='replace')
        except urllib.error.HTTPError as exc:
            detail = ''
            try:
                detail = exc.read().decode('utf-8', errors='replace').strip()[:500]
            except Exception:
                detail = str(exc.reason or '')
            raise RuntimeError(
                f'RAG service HTTP {exc.code} for {method} {path}: {detail or exc.reason}'
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f'RAG service connection failed for {method} {path}: {exc.reason}'
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f'RAG service request failed for {method} {path}: {exc}'
            ) from exc

        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f'RAG service returned invalid JSON for {method} {path}: {exc}'
            ) from exc

    def health(self) -> dict[str, Any]:
        data = self._request('GET', '/health')
        if not isinstance(data, dict):
            raise RuntimeError('RAG service /health returned non-object JSON')
        return data

    def retrieve(self, args: RagRetrieveArgs | dict[str, Any]) -> dict[str, Any]:
        parsed = args if isinstance(args, RagRetrieveArgs) else RagRetrieveArgs.model_validate(args)
        payload: dict[str, Any] = {
            'query': parsed.query,
            'top_k': parsed.top_k,
            'mode': parsed.mode,
        }
        if parsed.year_from is not None:
            payload['year_from'] = parsed.year_from
        if parsed.year_to is not None:
            payload['year_to'] = parsed.year_to
        if parsed.source is not None:
            payload['source'] = parsed.source
        if parsed.rerank is not None:
            payload['rerank'] = parsed.rerank

        data = self._request('POST', '/v1/retrieve', payload=payload)
        if not isinstance(data, dict):
            raise RuntimeError('RAG service /v1/retrieve returned non-object JSON')

        raw_hits = data.get('results') if 'results' in data else data.get('hits', [])
        if not isinstance(raw_hits, list):
            raise RuntimeError('RAG service /v1/retrieve returned invalid results list')
        hits = [item for item in raw_hits if isinstance(item, dict)]

        citations: list[dict[str, Any]] = []
        for idx, hit in enumerate(hits, start=1):
            content = str(
                hit.get('content') or hit.get('snippet') or hit.get('text') or ''
            ).strip()
            score = (
                hit.get('rerank_score')
                if hit.get('rerank_score') is not None
                else hit.get('score')
            )
            citations.append({
                'id': f'S{idx}',
                'title': hit.get('title', ''),
                'source': hit.get('source', ''),
                'year': hit.get('year'),
                'doi': hit.get('doi', ''),
                'page': hit.get('page'),
                'section': hit.get('section', ''),
                'score': score,
                'snippet': content[:400],
            })

        return {
            'query': str(data.get('query') or parsed.query),
            'mode': parsed.mode,
            'hit_count': len(hits),
            'hits': hits,
            'citations': citations,
            'rag_base_url': self.base_url,
            'note': RAG_EVIDENCE_NOTE,
        }

    def list_documents(self, limit: int = 50) -> dict[str, Any]:
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise ValueError('limit must be an integer between 1 and 1000')
        query = urllib.parse.urlencode({'limit': limit})
        data = self._request('GET', f'/v1/documents?{query}')
        if isinstance(data, list):
            return {
                'count': len(data),
                'documents': data,
                'rag_base_url': self.base_url,
            }
        if isinstance(data, dict):
            docs = data.get('documents')
            result = dict(data)
            if isinstance(docs, list) and 'count' not in result:
                result['count'] = len(docs)
            result.setdefault('rag_base_url', self.base_url)
            return result
        raise RuntimeError('RAG service /v1/documents returned unexpected JSON payload')


def register_rag_tool(
    tools: EEGTools,
    *,
    base_url: str = '',
    api_key: str = '',
    timeout: float = 30.0,
    client: RAGClient | None = None,
) -> RAGClient:
    """Register (or replace) ``lookup_eeg_evidence`` on an ``EEGTools`` instance."""
    rag_client = client if client is not None else RAGClient(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
    )
    if RAG_TOOL_NAME in tools.registry:
        tools.unregister_tool(RAG_TOOL_NAME)
    tools.register_tool(
        RAG_TOOL_NAME,
        'Retrieve EEG literature, clinical guidelines, and preprocessing protocol excerpts from the local RAG knowledge base with [S#] citations.',
        RagRetrieveArgs,
        rag_client.retrieve,
        parallel_safe=True,
    )
    return rag_client
