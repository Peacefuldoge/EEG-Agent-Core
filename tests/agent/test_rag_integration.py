"""Offline integration tests for EEG-Agent-RAG client, tool, and EEGSession wiring."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import ValidationError

import eeg_agent
from eeg_agent import EEGSession, EEGTools, RAGClient, RagRetrieveArgs, register_rag_tool


def _make_stub_server(expected_api_key: str = 'secret-key'):
    recorded: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, status: int, body: Any):
            raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_key(self) -> bool:
            key = self.headers.get('X-API-Key', '')
            if expected_api_key and key != expected_api_key:
                self._send_json(401, {'detail': 'Invalid API key'})
                return False
            return True

        def do_GET(self):
            parsed = urlparse(self.path)
            recorded.append({
                'method': 'GET',
                'path': parsed.path,
                'query': parse_qs(parsed.query),
                'api_key': self.headers.get('X-API-Key'),
            })
            if parsed.path == '/health':
                if not self._check_key():
                    return
                self._send_json(200, {
                    'status': 'ok',
                    'milvus': 'connected',
                    'collection': 'eeg_literature',
                })
                return
            if parsed.path == '/v1/documents':
                if not self._check_key():
                    return
                limit = int(parse_qs(parsed.query).get('limit', ['50'])[0])
                docs = [
                    {
                        'document_id': 'doc-1',
                        'title': 'IFCN EEG Guidelines',
                        'source': 'ifcn',
                        'doi': '10.1016/j.clinph.2020.01.001',
                        'year': 2020,
                        'license': 'cc-by',
                        'status': 'indexed',
                        'chunk_count': 12,
                    },
                    {
                        'document_id': 'doc-2',
                        'title': 'PREP Pipeline Paper',
                        'source': 'frontiers',
                        'doi': '10.3389/fninf.2015.00016',
                        'year': 2015,
                        'license': 'cc-by',
                        'status': 'indexed',
                        'chunk_count': 8,
                    },
                ][:limit]
                self._send_json(200, docs)
                return
            self._send_json(404, {'detail': 'Not found'})

        def do_POST(self):
            parsed = urlparse(self.path)
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(length).decode('utf-8') if length else '{}'
            payload = json.loads(raw)
            recorded.append({
                'method': 'POST',
                'path': parsed.path,
                'payload': payload,
                'api_key': self.headers.get('X-API-Key'),
            })
            if parsed.path == '/v1/retrieve':
                if not self._check_key():
                    return
                if payload.get('query') == '__trigger_500__':
                    self._send_json(500, {'detail': 'Internal retrieval failure'})
                    return
                self._send_json(200, {
                    'query': payload['query'],
                    'results': [
                        {
                            'chunk_id': 'c1',
                            'document_id': 'doc-1',
                            'content': 'Alpha asymmetry is typically computed over F3/F4 in 8-13 Hz.',
                            'title': 'Frontal Alpha Asymmetry Guidelines',
                            'source': 'pubmed',
                            'doi': '10.1000/faa.2021',
                            'year': 2021,
                            'page': 4,
                            'section': 'Methods',
                            'score': 0.88,
                            'rerank_score': 0.94,
                        },
                        {
                            'chunk_id': 'c2',
                            'document_id': 'doc-2',
                            'content': 'Avoid aggressive high-pass filtering above 1 Hz for ERP analysis.',
                            'title': 'ERP Filtering Best Practices',
                            'source': 'ifcn',
                            'doi': '10.1000/erp.2019',
                            'year': 2019,
                            'page': 11,
                            'section': 'Preprocessing',
                            'score': 0.79,
                            'rerank_score': None,
                        },
                    ],
                })
                return
            self._send_json(404, {'detail': 'Not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{server.server_address[1]}'
    return server, thread, base_url, recorded


def test_public_exports_and_version():
    assert eeg_agent.__version__.startswith('0.4.')
    assert eeg_agent.RAGClient is RAGClient
    assert eeg_agent.RagRetrieveArgs is RagRetrieveArgs
    assert eeg_agent.register_rag_tool is register_rag_tool


def test_rag_retrieve_args_strict_validation():
    default = RagRetrieveArgs(query='alpha asymmetry')
    assert default.top_k == 5
    assert default.mode == 'hybrid'
    assert default.year_from is None
    assert default.year_to is None
    assert default.source is None
    assert default.rerank is None

    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='')
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='x' * 2001)
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='ok', top_k=0)
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='ok', top_k=21)
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='ok', mode='bm25')  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='ok', year_from=2024, year_to=2020)
    with pytest.raises(ValidationError):
        RagRetrieveArgs(query='ok', extra_field=True)  # type: ignore[call-arg]


def test_rag_client_endpoints_auth_and_errors():
    server, _, base_url, recorded = _make_stub_server(expected_api_key='tok-123')
    try:
        client = RAGClient(base_url=base_url + '/', api_key='tok-123', timeout=5.0)
        assert client.base_url == base_url

        health = client.health()
        assert health['status'] == 'ok'
        assert health['milvus'] == 'connected'
        assert recorded[-1]['api_key'] == 'tok-123'

        docs = client.list_documents(limit=1)
        assert docs['count'] == 1
        assert len(docs['documents']) == 1
        assert docs['documents'][0]['document_id'] == 'doc-1'
        assert docs['rag_base_url'] == base_url
        assert recorded[-1]['query'] == {'limit': ['1']}

        res = client.retrieve({
            'query': 'frontal alpha asymmetry',
            'top_k': 3,
            'mode': 'dense',
            'year_from': 2018,
            'year_to': 2024,
            'source': 'pubmed',
            'rerank': True,
        })
        assert recorded[-1]['payload'] == {
            'query': 'frontal alpha asymmetry',
            'top_k': 3,
            'mode': 'dense',
            'year_from': 2018,
            'year_to': 2024,
            'source': 'pubmed',
            'rerank': True,
        }
        assert res['query'] == 'frontal alpha asymmetry'
        assert res['mode'] == 'dense'
        assert res['hit_count'] == 2
        assert len(res['hits']) == 2
        assert res['rag_base_url'] == base_url
        assert 'verify applicability' in res['note']
        assert [c['id'] for c in res['citations']] == ['S1', 'S2']
        assert res['citations'][0]['score'] == 0.94
        assert res['citations'][0]['title'] == 'Frontal Alpha Asymmetry Guidelines'
        assert res['citations'][0]['doi'] == '10.1000/faa.2021'
        assert res['citations'][1]['score'] == 0.79

        # Wrong API key -> clean RuntimeError with 401 and body detail
        bad_key_client = RAGClient(base_url=base_url, api_key='wrong', timeout=5.0)
        with pytest.raises(RuntimeError, match='401'):
            bad_key_client.health()

        # Server 500 -> clean RuntimeError with 500 and body detail
        with pytest.raises(RuntimeError, match='500'):
            client.retrieve({'query': '__trigger_500__'})
    finally:
        server.shutdown()
        server.server_close()

    # Closed server -> clean RuntimeError on connection failure
    dead_client = RAGClient(base_url=base_url, api_key='tok-123', timeout=2.0)
    with pytest.raises(RuntimeError, match='connection failed|request failed'):
        dead_client.health()


def test_register_rag_tool_and_parallel_safe(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    out = tmp_path / 'out'
    tools = EEGTools(data, out)

    server, _, base_url, _ = _make_stub_server(expected_api_key='')
    try:
        client1 = register_rag_tool(tools, base_url=base_url)
        spec = tools.registry['lookup_eeg_evidence']
        assert spec.parallel_safe is True
        assert spec.args is RagRetrieveArgs

        # Re-registering cleanly replaces without error
        client2 = register_rag_tool(tools, base_url=base_url, timeout=10.0)
        assert client2 is not client1
        assert tools.registry['lookup_eeg_evidence'].parallel_safe is True

        result = tools.invoke('lookup_eeg_evidence', {'query': 'ICA artifact rejection'})
        assert result['hit_count'] == 2
        assert result['citations'][0]['id'] == 'S1'

        # Verify analyze_connectivity description mentions all 6 methods
        conn_desc = tools.registry['analyze_connectivity'].description.lower()
        for method in ('pearson', 'coh', 'imcoh', 'plv', 'pli', 'wpli'):
            assert method in conn_desc
    finally:
        server.shutdown()
        server.server_close()


def test_session_rag_wiring_kwargs_env_and_disabled(monkeypatch, tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    out = tmp_path / 'out'

    for var in ('EEG_RAG_BASE_URL', 'RAG_BASE_URL', 'EEG_RAG_API_KEY', 'RAG_API_KEY'):
        monkeypatch.delenv(var, raising=False)

    # Disabled by default
    s_off = EEGSession(data_root=data, output_root=out, checkpoint=False)
    assert s_off.rag_enabled is False
    assert s_off.rag_client is None
    assert 'lookup_eeg_evidence' not in s_off.tools.registry
    with pytest.raises(RuntimeError, match='not enabled'):
        s_off.query_rag('alpha band')

    server, _, base_url, recorded = _make_stub_server(expected_api_key='env-key')
    try:
        # Wired via explicit kwargs
        s_kw = EEGSession(
            data_root=data,
            output_root=out,
            checkpoint=False,
            rag_base_url=base_url,
            rag_api_key='env-key',
            rag_timeout=5.0,
        )
        assert s_kw.rag_enabled is True
        assert s_kw.tools.registry['lookup_eeg_evidence'].parallel_safe is True
        out_kw = s_kw.query_rag('resting state alpha', top_k=2, mode='hybrid')
        assert out_kw['hit_count'] == 2
        assert recorded[-1]['api_key'] == 'env-key'
        assert recorded[-1]['payload'] == {'query': 'resting state alpha', 'top_k': 2, 'mode': 'hybrid'}

        # Wired via environment variables
        monkeypatch.setenv('EEG_RAG_BASE_URL', base_url)
        monkeypatch.setenv('EEG_RAG_API_KEY', 'env-key')
        s_env = EEGSession(data_root=data, output_root=out, checkpoint=False)
        assert s_env.rag_enabled is True
        out_env = s_env.query_rag('notch filter 50 Hz')
        assert out_env['hit_count'] == 2

        # Wired via injected rag_client
        monkeypatch.delenv('EEG_RAG_BASE_URL', raising=False)
        monkeypatch.delenv('EEG_RAG_API_KEY', raising=False)
        injected = RAGClient(base_url=base_url, api_key='env-key', timeout=5.0)
        s_client = EEGSession(
            data_root=data,
            output_root=out,
            checkpoint=False,
            rag_client=injected,
        )
        assert s_client.rag_enabled is True
        assert s_client.rag_client is injected
        assert s_client.query_rag('wPLI connectivity')['hit_count'] == 2
    finally:
        server.shutdown()
        server.server_close()
