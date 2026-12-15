"""Chapter 20: deployment and infrastructure."""

import json
import pathlib

import pytest

from raglab.api.service import RAGService
from raglab.core.config import Settings, load_settings
from raglab.core.errors import AccessDeniedError, ConfigurationError
from raglab.core.types import Chunk
from raglab.generation.pipeline import RAGPipeline
from raglab.ops.autoscale import capped_by_downstream, hpa_desired, queue_desired
from raglab.ops.backup import make_manifest, verify_restore
from raglab.ops.cache import RedisCache
from raglab.ops.dr import check_dr_plan
from raglab.ops.events import IngestHandler
from raglab.ops.ha import FailoverLLM, chain_availability, redundant_availability
from raglab.ops.release import canary_decision, in_rollout
from raglab.ops.tasks import reembed_document
from raglab.providers.fakes import FakeChatModel, HashEmbedder
from raglab.retrieval.dense import DenseRetriever
from raglab.security.auth import Principal
from raglab.stores.memory import InMemoryVectorStore
from raglab.stores.pgvector import SEARCH_SQL, SearchScope, to_pgvector

ROOT = pathlib.Path(__file__).resolve().parents[2]


TENANT = Principal("u1", "acme", groups=frozenset({"hr"}))


def make_service(texts, answer="Twenty days of leave [1]."):
    embedder = HashEmbedder()
    store = InMemoryVectorStore(embedder.dimension)
    chunks = [
        Chunk(f"c{i}", "leave-policy", t, {"tenant_id": "acme", "acl_groups": ["hr"]})
        for i, t in enumerate(texts, 1)
    ]
    if chunks:
        store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    pipeline = RAGPipeline(
        FakeChatModel(responses=[answer]), DenseRetriever(embedder, store), min_score=0.1
    )
    return RAGService(
        Settings(top_k=3), pipeline, checks={"db": lambda: True, "redis": lambda: True}
    )


def test_settings_from_environment():
    s = load_settings(
        {
            "RAGLAB_ENV": "staging",
            "RAGLAB_TOP_K": "8",
            "RAGLAB_INDEX_VERSION": "v7",
            "RAGLAB_LLM__MODEL": "m",
        }
    )
    assert (s.env, s.top_k, s.index_version, s.llm.model) == ("staging", 8, "v7", "m")


def test_prod_refuses_fake_providers():
    with pytest.raises(ConfigurationError, match="fake"):
        load_settings({"RAGLAB_ENV": "prod"})


def test_service_answers_scoped_to_principal_and_abstains():
    out = make_service(["Employees get twenty days of leave."]).answer(
        "leave days?", TENANT
    )
    assert out.citations == ["c1"] and not out.abstained
    other = Principal("u2", "globex", groups=frozenset({"hr"}))
    assert (
        make_service(["Employees get twenty days of leave."])
        .answer("leave?", other)
        .abstained
    )
    assert make_service([]).answer("leave?", TENANT).abstained
    svc = make_service([])
    svc.checks = {**svc.checks, "db": lambda: (_ for _ in ()).throw(ConnectionError())}
    assert svc.ready() == {"db": False, "redis": True}


def test_fastapi_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from raglab.api.app import create_app

    def auth(token):
        if token != "good":
            raise AccessDeniedError("bad token")
        return TENANT

    started = []
    service = make_service(["Employees get twenty days of leave."])
    app = create_app(service, auth, on_startup=lambda: started.append(1))
    with TestClient(app) as client:
        assert started == [1]
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        assert client.post("/v1/query", json={"question": "x"}).status_code == 401
        r = client.post(
            "/v1/query",
            json={"question": "leave days?"},
            headers={"Authorization": "Bearer good", "x-request-id": "abc"},
        )
        assert r.status_code == 200 and r.json()["citations"] == ["c1"]
        assert r.headers["x-request-id"] == "abc"
        assert (
            client.post(
                "/v1/query", json={"question": ""}, headers={"Authorization": "Bearer good"}
            ).status_code
            == 422
        )
        s = client.post(
            "/v1/query/stream",
            json={"question": "leave days?"},
            headers={"Authorization": "Bearer good"},
        )
        assert s.headers["content-type"].startswith("text/event-stream")
        assert '"done": true' in s.text


class FakeRedis:
    def __init__(self):
        self.data = {}

    def get(self, k):
        return self.data.get(k)

    def set(self, k, v, ex=None, nx=False):
        if nx and k in self.data:
            return None
        self.data[k] = v
        return True

    def delete(self, k):
        self.data.pop(k, None)


class DownRedis:
    def get(self, k):
        raise ConnectionError()

    def set(self, *a, **kw):
        raise ConnectionError()

    def delete(self, k):
        raise ConnectionError()


def test_redis_cache_versioned_keys_and_compute_once():
    cache = RedisCache(FakeRedis())
    k7 = cache.key("q", "acme", "v7", "what is pto")
    assert k7.startswith("rag:q:acme:v7:") and k7 != cache.key(
        "q", "acme", "v8", "what is pto"
    )
    calls = []
    for _ in range(3):
        assert cache.get_or_compute(k7, lambda: calls.append(1) or {"a": 1}) == {"a": 1}
    assert len(calls) == 1


def test_redis_cache_degrades_when_down():
    cache = RedisCache(DownRedis())
    assert cache.get_json("k") is None
    assert cache.get_or_compute("k", lambda: 42) == 42


def test_pgvector_query_is_parameterised_and_permission_filtered():
    scope = SearchScope.from_filters({"tenant_id": "acme", "acl_groups": ["hr"]})
    assert scope == SearchScope("acme", frozenset({"hr"}))
    assert to_pgvector([0.1, 0.2]) == "[0.100000,0.200000]"
    assert "acl_groups &&" in SEARCH_SQL and "tenant_id = %(tenant)s" in SEARCH_SQL
    with pytest.raises(AccessDeniedError):
        SearchScope.from_filters({"tenant_id": "acme", "acl_groups": []})


def test_ingest_handler_idempotent_with_dead_letter():
    applied, dlq = [], []
    flaky = {"n": 0}

    def apply(e):
        if e.document_id == "bad":
            raise RuntimeError("parse failed")
        if e.document_id == "flaky" and flaky["n"] == 0:
            flaky["n"] += 1
            raise TimeoutError()
        applied.append(e.document_id)

    h = IngestHandler(apply, lambda raw, err: dlq.append(err))
    ev = lambda d: json.dumps(
        {
            "event_id": d + "1",
            "type": "document.upserted",
            "tenant": "t",
            "document_id": d,
            "content_hash": "h",
        }
    ).encode()
    assert h.handle(ev("a")) == "applied" and h.handle(ev("a")) == "duplicate"
    assert h.handle(ev("flaky")) == "applied"
    assert h.handle(ev("bad")) == "dead_letter" and "parse failed" in dlq[-1]
    assert h.handle(b"not json") == "dead_letter"
    assert applied == ["a", "flaky"]


def test_reembed_task_skips_current_version():
    store = {
        "d1": [
            {"id": "c1", "text": "a", "index_version": "v7"},
            {"id": "c2", "text": "b", "index_version": "v8"},
        ]
    }
    saved = []
    out = reembed_document(
        "d1",
        "v8",
        store.get,
        lambda ts: [[1.0]] * len(ts),
        lambda d, v, cs: saved.extend(cs) or len(cs),
    )
    assert out["embedded"] == 1 and saved[0]["id"] == "c1"
    again = reembed_document("d1", "v8", lambda d: saved, lambda ts: [], lambda *a: 0)
    assert again["skipped"]


def test_autoscaling_rules():
    assert hpa_desired(4, 90, 60, min_r=3, max_r=30) == 6
    assert hpa_desired(4, 63, 60, min_r=3, max_r=30) == 4  # within tolerance
    assert hpa_desired(4, 5, 60, min_r=3, max_r=30) == 3
    assert queue_desired(120_000, 25, 1800) == 3
    capped = capped_by_downstream(10, 5, 30, 100, 10)
    assert capped == {"replicas": 6, "capped": True, "cap": 6}


def test_availability_and_failover():
    chain = chain_availability(0.999, 0.9995, 0.9995)
    assert chain == pytest.approx(0.998, abs=1e-4)
    assert redundant_availability(0.999, 2) == pytest.approx(0.999999)
    clock = [0.0]

    def primary(m):
        raise TimeoutError()

    calls = []
    llm = FailoverLLM(
        [("primary", primary), ("secondary", lambda m: calls.append(1) or {"text": "ok"})],
        cooldown_s=30,
        clock=lambda: clock[0],
    )
    assert llm([])["provider"] == "secondary"
    assert llm([])["provider"] == "secondary" and "primary" in llm.down_until
    with pytest.raises(RuntimeError):
        FailoverLLM([("p", primary)])([])


def test_dr_plan_flags_slow_index_rebuild():
    assets = [
        {"name": "postgres", "backup_interval_h": 0.1, "restore_h": 1.0},
        {
            "name": "vector index",
            "backup_interval_h": 999,
            "restore_h": 999,
            "rebuildable": True,
            "rebuild_h": 30,
        },
    ]
    problems = check_dr_plan(
        assets, rpo_target_h=0.25, rto_target_h=4, strategy="pilot_light"
    )
    assert problems == ["vector index: recovery takes 30h, RTO is 4h"]
    assert check_dr_plan([], 1, 1, "backup_restore")[0].startswith("strategy")


def test_restore_verification_catches_resurrected_deletions():
    tables = {
        "documents": [{"id": "d1"}, {"id": "d2"}],
        "chunks": [{"id": "c1", "document_id": "d1"}, {"id": "c2", "document_id": "d2"}],
    }
    manifest = make_manifest(tables, "v7", "embed-v3")
    assert verify_restore(manifest, tables) == []
    assert verify_restore(manifest, tables, {"d2"}) == ["replay deletions for ['d2']"]
    broken = {"documents": [{"id": "d1"}], "chunks": tables["chunks"]}
    probs = verify_restore(manifest, broken)
    assert any("checksum" in p for p in probs) and any(
        "missing documents" in p for p in probs
    )


def test_canary_gate_and_rollout_buckets():
    base = {
        "error_rate": 0.01,
        "p95_latency_ms": 2000,
        "abstain_rate": 0.10,
        "thumbs_down_rate": 0.05,
        "faithfulness": 0.92,
    }
    good = dict(base, p95_latency_ms=2100)
    bad = dict(base, abstain_rate=0.141)
    assert canary_decision(base, good, 100)["decision"] == "wait"
    assert canary_decision(base, good, 2000)["decision"] == "promote"
    res = canary_decision(base, bad, 2000)
    assert res["decision"] == "rollback" and res["violations"][0].startswith("abstain_rate")
    users = [f"u{i}" for i in range(10_000)]
    five = {u for u in users if in_rollout("index_v8", u, 5)}
    twenty = {u for u in users if in_rollout("index_v8", u, 20)}
    assert five <= twenty and 350 < len(five) < 650


def test_deployment_artifacts_are_valid():
    yaml = pytest.importorskip("yaml")
    docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/raglab.yaml").read_text()))
    kinds = [d["kind"] for d in docs]
    assert kinds == [
        "Deployment",
        "Service",
        "HorizontalPodAutoscaler",
        "PodDisruptionBudget",
    ]
    probe = docs[0]["spec"]["template"]["spec"]["containers"][0]["readinessProbe"]
    assert probe["httpGet"]["path"] == "/readyz"
    wf = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert wf["jobs"]["deploy-production"]["environment"] == "production"
    docker = (ROOT / "Dockerfile").read_text()
    assert "USER app" in docker and "--factory" in docker
    tf = (ROOT / "deploy/terraform/main.tf").read_text()
    assert "prevent_destroy = true" in tf and "multi_az" in tf
