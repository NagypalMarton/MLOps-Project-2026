from __future__ import annotations

from mlops_project import loadtest


def test_measure_split_sets_host_header_for_gateway(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"store_version":"v1"}'

    def fake_urlopen(request, timeout):
        seen["host"] = request.get_header("Host")
        return Response()

    monkeypatch.setattr(loadtest, "urlopen", fake_urlopen)
    counts = loadtest.measure_split(
        "http://hotel-booking-predictor.default.svc.cluster.local",
        requests=1,
        declared_percent=10,
        host="hotel-booking-predictor.default.example.com",
    )

    assert seen["host"] == "hotel-booking-predictor.default.example.com"
    assert counts == {"v1": 1}
