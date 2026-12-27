from types import SimpleNamespace

import gradio as gr
from fastapi import FastAPI
from fastapi.testclient import TestClient

from teleagent_rag.ui import incident_replay
from teleagent_rag.ui.incident_replay import (
    build_incident_replay,
    load_handover_case,
    replay_through,
)


def test_handover_kpi_peak_uses_attempt_count():
    case = load_handover_case()
    _, kpis, summary = replay_through(case["timeline"], 7)

    assert len(kpis) == 8
    assert kpis.loc[5, "Failed"] == 14
    assert kpis.loc[5, "Failure rate (%)"] == 26.4
    assert kpis.loc[7, "Failure rate (%)"] == 3.9
    assert "**26.4%** at **10:05 UTC**" in summary


def test_replay_cutoff_excludes_later_kpi_points():
    case = load_handover_case()
    chart, kpis, summary = replay_through(case["timeline"], 1)

    assert chart["Minute"].tolist() == [0, 1]
    assert kpis["Time (UTC)"].tolist() == ["10:00", "10:01"]
    assert "Showing through **10:01 UTC**" in summary
    assert "**2.0%** at **10:00 UTC**" in summary


def test_replay_compares_attempts_and_rewinds_evidence():
    app = gr.mount_gradio_app(FastAPI(), build_incident_replay(), path="/replay")
    with TestClient(app) as client:
        page = client.get("/replay/")
        assert page.status_code == 200
        assert "5G Xn handover failure" in page.text
        assert "Attempt HO-017" in page.text
        assert "Attempt HO-028" in page.text
        assert "Attempt HO-039" in page.text
        assert "Attempt HO-046" in page.text

        def at(minute):
            response = client.post("/replay/gradio_api/run/replay", json={"data": [minute]})
            response.raise_for_status()
            return response.json()["data"]

        before_trace = at(3)
        preparing = at(4)
        execution = at(5)
        gap = at(6)
        rewound = at(4)

    assert before_trace[3]["data"] == []
    assert "Evidence pending" in before_trace[4]
    assert before_trace[8]["data"] == []
    assert "Evidence pending" in before_trace[9]

    _, kpis, summary, logs, assessment = preparing[:5]
    assert len(kpis["data"]) == 5
    assert "Showing through **10:04 UTC**" in summary
    assert [row[0] for row in logs["data"]] == [
        "10:04:59.780", "10:04:59.845", "10:04:59.960",
    ]
    assert "Preparation succeeded" in assessment
    assert "target access outcome is still pending" in assessment

    _, kpis, summary, logs, assessment = execution[:5]
    assert len(kpis["data"]) == 6
    assert "Showing through **10:05 UTC**" in summary
    assert len(logs["data"]) == 6
    assert logs["data"][-1][0] == "10:05:00.460"
    assert "T304 expired" in logs["data"][-1][2]
    assert "Supports target radio access failure" in assessment
    assert "weighs against admission rejection" in assessment

    _, kpis, summary, logs, assessment = preparing[5:10]
    assert len(kpis["data"]) == 5
    assert "Showing through **10:04 UTC**" in summary
    assert [row[0] for row in logs["data"]] == ["10:04:59.780"]
    assert "preparation outcome is still pending" in assessment

    _, kpis, summary, logs, assessment = execution[5:10]
    assert kpis["data"][-1] == ["10:05", 55, 41, 14, 25.5]
    assert "**25.5%** at **10:05 UTC**" in summary
    assert logs["data"][2][:2] == ["10:05:00.045", "Cell B · XnAP"]
    assert "No Radio Resources Available in Target Cell" in logs["data"][2][2]
    assert "Supports target admission rejection" in assessment
    assert "before sending a handover command" in assessment

    assert "Preparation succeeded" in preparing[14]
    assert "Target access started · outcome unknown" in execution[14]
    assert len(execution[13]["data"]) == 4
    assert gap[13]["data"][-1][1] == "Trace collector"
    assert "reported a gap" in gap[14]
    assert "outcome unknown" in gap[14]
    assert "Preparation failure reported" in preparing[19]
    assert "Conflicting evidence · diagnosis unresolved" in execution[19]
    assert "Target random access completed" in execution[18]["data"][-1][2]
    assert "while merging logs" in gap[18]["data"][-1][2]
    assert rewound == preparing


def test_replay_rag_receives_only_the_visible_rows_after_rewind(monkeypatch):
    calls = []
    loads = []

    def load_rag(config_path):
        loads.append(config_path)

        def diagnose_trace(rows):
            calls.append(rows)
            return SimpleNamespace(
                answer="A draft [Sources 1–2] [Sources 1, 3] [Source 1; Source 4] [Source 9].",
                sources=[{
                    "doc": "ts_138423_rel17",
                    "section_id": "8.2.1.3",
                    "text": "A retrieved excerpt.",
                }, {
                    "doc": "ts_138300v170000p",
                    "section_id": "76",
                    "text": "A second excerpt.",
                }, {
                    "doc": "ts_138331v170100p",
                    "section_id": "5.3.5.5.2",
                    "text": "A third excerpt.",
                }, {
                    "doc": "ts_138423_rel17",
                    "section_id": "9.2.3.2",
                    "text": "A fourth excerpt.",
                }],
            )

        return SimpleNamespace(diagnose_trace=diagnose_trace)

    monkeypatch.setattr(incident_replay, "_load_replay_rag", load_rag)
    demo = build_incident_replay("test_config.yaml")
    app = gr.mount_gradio_app(FastAPI(), demo, path="/replay")
    with TestClient(app) as client:
        def run(endpoint, minute):
            response = client.post(
                f"/replay/gradio_api/run/{endpoint}", json={"data": [minute]},
            )
            response.raise_for_status()
            return response.json()["data"]

        assert "Insufficient evidence" in run("diagnose_ho_017", 3)[0]
        assert "Insufficient evidence" in run("diagnose_ho_028", 3)[0]
        assert "Insufficient evidence" in run("diagnose_ho_039", 3)[0]
        assert "Insufficient evidence" in run("diagnose_ho_046", 3)[0]
        assert loads == []
        for endpoint, logs_index in (
            ("diagnose_ho_017", 3), ("diagnose_ho_028", 8), ("diagnose_ho_039", 13),
            ("diagnose_ho_046", 18),
        ):
            for minute in (5, 4):
                replay = run("replay", minute)
                assert replay[20:] == [incident_replay._DIAGNOSIS_PROMPT] * 4
                answer, = run(endpoint, minute)
                assert calls[-1] == [tuple(row) for row in replay[logs_index]["data"]]
                assert f"Logs through 10:0{minute} UTC" in answer
                assert "[Source 1] 3GPP TS 38.423 · 8.2.1.3" in answer
                assert answer.count("[Source 1] 3GPP") == 1
                assert "[Source 2] 3GPP TS 38.300 · 76" in answer
                assert "[Source 3] 3GPP TS 38.331 · 5.3.5.5.2" in answer
                assert "[Source 4] 3GPP TS 38.423 · 9.2.3.2" in answer
                assert "Some citation numbers do not resolve" in answer

    assert loads == ["test_config.yaml"]
    assert [len(rows) for rows in calls] == [6, 3, 5, 1, 4, 2, 4, 2]
