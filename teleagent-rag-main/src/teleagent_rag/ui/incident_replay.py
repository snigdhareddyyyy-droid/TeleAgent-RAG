"""Compare synthetic handover incidents and diagnose a log snapshot."""

import json
import logging
import re
from functools import partial
from importlib.resources import files
from threading import Lock

import gradio as gr
import pandas as pd


_LOG = logging.getLogger(__name__)
_DIAGNOSIS_PROMPT = "Run a diagnosis for the logs at the selected minute."


def load_handover_case(filename="handover_failure.json"):
    scenario = files(__package__).joinpath(filename)
    return json.loads(scenario.read_text(encoding="utf-8"))


def replay_through(timeline, minute):
    """Derive KPIs for the cohorts visible through the selected minute."""
    visible = timeline[:int(minute) + 1]
    frame = pd.DataFrame(visible).rename(
        columns={"time_utc": "Time (UTC)", "attempts": "Attempts", "completed": "Completed"}
    )
    frame["Failed"] = frame["Attempts"] - frame["Completed"]
    rates = 100 * frame["Failed"] / frame["Attempts"]
    frame["Failure rate (%)"] = rates.round(1)
    peak = frame.loc[rates.idxmax()]

    summary = (
        f"Showing through **{frame['Time (UTC)'].iloc[-1]} UTC**. "
        f"Peak so far was **{peak['Failure rate (%)']:.1f}%** at "
        f"**{peak['Time (UTC)']} UTC** "
        f"({peak['Failed']} failed out of {peak['Attempts']} attempts)."
    )
    chart = frame[["Failure rate (%)"]].assign(Minute=frame.index)
    return chart, frame, summary


def trace_events_through(trace, minute_utc):
    return sorted(
        (entry for entry in trace["events"] if entry["time_utc"][:5] <= minute_utc),
        key=lambda entry: entry["time_utc"],
    )


def trace_log_rows(entries):
    return [(entry["time_utc"], entry["source"], entry["message"]) for entry in entries]


def replay_evidence_through(trace, minute_utc):
    """Show logs and assess only the events visible by the end of this UTC minute."""
    visible = trace_events_through(trace, minute_utc)
    logs = pd.DataFrame(trace_log_rows(visible), columns=["Time (UTC)", "Trace", "Event"])
    observed = {entry["event"] for entry in visible}

    execution_failure = {
        "handover_ack", "handover_command", "no_random_access_response", "t304_expired",
    }
    resource_rejection = any(
        entry["event"] == "handover_preparation_failure"
        and entry.get("cause") == "no-radio-resources-available-in-target-cell"
        for entry in visible
    )
    if "handover_preparation_failure" in observed and "handover_command" in observed:
        assessment = (
            "### Conflicting evidence · diagnosis unresolved\n"
            "XnAP reports a preparation failure, while the UE logged a command for the "
            "same apparent attempt. Verify the match using original XnAP UE identifiers, "
            "the source RRC command and target-cell access records on synchronized clocks."
        )
    elif resource_rejection and "admission_rejected" in observed:
        assessment = (
            "### Supports target admission rejection\n"
            "Cell B's admission log records insufficient radio resources. The XnAP "
            "Handover Preparation Failure reports the matching cause."
        )
        if "preparation_closed" in observed:
            assessment += " Cell A ended preparation before sending a handover command."
    elif "handover_preparation_failure" in observed:
        assessment = (
            "### Preparation failure reported\n"
            "The target returned an XnAP Handover Preparation Failure. "
            "The remaining trace may clarify how the attempt ended."
        )
    elif execution_failure <= observed:
        assessment = (
            "### Supports target radio access failure\n"
            "Cell B acknowledged preparation and the UE received the handover command. "
            "The UE then logged unanswered random access preambles and T304 expiry, "
            "placing the failure in execution. The acknowledgement weighs against "
            "admission rejection for this attempt."
        )
        if "target_measurement" in observed:
            assessment += (
                "\n\nThe low SS-RSRP and SS-SINR suggest poor target radio conditions. "
                "Target-side logs would help establish whether Cell B detected the "
                "preambles and sent a response."
            )
    elif "random_access_started" in observed:
        assessment = (
            "### Target access started · outcome unknown\n"
            "Cell B acknowledged preparation and the UE sent a random access preamble. "
            "The visible logs leave the response and timer outcome unknown."
        )
        if "access_trace_gap" in observed:
            assessment += " The trace collector reported a gap after the preamble."
    elif "handover_ack" in observed:
        assessment = (
            "### Preparation succeeded\n"
            "Cell B acknowledged the request, weighing against admission rejection "
            "for this attempt. The target access outcome is still pending."
        )
    elif "handover_request" in observed:
        assessment = (
            "### Handover requested\n"
            "Cell A sent the request. Cell B's preparation outcome is still pending."
        )
    else:
        assessment = (
            "### Evidence pending\n"
            "The KPI counts alone leave both causes open. Advance the replay to see the trace."
        )
    return logs, assessment


def _load_replay_rag(config_path):
    from ..orchestrator import TeleAgentRAG

    rag = TeleAgentRAG(config_path)
    rag.load_index()
    return rag


def _render_diagnosis(result):
    source_count = len(result.sources)
    number_or_range = r"\d+(?:\s*[-–—]\s*\d+)?"
    separator = r"\s*[,;]\s*(?:Sources?\s*)?"
    citation = re.compile(rf"\[Sources?\s*({number_or_range}(?:{separator}{number_or_range})*)\]", re.I)
    numbers = set()
    unresolved = False
    for group in citation.findall(result.answer):
        for item in re.split(separator, group, flags=re.I):
            bounds = [int(number) for number in re.split(r"[-–—]", item)]
            first, last = bounds[0], bounds[-1]
            if 1 <= first <= last <= source_count:
                numbers.update(range(first, last + 1))
            else:
                unresolved = True

    resolved = []
    for number in sorted(numbers):
        source = result.sources[number - 1]
        spec = re.match(r"ts_1(\d{2})(\d{3})", source["doc"])
        label = f"3GPP TS {spec[1]}.{spec[2]}" if spec else source["doc"]
        section = source["section_id"]
        excerpt = "\n".join(f"> {line}" for line in source["text"].splitlines())
        resolved.append(f"**[Source {number}] {label} · {section}**\n\n{excerpt}")

    output = result.answer
    if resolved:
        output += "\n\n#### Cited excerpts\n" + "\n\n".join(resolved)
    if not resolved:
        output = "**No 3GPP citation resolved · model draft**\n\n" + output
    elif unresolved:
        output = "**Some citation numbers do not resolve · model draft**\n\n" + output
    return output


def build_incident_replay(config_path="configs/default.yaml"):
    radio_case = load_handover_case()
    admission_case = load_handover_case("handover_admission_rejection.json")
    incomplete_case = load_handover_case("handover_incomplete_trace.json")
    conflicting_case = load_handover_case("handover_conflicting_trace.json")
    cases = (radio_case, admission_case, incomplete_case, conflicting_case)
    attempt_ids = [case["trace"]["attempt_id"] for case in cases]
    timeline = radio_case["timeline"]
    last_minute = len(timeline) - 1
    start = timeline[0]["time_utc"]
    all_attempts = "All attempts"
    rag = None
    rag_lock = Lock()
    queue_id = "incident_replay"

    def diagnose(case, minute):
        nonlocal rag
        through = case["timeline"][int(minute)]["time_utc"]
        rows = trace_log_rows(trace_events_through(case["trace"], through))
        header = f"**Logs through {through} UTC** · {len(rows)} entries\n\n"
        if not rows:
            return header + "Insufficient evidence. No logs are visible at this minute."

        try:
            with rag_lock:
                if rag is None:
                    rag = _load_replay_rag(config_path)
                result = rag.diagnose_trace(rows)
        except Exception:
            _LOG.exception("Replay diagnosis failed for %s", case["trace"]["attempt_id"])
            return header + "RAG diagnosis failed. See the terminal for details and retry."
        return header + _render_diagnosis(result)

    def replay_case(case, minute):
        chart, kpis, summary = replay_through(case["timeline"], minute)
        logs, assessment = replay_evidence_through(case["trace"], kpis["Time (UTC)"].iloc[-1])
        return chart, kpis, summary, logs, assessment

    def update_replay(minute):
        values = []
        for case in cases:
            values.extend(replay_case(case, minute))
        return values + [_DIAGNOSIS_PROMPT] * len(cases)

    with gr.Blocks(title="TeleAgent-RAG incident replay", analytics_enabled=False) as demo:
        gr.Markdown(
            f"# {radio_case['title']}\n"
            f"Four synthetic incidents from **{radio_case['source_cell']} → "
            f"{radio_case['target_cell']}**. The KPIs group handovers by the minute "
            "they started and their eventual outcome. Each log shows one traced attempt."
        )
        cutoff = gr.Slider(
            0, last_minute, value=0, step=1,
            label=f"Replay through minute (0 = {start} UTC)",
            info="All replays show log entries through the end of this UTC minute.",
        )
        focus = gr.Radio([all_attempts, *attempt_ids], value=all_attempts, label="Replay view")
        panels = []
        outputs = []
        diagnoses = []
        with gr.Row():
            for case, attempt_id in zip(cases, attempt_ids):
                chart_value, kpis, summary_text, log_rows, assessment_text = replay_case(case, 0)
                with gr.Column(min_width=360) as panel:
                    gr.Markdown(f"## Attempt {attempt_id}")
                    summary = gr.Markdown(summary_text)
                    chart = gr.LinePlot(
                        chart_value, x="Minute", y="Failure rate (%)",
                        x_title=f"Minutes since {start} UTC",
                        x_lim=[0, last_minute], y_lim=[0, 30], height=200,
                        show_label=False,
                    )
                    with gr.Group():
                        assessment = gr.Markdown(assessment_text)
                    with gr.Tabs():
                        with gr.Tab("Time-aligned logs"):
                            logs = gr.Dataframe(
                                log_rows, interactive=False, show_label=False, wrap=True,
                                column_widths=["118px", "130px", "auto"],
                            )
                        with gr.Tab("KPI counts"):
                            table = gr.Dataframe(
                                kpis, interactive=False, show_label=False, wrap=True,
                            )
                        with gr.Tab("RAG diagnosis"):
                            run = gr.Button("Diagnose visible logs", variant="primary")
                            diagnosis = gr.Markdown(_DIAGNOSIS_PROMPT)
                            run.click(
                                partial(diagnose, case), cutoff, diagnosis,
                                api_name=f"diagnose_{attempt_id.lower().replace('-', '_')}",
                                concurrency_id=queue_id, show_progress="minimal",
                            )
                panels.append(panel)
                outputs.extend([chart, table, summary, logs, assessment])
                diagnoses.append(diagnosis)

        with gr.Accordion("Evidence needed for each cause", open=False):
            for cause in radio_case["hypotheses"]:
                gr.Markdown(
                    f"### {cause['title']}\n"
                    f"**{cause['stage']}**\n\n"
                    f"{cause['evidence']}\n\n"
                    f"[{cause['reference_label']}]({cause['reference_url']})"
                )

        def select_attempt(selection):
            return [gr.update(visible=selection in (all_attempts, attempt)) for attempt in attempt_ids]

        cutoff.input(
            update_replay, cutoff, outputs + diagnoses,
            api_name="replay", concurrency_id=queue_id,
        )
        focus.input(select_attempt, focus, panels, api_name=False)

    return demo


def launch_incident_replay(config_path="configs/default.yaml"):
    build_incident_replay(config_path).launch(
        server_name="127.0.0.1", server_port=7861, share=False,
    )
