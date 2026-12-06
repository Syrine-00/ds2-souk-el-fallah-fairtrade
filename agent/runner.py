"""Start, resume and inspect agent runs. State is checkpointed in PostgreSQL (LangGraph PostgresSaver).

A "thread" is one agent run (thread_id = "souk-..."). After every node, LangGraph saves the whole
state in PostgreSQL tables (checkpoints, checkpoint_writes, checkpoint_blobs). That is what lets a
run stop at the approval gate and continue later, from another process, after a restart.
"""
import threading
import uuid
from contextlib import contextmanager
from urllib.parse import quote

from langgraph.types import Command

from agent.graph import build_graph


def database_url():
    """The same PostgreSQL database as Django (in tests: Django's test database)."""
    from django.db import connection
    s = connection.settings_dict
    return (f"postgresql://{quote(s['USER'] or '')}:{quote(s['PASSWORD'] or '')}@"
            f"{s['HOST'] or 'localhost'}:{s['PORT'] or 5432}/{s['NAME']}")


@contextmanager
def postgres_checkpointer():
    from langgraph.checkpoint.postgres import PostgresSaver
    with PostgresSaver.from_conn_string(database_url()) as saver:
        saver.setup()  # creates the checkpoint tables the first time, does nothing afterwards
        yield saver


@contextmanager
def open_graph(checkpointer=None):
    if checkpointer is not None:  # tests can pass MemorySaver
        yield build_graph(checkpointer)
    else:
        with postgres_checkpointer() as saver:
            yield build_graph(saver)


def _config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def summarize(graph, thread_id):
    snapshot = graph.get_state(_config(thread_id))
    values = snapshot.values
    interrupts = [i for task in snapshot.tasks for i in task.interrupts]
    question = interrupts[0].value if interrupts else None
    if interrupts:
        status = "WAITING_APPROVAL"     # stopped at the approval gate
    elif snapshot.next:
        status = "RUNNING"              # another process (e.g. the gRPC server) is still running it
    else:
        status = "COMPLETED" if values else "UNKNOWN"
    return {
        "thread_id": thread_id,
        "status": status,
        "next_node": list(snapshot.next),
        "approval_request": question,
        "intent": values.get("intent"),
        "ml_verdict": values.get("ml", {}).get("verdict"),
        "zk_status": values.get("zk", {}).get("status"),
        "zk_attempts": values.get("zk_attempts", 0),
        "tx": values.get("tx"),
        "recommendation": values.get("recommendation"),
        "explanation": values.get("explanation"),
        "execution_id": values.get("execution_id"),
        "mcp_calls": values.get("mcp_calls", []),
        "skills_used": values.get("skills_used", []),
        "trace": values.get("trace", []),
    }


def start_agent(message, node_code="", trigger_source="Darja_Text", oversell=False, thread_id=None,
                checkpointer=None):
    """Run the graph until it ends or stops at the approval gate."""
    thread_id = thread_id or f"souk-{uuid.uuid4().hex[:10]}"
    initial = {"thread_id": thread_id, "trigger_source": trigger_source, "message": message,
               "node_code": node_code or "", "oversell": oversell,
               "mcp_calls": [], "skills_used": [], "trace": []}
    with open_graph(checkpointer) as graph:
        graph.invoke(initial, _config(thread_id))
        return summarize(graph, thread_id)


def resume_agent(thread_id, approved, by="", checkpointer=None):
    """Give the auditor's answer to a run waiting at the approval gate."""
    with open_graph(checkpointer) as graph:
        if summarize(graph, thread_id)["status"] != "WAITING_APPROVAL":
            raise ValueError(f"Run {thread_id} is not waiting for an approval.")
        graph.invoke(Command(resume={"approved": approved, "by": by}), _config(thread_id))
        return summarize(graph, thread_id)


def get_run(thread_id, checkpointer=None):
    with open_graph(checkpointer) as graph:
        return summarize(graph, thread_id)


def start_agent_in_background(node_code, message):
    """Used by the gRPC server: start the agent without making the sensor stream wait."""
    from django.db import connection
    thread_id = f"souk-{uuid.uuid4().hex[:10]}"

    def work():
        try:
            start_agent(message, node_code=node_code, trigger_source="gRPC_Alert", thread_id=thread_id)
        except Exception as exc:
            print(f"Agent {thread_id} failed: {exc!r}")
        finally:
            connection.close()  # each thread has its own database connection

    threading.Thread(target=work, daemon=True).start()
    return thread_id