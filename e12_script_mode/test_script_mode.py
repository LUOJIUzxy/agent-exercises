import json
import shutil

import pytest

from e12_script_mode.script_mode import BERLIN_TOTAL, TASK, TOOLS, api_docs, execute, script_tool
from harness import Reply, Scripted, call, run

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")

BERLIN = """
let total = 0;
for (const id of await tools.list_orders()) {
  const order = await tools.get_order({ order_id: id });
  const customer = await tools.get_customer({ customer_id: order.customer_id });
  if (customer.city === "Berlin") total += order.total_eur;
}
return total;
"""


def test_one_script_does_the_work_of_many_tool_calls():
    outcome = execute(BERLIN, TOOLS)

    assert outcome == {"result": BERLIN_TOTAL, "logs": [], "tool_calls": 25}
    assert BERLIN_TOTAL == 666  # hand-checked: O2, O4, O6, O8, O10, O12 (46 + 72 + 98 + 124 + 150 + 176)


def test_the_model_needs_one_tool_call_and_sees_only_the_answer():
    model = Scripted(Reply(calls=[call("run_script", code=BERLIN)]), "666 euros.")
    messages = [{"role": "user", "content": TASK}]

    run(model, messages, [script_tool(TOOLS)])

    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert json.loads(messages[2]["content"]) == {"result": 666, "logs": [], "tool_calls": 25}
    assert "customer_id" not in messages[2]["content"]  # none of the 25 intermediate results reach the context


def test_the_tool_description_documents_every_tool_for_the_script():
    docs = api_docs(TOOLS)

    assert "await tools.get_order({order_id: string})  // Get one order" in docs
    assert docs in script_tool(TOOLS).parameters.get("description", "") + script_tool(TOOLS).description


def test_console_output_is_returned_as_logs():
    assert execute('console.log("checking", 3); return "ok";', TOOLS) == {"result": "ok", "logs": ["checking 3"], "tool_calls": 0}


def test_a_failing_tool_call_can_be_caught_by_the_script():
    code = 'try { await tools.get_order({ order_id: "O99" }); } catch (e) { return "caught: " + e.message; }'

    assert execute(code, TOOLS)["result"].startswith("caught: KeyError")


def test_script_errors_come_back_as_text():
    assert "boom" in execute('throw new Error("boom");', TOOLS)["error"]
    assert "SyntaxError" in execute("return ((;", TOOLS)["error"]
    assert "unknown tool" in execute("return await tools.delete_everything();", TOOLS)["error"]


def test_the_script_has_no_require_process_or_fetch_in_scope():
    code = "return [typeof require, typeof process, typeof fetch, typeof globalThis.tools];"

    assert execute(code, TOOLS)["result"] == ["undefined", "undefined", "undefined", "object"]


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="needs the macOS sandbox")
def test_even_a_script_that_breaks_out_of_the_vm_cannot_write_files(tmp_path):
    target = tmp_path / "escaped.txt"
    escape = f"""
const host = tools.list_orders.constructor("return process")();
host.getBuiltinModule("fs").writeFileSync({json.dumps(str(target))}, "x");
return "wrote";
"""
    outcome = execute(escape, TOOLS)

    assert "error" in outcome and not target.exists()


def test_a_script_that_never_finishes_is_stopped():
    outcome = execute("await new Promise(() => {});", TOOLS, timeout_s=2)

    assert outcome["error"] == "the script was stopped (time limit) or crashed"
