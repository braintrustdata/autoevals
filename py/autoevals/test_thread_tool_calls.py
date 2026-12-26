import re

from autoevals.thread_utils import format_message_array_as_text


def call(call_id, name, city):
    return {
        "type": "tool_call",
        "tool_call_id": call_id,
        "tool_name": name,
        "arguments": {"type": "valid", "value": {"city": city}},
    }


def result(call_id, output):
    return {"type": "tool_result", "tool_call_id": call_id, "output": output}


def test_reused_tool_call_id_across_turns():
    messages = [
        {"role": "assistant", "content": [call("1", "weather", "Paris")]},
        {"role": "tool", "content": [result("1", "sunny")]},
        {"role": "assistant", "content": [call("1", "time", "Rome")]},
        {"role": "tool", "content": [result("1", "noon")]},
    ]

    first, second = format_message_array_as_text(messages).split("\n\n")
    assert re.fullmatch(r'Tool \(weather\):.*"Paris".*sunny', first, re.DOTALL)
    assert re.fullmatch(r'Tool \(time\):.*"Rome".*noon', second, re.DOTALL)


def test_parallel_results_can_arrive_in_reverse_order():
    messages = [
        {"role": "assistant", "content": [call("1", "weather", "Paris"), call("2", "time", "Rome")]},
        {"role": "tool", "content": [result("2", "noon"), result("1", "sunny")]},
    ]

    first, second = format_message_array_as_text(messages).split("\n\n")
    assert re.fullmatch(r'Tool \(time\):.*"Rome".*noon', first, re.DOTALL)
    assert re.fullmatch(r'Tool \(weather\):.*"Paris".*sunny', second, re.DOTALL)
