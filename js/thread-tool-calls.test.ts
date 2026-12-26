import { expect, test } from "vitest";
import { formatMessageArrayAsText } from "./thread-utils";

function call(id: string, name: string, city: string) {
  return {
    type: "tool_call",
    tool_call_id: id,
    tool_name: name,
    arguments: { type: "valid", value: { city } },
  };
}

function result(id: string, output: string) {
  return { type: "tool_result", tool_call_id: id, output };
}

test("a tool call ID can be reused across turns", () => {
  const messages = [
    { role: "assistant", content: [call("1", "weather", "Paris")] },
    { role: "tool", content: [result("1", "sunny")] },
    { role: "assistant", content: [call("1", "time", "Rome")] },
    { role: "tool", content: [result("1", "noon")] },
  ];

  const parts = formatMessageArrayAsText(messages).split("\n\n");
  expect(parts).toHaveLength(2);
  expect(parts[0]).toMatch(/^Tool \(weather\):.*"Paris".*sunny$/s);
  expect(parts[1]).toMatch(/^Tool \(time\):.*"Rome".*noon$/s);
});

test("parallel results can arrive in reverse order", () => {
  const messages = [
    {
      role: "assistant",
      content: [call("1", "weather", "Paris"), call("2", "time", "Rome")],
    },
    { role: "tool", content: [result("2", "noon"), result("1", "sunny")] },
  ];

  const parts = formatMessageArrayAsText(messages).split("\n\n");
  expect(parts).toHaveLength(2);
  expect(parts[0]).toMatch(/^Tool \(time\):.*"Rome".*noon$/s);
  expect(parts[1]).toMatch(/^Tool \(weather\):.*"Paris".*sunny$/s);
});
