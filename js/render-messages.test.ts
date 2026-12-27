import { describe, expect, it } from "vitest";
import { renderMessages } from "./render-messages";
import { ChatCompletionMessageParam } from "openai/resources";
import { computeThreadTemplateVars } from "./thread-utils";

describe("renderMessages", () => {
  it("should never HTML-escape values, regardless of mustache syntax", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "{{value}} and {{{value}}}" },
    ];
    const rendered = renderMessages(messages, { value: "<b>bold</b>" });
    expect(rendered[0].content).toBe("<b>bold</b> and <b>bold</b>");
  });

  it("should stringify objects when using {{...}}", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Data: {{data}}" },
    ];
    const data = { foo: "bar", num: 42 };
    const rendered = renderMessages(messages, { data });
    expect(rendered[0].content).toBe('Data: {"foo":"bar","num":42}');
  });

  it("should output [object Object] when using {{{...}}} with objects", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Data: {{{data}}}" },
    ];
    const data = { foo: "bar", num: 42 };
    const rendered = renderMessages(messages, { data });
    expect(rendered[0].content).toBe("Data: [object Object]");
  });

  it("should handle empty content", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "" },
    ];
    const rendered = renderMessages(messages, {});
    expect(rendered[0].content).toBe("");
  });

  it("should explain unclosed tags with line and column", () => {
    const messages: ChatCompletionMessageParam[] = [
      {
        role: "user",
        content: "Grade this.\nOutput: {{output}}\nExpected: {{expected",
      },
    ];
    expect(() => renderMessages(messages, { output: "x" })).toThrow(
      /Unclosed tag at \d+ \(line 3, column \d+, near/,
    );
  });
});

describe("renderMessages with thread variables", () => {
  const sampleThread = [
    { role: "user", content: "Hello, how are you?" },
    { role: "assistant", content: "I am doing well, thank you!" },
    { role: "user", content: "What is the weather like?" },
    { role: "assistant", content: "It is sunny and warm today." },
  ];

  it("{{thread}} renders full conversation as human-readable text", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "{{thread}}" },
    ];
    const rendered = renderMessages(messages, { thread: sampleThread });

    expect(rendered[0].content).toContain("User:");
    expect(rendered[0].content).toContain("Hello, how are you?");
    expect(rendered[0].content).toContain("Assistant:");
    expect(rendered[0].content).toContain("I am doing well, thank you!");
    expect(rendered[0].content).toContain("What is the weather like?");
    expect(rendered[0].content).toContain("It is sunny and warm today.");
  });

  it("{{thread.0}} renders first message as formatted text", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "First message: {{thread.0}}" },
    ];
    const rendered = renderMessages(messages, { thread: sampleThread });

    expect(rendered[0].content).toBe(
      "First message: user: Hello, how are you?",
    );
  });

  it("{{thread.1}} renders second message as formatted text", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Second message: {{thread.1}}" },
    ];
    const rendered = renderMessages(messages, { thread: sampleThread });

    expect(rendered[0].content).toBe(
      "Second message: assistant: I am doing well, thank you!",
    );
  });

  it("{{first_message}} renders single message formatted", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "First: {{first_message}}" },
    ];
    const rendered = renderMessages(messages, {
      first_message: sampleThread[0],
    });

    expect(rendered[0].content).toBe("First: user: Hello, how are you?");
  });

  it("{{thread_count}} renders as a number", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Count: {{thread_count}}" },
    ];
    const rendered = renderMessages(messages, { thread_count: 4 });

    expect(rendered[0].content).toBe("Count: 4");
  });

  it("{{user_messages}} renders array of user messages", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Users said: {{user_messages}}" },
    ];
    const userMessages = sampleThread.filter((m) => m.role === "user");
    const rendered = renderMessages(messages, { user_messages: userMessages });

    expect(rendered[0].content).toContain("User:");
    expect(rendered[0].content).toContain("Hello, how are you?");
    expect(rendered[0].content).toContain("What is the weather like?");
    expect(rendered[0].content).not.toContain("Assistant:");
  });

  it("{{user_messages.0}} renders first user message", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "First user: {{user_messages.0}}" },
    ];
    const userMessages = sampleThread.filter((m) => m.role === "user");
    const rendered = renderMessages(messages, { user_messages: userMessages });

    expect(rendered[0].content).toBe("First user: user: Hello, how are you?");
  });

  it("{{human_ai_pairs}} renders array of paired turns", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Pairs: {{human_ai_pairs}}" },
    ];
    const pairs = [
      { human: sampleThread[0], assistant: sampleThread[1] },
      { human: sampleThread[2], assistant: sampleThread[3] },
    ];
    const rendered = renderMessages(messages, { human_ai_pairs: pairs });

    // Pairs are objects, so they get JSON stringified
    expect(rendered[0].content).toContain("Pairs:");
    expect(rendered[0].content).toContain("human");
    expect(rendered[0].content).toContain("assistant");
  });

  it("{{#thread}}...{{/thread}} iterates over messages", () => {
    const messages: ChatCompletionMessageParam[] = [
      {
        role: "user",
        content: "Messages:{{#thread}}\n- {{role}}: {{content}}{{/thread}}",
      },
    ];
    const rendered = renderMessages(messages, { thread: sampleThread });

    expect(rendered[0].content).toBe(
      "Messages:\n- user: Hello, how are you?\n- assistant: I am doing well, thank you!\n- user: What is the weather like?\n- assistant: It is sunny and warm today.",
    );
  });

  it("handles empty thread gracefully", () => {
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "Thread: {{thread}}" },
    ];
    const rendered = renderMessages(messages, { thread: [] });

    expect(rendered[0].content).toBe("Thread: ");
  });

  it("handles thread with complex content (arrays)", () => {
    const complexThread = [
      {
        role: "user",
        content: [{ type: "text", text: "Hello with structured content" }],
      },
      { role: "assistant", content: "Simple response" },
    ];
    const messages: ChatCompletionMessageParam[] = [
      { role: "user", content: "{{thread}}" },
    ];
    const rendered = renderMessages(messages, { thread: complexThread });

    expect(rendered[0].content).toContain("User:");
    expect(rendered[0].content).toContain("Hello with structured content");
    expect(rendered[0].content).toContain("Assistant:");
    expect(rendered[0].content).toContain("Simple response");
  });

  it.each([
    { lines: ["shipped"], expected: "Tool:\n  shipped" },
    {
      lines: ["order 42", "cancelled"],
      expected: "Tool:\n  order 42\n  cancelled",
    },
    { lines: ["  "], expected: "" },
  ])(
    "{{thread}} renders tool text parts like string content ($lines)",
    ({ lines, expected }) => {
      function render(content: unknown) {
        const thread = [{ role: "tool", tool_call_id: "call_1", content }];
        return renderMessages([{ role: "user", content: "{{thread}}" }], {
          thread,
        })[0].content;
      }

      const parts = lines.map((text) => ({ type: "text", text }));
      expect(render(parts)).toBe(expected);
      expect(render(lines.join("\n"))).toBe(expected);
    },
  );

  it("computeThreadTemplateVars can expose thread_with_system separately", () => {
    const fullThread = [
      { role: "system", content: "You are a helpful assistant." },
      ...sampleThread,
    ];

    const renderedVars = computeThreadTemplateVars(sampleThread, fullThread);

    expect(renderedVars.thread).toEqual(sampleThread);
    expect(renderedVars.thread_with_system).toEqual(fullThread);
    expect(renderedVars.thread_count).toBe(sampleThread.length);
    expect(renderedVars.first_message).toEqual(sampleThread[0]);
  });

  it("{{thread_with_system}} renders full conversation and supports indexing", () => {
    const thread = [
      ...sampleThread,
      {
        role: "tool",
        tool_call_id: "call_1",
        content: [{ type: "text", text: "cancelled" }],
      },
    ];
    const fullThread = [
      { role: "system", content: "You are a helpful assistant." },
      ...thread,
    ];
    const messages: ChatCompletionMessageParam[] = [
      {
        role: "user",
        content:
          "Full thread: {{thread_with_system}}\n\nFirst full: {{thread_with_system.0}}",
      },
    ];
    const rendered = renderMessages(messages, {
      ...computeThreadTemplateVars(thread, fullThread),
    });

    expect(rendered[0].content).toContain("System:");
    expect(rendered[0].content).toContain("Tool:\n  cancelled");
    expect(rendered[0].content).toContain("You are a helpful assistant.");
    expect(rendered[0].content).toContain(
      "First full: system: You are a helpful assistant.",
    );
  });
});
