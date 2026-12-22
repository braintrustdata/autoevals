import { OpenAI } from "openai";
import { describe, expect, it } from "vitest";

import { ListContains } from "./list";
import { NumericDiff } from "./number";
import { EmbeddingSimilarity, Levenshtein } from "./string";

// A missing `expected` arrives as `null`, not `undefined`, whenever it comes
// from JSON. These scorers must treat the two the same way, as the Python
// implementations already do via `if expected is None`.
//
// Some scorers are sync and throw, others are async and reject, so collect the
// error either way.
const errorFrom = async (fn: () => unknown): Promise<string> => {
  try {
    await fn();
  } catch (e) {
    return (e as Error).message;
  }
  return "did not throw";
};

describe("scorers reject a null expected the same way as undefined", () => {
  it("NumericDiff", async () => {
    expect(
      await errorFrom(() =>
        NumericDiff({ output: 5, expected: null as unknown as number }),
      ),
    ).toBe("NumericDiff requires an expected value");
  });

  it("NumericDiff does not return NaN when output is 0", async () => {
    expect(
      await errorFrom(() =>
        NumericDiff({ output: 0, expected: null as unknown as number }),
      ),
    ).toBe("NumericDiff requires an expected value");
  });

  it("Levenshtein", async () => {
    expect(
      await errorFrom(() =>
        Levenshtein({ output: "a", expected: null as unknown as string }),
      ),
    ).toBe("LevenshteinScorer requires an expected value");
  });

  it("ListContains", async () => {
    expect(
      await errorFrom(() =>
        ListContains({ output: ["a"], expected: null as unknown as string[] }),
      ),
    ).toBe("ListContains requires an expected value");
  });

  it('EmbeddingSimilarity does not embed the text "null"', async () => {
    const embedded: string[] = [];
    const client = new OpenAI({
      apiKey: "test-api-key",
      fetch: async (_url, init) => {
        embedded.push(JSON.parse(String(init?.body)).input);
        const embedding = Buffer.from(new Float32Array([1, 0]).buffer).toString(
          "base64",
        );
        return Response.json({
          object: "list",
          data: [{ object: "embedding", embedding, index: 0 }],
          model: "text-embedding-3-small",
          usage: { prompt_tokens: 1, total_tokens: 1 },
        });
      },
    });

    expect(
      await errorFrom(() =>
        EmbeddingSimilarity({
          output: "a",
          expected: null as unknown as string,
          client,
        }),
      ),
    ).toBe("EmbeddingSimilarity requires an expected value");
    expect(embedded).toEqual([]);
    expect(
      await errorFrom(() =>
        EmbeddingSimilarity({ output: "a", expected: undefined, client }),
      ),
    ).toBe("EmbeddingSimilarity requires an expected value");
  });

  it("undefined is still rejected", async () => {
    expect(
      await errorFrom(() => NumericDiff({ output: 5, expected: undefined })),
    ).toBe("NumericDiff requires an expected value");
    expect(
      await errorFrom(() => Levenshtein({ output: "a", expected: undefined })),
    ).toBe("LevenshteinScorer requires an expected value");
    expect(
      await errorFrom(() =>
        ListContains({ output: ["a"], expected: undefined }),
      ),
    ).toBe("ListContains requires an expected value");
  });

  it("falsy-but-valid expected values are still scored", async () => {
    expect((await NumericDiff({ output: 0, expected: 0 })).score).toBe(1);
    expect((await NumericDiff({ output: 5, expected: 0 })).score).toBe(0);
    expect((await Levenshtein({ output: "", expected: "" })).score).toBe(1);
  });

  it("still accepts a valid expected", async () => {
    expect((await NumericDiff({ output: 100, expected: 100 })).score).toBe(1);
    expect((await Levenshtein({ output: "a", expected: "a" })).score).toBe(1);
    expect((await ListContains({ output: ["a"], expected: ["a"] })).score).toBe(
      1,
    );
  });
});
