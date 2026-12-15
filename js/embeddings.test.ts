import { OpenAI } from "openai";
import { EmbeddingSimilarity } from "./string";

const SYNONYMS = [
  {
    word: "water",
    synonyms: ["water", "H2O", "agua"],
  },
  {
    word: "fire",
    synonyms: ["fire", "flame"],
  },
  {
    word: "earth",
    synonyms: ["earth", "Planet Earth"],
  },
];

const UNRELATED = [
  "water",
  "The quick brown fox jumps over the lazy dog",
  "I like to eat apples",
];

import { test, expect } from "vitest";

test("EmbeddingSimilarity scores the cosine similarity of the embeddings", async () => {
  const embeddings: Record<string, number[]> = { a: [1, 0], b: [1, 1] };
  const client = new OpenAI({
    apiKey: "test-api-key",
    fetch: async (_url, init) => {
      const { input } = JSON.parse(String(init?.body));
      const embedding = Buffer.from(
        new Float32Array(embeddings[input]).buffer,
      ).toString("base64");
      return Response.json({
        object: "list",
        data: [{ object: "embedding", embedding, index: 0 }],
        model: "text-embedding-3-small",
        usage: { prompt_tokens: 1, total_tokens: 1 },
      });
    },
  });

  const result = await EmbeddingSimilarity({
    output: "a",
    expected: "b",
    expectedMin: 0,
    client,
  });
  expect(result.score).toBeCloseTo(Math.SQRT1_2);
});

function mockEmbeddingClient(embeddings: Record<string, number[]>) {
  return new OpenAI({
    apiKey: "test-api-key",
    fetch: async (_url, init) => {
      const { input } = JSON.parse(String(init?.body));
      const embedding = Buffer.from(
        new Float32Array(embeddings[input]).buffer,
      ).toString("base64");
      return Response.json({
        object: "list",
        data: [{ object: "embedding", embedding, index: 0 }],
        model: "text-embedding-3-small",
        usage: { prompt_tokens: 1, total_tokens: 1 },
      });
    },
  });
}

test.each([
  ["one zero embedding", [0, 0, 0], [1, 0, 0]],
  ["both zero embeddings", [0, 0, 0], [0, 0, 0]],
  ["empty embeddings", [], []],
])("EmbeddingSimilarity scores %s as 0, not NaN", async (_name, a, b) => {
  const client = mockEmbeddingClient({ a, b });
  for (const expectedMin of [0, 0.7]) {
    const result = await EmbeddingSimilarity({
      output: "a",
      expected: "b",
      expectedMin,
      client,
    });
    expect(result.score).toBe(0);
    expect(JSON.stringify(result)).toContain('"score":0');
  }
});

test.each([
  ["identical", [1, 0], [1, 0], 1],
  ["orthogonal", [1, 0], [0, 1], 0],
  ["opposite", [1, 0], [-1, 0], 0],
  ["parallel", [2, 0], [5, 0], 1],
])(
  "EmbeddingSimilarity scores %s non-zero embeddings",
  async (_n, a, b, want) => {
    const client = mockEmbeddingClient({ a, b });
    const result = await EmbeddingSimilarity({
      output: "a",
      expected: "b",
      expectedMin: 0,
      client,
    });
    expect(result.score).toBeCloseTo(want);
  },
);

test("Embeddings Test", async () => {
  const prefix = "resource type: ";
  for (const { word, synonyms } of SYNONYMS) {
    for (const synonym of synonyms) {
      const result = await EmbeddingSimilarity({
        prefix,
        output: word,
        expected: synonym,
      });
      expect(result.score).toBeGreaterThan(0.6);
    }
  }

  for (let i = 0; i < UNRELATED.length; i++) {
    for (let j = 0; j < UNRELATED.length; j++) {
      if (i == j) {
        continue;
      }

      const word1 = UNRELATED[i];
      const word2 = UNRELATED[j];
      const result = await EmbeddingSimilarity({
        prefix,
        output: word1,
        expected: word2,
      });
      expect(result.score).toBeLessThan(0.5);
    }
  }
}, 600000);
