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
