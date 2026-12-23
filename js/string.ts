import { Scorer, ScorerArgs } from "./score";
import levenshtein from "js-levenshtein";
import { OpenAIAuth, buildOpenAIClient, getDefaultEmbeddingModel } from "./oai";
import { makePartial, ScorerWithPartial } from "./partial";

/**
 * A simple scorer that uses the Levenshtein distance to compare two strings.
 */
export const Levenshtein: ScorerWithPartial<string, {}> = makePartial(
  (args) => {
    if (args.expected === undefined) {
      throw new Error("LevenshteinScorer requires an expected value");
    }

    const [output, expected] = [`${args.output}`, `${args.expected}`];
    const maxLen = Math.max(output.length, expected.length);

    let score = 1;
    if (maxLen > 0) {
      score = 1 - levenshtein(output, expected) / maxLen;
    }

    return {
      name: "Levenshtein",
      score,
    };
  },

  "Levenshtein",
);

// For back-compat
export const LevenshteinScorer: ScorerWithPartial<string, {}> = Levenshtein;

/**
 * A scorer that uses cosine similarity to compare two strings.
 *
 * @param args
 * @param args.prefix A prefix to prepend to the prompt. This is useful for specifying the domain of the inputs.
 * @param args.model The model to use for the embedding distance. Defaults to "text-embedding-ada-002".
 * @param args.expectedMin The minimum expected score. Defaults to 0.7. Values below this will be scored as 0, and
 * values between this and 1 will be scaled linearly.
 * @returns A score between 0 and 1, where 1 is a perfect match.
 */
export const EmbeddingSimilarity: ScorerWithPartial<
  string,
  {
    prefix?: string;
    expectedMin?: number;
    model?: string;
  } & OpenAIAuth
> = makePartial(async (args) => {
  if (args.expected === undefined) {
    throw new Error("EmbeddingSimilarity requires an expected value");
  }

  const prefix = args.prefix ?? "";
  const expectedMin = args.expectedMin ?? 0.7;

  const [output, expected] = [
    `${prefix}${args.output}`,
    `${prefix}${args.expected}`,
  ];

  const openai = buildOpenAIClient(args);

  const [outputResult, expectedResult] = await Promise.all(
    [output, expected].map((input) =>
      openai.embeddings.create({
        input,
        model: args.model ?? getDefaultEmbeddingModel(),
      }),
    ),
  );

  const score = cosineSimilarity(
    outputResult.data[0].embedding,
    expectedResult.data[0].embedding,
  );

  return {
    name: "EmbeddingSimilarity",
    score: scaleScore(score ?? 0, expectedMin),
    error: score === null ? "EmbeddingSimilarity failed" : undefined,
  };
}, "EmbeddingSimilarity");

function cosineSimilarity(a: number[], b: number[]): number | null {
  if (a.length !== b.length) {
    throw new Error("Embeddings must have the same length");
  }
  if (a.length === 0) {
    return null;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const magnitude = Math.sqrt(normA * normB);
  if (magnitude === 0) {
    return 0;
  }
  return dot / magnitude;
}

function scaleScore(score: number, expectedMin: number): number {
  return Math.min(Math.max((score - expectedMin) / (1 - expectedMin), 0), 1);
}
