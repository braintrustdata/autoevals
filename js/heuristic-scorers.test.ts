import { readFileSync } from "fs";
import { join } from "path";
import { expect, test } from "vitest";
import { JSONDiff, ValidJSON } from "./json";
import { ListContains } from "./list";
import { NumericDiff } from "./number";
import { Levenshtein } from "./string";
import { ExactMatch } from "./value";

// The same fixtures run in py/autoevals/test_heuristic_scorers.py, so both packages must give these scores.
const fixtures = JSON.parse(
  readFileSync(join(__dirname, "../test-data/heuristic_scorers.json"), "utf8"),
);

const scorers: Record<string, (args: any) => any> = {
  ExactMatch,
  JSONDiff,
  Levenshtein,
  ListContains,
  NumericDiff,
  ValidJSON,
};

test.each(Object.entries(fixtures))("%s", async (_, fixture: any) => {
  const { scorer, score, ...args } = fixture;
  const result = await scorers[scorer](args);
  expect(result.score).toBeCloseTo(score, 5);
});
