import { z } from "zod/v3";
import * as yaml from "js-yaml";
import type { ReasoningEffort } from "openai/resources/shared";

import battle from "../templates/battle.yaml";
import closed_q_a from "../templates/closed_q_a.yaml";
import factuality from "../templates/factuality.yaml";
import humor from "../templates/humor.yaml";
import possible from "../templates/possible.yaml";
import security from "../templates/security.yaml";
import sql from "../templates/sql.yaml";
import summary from "../templates/summary.yaml";
import translation from "../templates/translation.yaml";
import voice_dead_air from "../templates/voice_dead_air.yaml";
import voice_delivery from "../templates/voice_delivery.yaml";
import voice_interruptions from "../templates/voice_interruptions.yaml";
import voice_task_completion from "../templates/voice_task_completion.yaml";
import voice_transcription_accuracy from "../templates/voice_transcription_accuracy.yaml";

export const modelGradedSpecSchema = z.object({
  prompt: z.string(),
  choice_scores: z.record(z.number()),
  model: z.string().optional(),
  use_cot: z.boolean().optional(),
  temperature: z.number().optional(),
  max_tokens: z.number().optional(),
  reasoning_effort: z
    .custom<ReasoningEffort>((value) => typeof value === "string")
    .optional(),
});

export type ModelGradedSpec = z.infer<typeof modelGradedSpecSchema>;

const templateStrings = {
  battle,
  closed_q_a,
  factuality,
  humor,
  possible,
  security,
  sql,
  summary,
  translation,
  voice_dead_air,
  voice_delivery,
  voice_interruptions,
  voice_task_completion,
  voice_transcription_accuracy,
} as const;

// eslint-disable-next-line @typescript-eslint/consistent-type-assertions
export const templates = Object.fromEntries(
  Object.entries(templateStrings).map(([name, template]) => [
    name,
    modelGradedSpecSchema.parse(
      typeof template === "string" ? yaml.load(template) : template,
    ),
  ]),
) as Record<keyof typeof templateStrings, ModelGradedSpec>;
