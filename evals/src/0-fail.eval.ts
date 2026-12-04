import { Eval } from "braintrust";

Eval("Autoevals", {
  experimentName: "eval-action-failure-test",
  data: () => {
    throw new Error("Intentional failure to test eval-action");
  },
  task: (input: string) => input,
  scores: [],
});
