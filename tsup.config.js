import { readFile } from "fs/promises";
import { load } from "js-yaml";
import { defineConfig } from "tsup";

// Parse templates at build time so js-yaml is not a runtime dependency.
const yamlPlugin = {
  name: "yaml",
  setup(build) {
    build.onLoad({ filter: /\.yaml$/ }, async (args) => ({
      contents: JSON.stringify(load(await readFile(args.path, "utf8"))),
      loader: "json",
    }));
  },
};

export default defineConfig([
  {
    entry: ["js/index.ts"],
    format: ["cjs", "esm"],
    outDir: "jsdist",
    dts: true,
    esbuildPlugins: [yamlPlugin],
    // Bundle ESM-only dependencies to ensure CJS compatibility (#152)
    noExternal: ["linear-sum-assignment"],
  },
]);
