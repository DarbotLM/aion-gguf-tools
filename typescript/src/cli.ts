#!/usr/bin/env node
import { convert, type ConvertOptions } from "./converter.js";

function usage(): never {
  console.error(
    "Usage: aion-gguf-ts <model-directory> [--outfile <file>] [--max-layers <count>] [--dry-run] [--verbose]",
  );
  process.exit(2);
}

function positiveInteger(value: string, option: string): number {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isInteger(parsed) || parsed < 0) throw new Error(`${option} requires a non-negative integer`);
  return parsed;
}

function parseArgs(args: readonly string[]): ConvertOptions {
  let modelDirectory: string | undefined;
  let outputPath = "aion-q40.gguf";
  let maxLayers: number | undefined;
  let dryRun = false;
  let verbose = false;
  for (let index = 0; index < args.length; index += 1) {
    const value = args[index]!;
    if (value === "--outfile") {
      const next = args[index + 1];
      if (next === undefined) throw new Error("--outfile requires a path");
      outputPath = next;
      index += 1;
    } else if (value === "--max-layers") {
      const next = args[index + 1];
      if (next === undefined) throw new Error("--max-layers requires a count");
      maxLayers = positiveInteger(next, "--max-layers");
      index += 1;
    } else if (value === "--dry-run") {
      dryRun = true;
    } else if (value === "--verbose") {
      verbose = true;
    } else if (value === "-h" || value === "--help") {
      usage();
    } else if (value.startsWith("--")) {
      throw new Error(`unknown option: ${value}`);
    } else if (modelDirectory === undefined) {
      modelDirectory = value;
    } else {
      throw new Error(`unexpected argument: ${value}`);
    }
  }
  if (modelDirectory === undefined) usage();
  return {
    modelDirectory,
    outputPath,
    ...(maxLayers === undefined ? {} : { maxLayers }),
    dryRun,
    verbose,
  };
}

try {
  await convert(parseArgs(process.argv.slice(2)));
} catch (error: unknown) {
  console.error(`aion-gguf-ts: ${error instanceof Error ? error.message : String(error)}`);
  process.exitCode = 1;
}
