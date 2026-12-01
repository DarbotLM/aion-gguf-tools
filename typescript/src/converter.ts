import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import type { DecoderConfiguration, GgufValue, TensorPlan } from "./domain.js";
import { writeGguf } from "./gguf.js";
import { asFloat32, convertQuantized, OnnxBundle, readConfiguration } from "./onnx.js";

export interface ConvertOptions {
  readonly modelDirectory: string;
  readonly outputPath: string;
  readonly maxLayers?: number;
  readonly dryRun: boolean;
  readonly verbose: boolean;
}

const CHAT_TEMPLATE =
  "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}";

function makeQuantizedPlan(
  name: string,
  prefix: string,
  bundle: OnnxBundle,
): TensorPlan {
  const node = bundle.findNode(prefix);
  const width = node.attributes.get("K")!;
  const rows = node.attributes.get("N")!;
  const bits = node.attributes.get("bits")!;
  const blockSize = node.attributes.get("block_size")!;
  const tensorType = bits === 8n && blockSize === 32n ? 8 : 2;
  const length = rows * (width / 32n) * BigInt(tensorType === 8 ? 34 : 18);
  return {
    name,
    dimensions: [rows, width],
    tensorType,
    length,
    load: async () => (await convertQuantized(bundle, prefix)).data,
  };
}

function makeFloat32Plan(name: string, source: string, bundle: OnnxBundle): TensorPlan {
  const tensor = bundle.getTensor(source);
  const elements = tensor.dimensions.reduce((total, value) => total * value, 1n);
  return {
    name,
    dimensions: tensor.dimensions,
    tensorType: 0,
    length: elements * 4n,
    load: () => asFloat32(bundle, source),
  };
}

async function tokenizerMetadata(
  modelDirectory: string,
  config: DecoderConfiguration,
): Promise<readonly (readonly [string, GgufValue])[]> {
  const parsed: unknown = JSON.parse(await readFile(path.join(modelDirectory, "tokenizer.json"), "utf8"));
  if (!isRecord(parsed) || !isRecord(parsed.model) || !isRecord(parsed.model.vocab)) {
    throw new Error("tokenizer.json is missing model.vocab");
  }
  const tokens = Array.from({ length: config.vocabularySize }, () => "");
  const tokenTypes = Array.from({ length: config.vocabularySize }, () => 1);
  Object.entries(parsed.model.vocab).forEach(([token, id]) => {
    if (typeof id === "number" && id >= 0 && id < tokens.length) tokens[id] = token;
  });
  const addedTokens = parsed.added_tokens;
  if (Array.isArray(addedTokens)) {
    addedTokens.forEach((item) => {
      if (!isRecord(item)) return;
      const id = item.id;
      const content = item.content;
      if (typeof id !== "number" || typeof content !== "string" || id < 0 || id >= tokens.length) return;
      tokens[id] = content;
      tokenTypes[id] = item.special === true ? 3 : 4;
    });
  }
  const missing = tokens.findIndex((token) => token === "");
  if (missing >= 0) throw new Error(`tokenizer is missing token ID ${missing}`);
  const mergeValues = parsed.model.merges;
  const merges = Array.isArray(mergeValues)
    ? mergeValues.map((item) => (Array.isArray(item) ? item.join(" ") : String(item)))
    : [];
  return [
    ["general.architecture", { kind: "string", value: "qwen3" }],
    ["general.name", { kind: "string", value: "Aion-1.0-Instruct" }],
    ["general.description", { kind: "string", value: "Aion Edge ONNX bundle converted directly to GGUF" }],
    ["general.file_type", { kind: "uint32", value: 2 }],
    ["qwen3.context_length", { kind: "uint32", value: config.contextLength }],
    ["qwen3.embedding_length", { kind: "uint32", value: config.hiddenSize }],
    ["qwen3.feed_forward_length", { kind: "uint32", value: config.intermediateSize }],
    ["qwen3.block_count", { kind: "uint32", value: config.layerCount }],
    ["qwen3.attention.head_count", { kind: "uint32", value: config.attentionHeads }],
    ["qwen3.attention.head_count_kv", { kind: "uint32", value: config.keyValueHeads }],
    ["qwen3.attention.key_length", { kind: "uint32", value: config.headSize }],
    ["qwen3.attention.value_length", { kind: "uint32", value: config.headSize }],
    ["qwen3.rope.dimension_count", { kind: "uint32", value: config.headSize }],
    ["qwen3.rope.freq_base", { kind: "float32", value: config.ropeTheta }],
    ["qwen3.attention.layer_norm_rms_epsilon", { kind: "float32", value: config.rmsNormEpsilon }],
    ["tokenizer.ggml.model", { kind: "string", value: "gpt2" }],
    ["tokenizer.ggml.pre", { kind: "string", value: "qwen2" }],
    ["tokenizer.ggml.tokens", { kind: "stringArray", value: tokens }],
    ["tokenizer.ggml.token_type", { kind: "int32Array", value: tokenTypes }],
    ["tokenizer.ggml.merges", { kind: "stringArray", value: merges }],
    ["tokenizer.ggml.bos_token_id", { kind: "uint32", value: config.bosTokenId }],
    ["tokenizer.ggml.eos_token_id", { kind: "uint32", value: config.eosTokenId }],
    ["tokenizer.ggml.padding_token_id", { kind: "uint32", value: config.padTokenId }],
    ["tokenizer.ggml.add_bos_token", { kind: "boolean", value: false }],
    ["tokenizer.ggml.add_eos_token", { kind: "boolean", value: false }],
    ["tokenizer.chat_template", { kind: "string", value: CHAT_TEMPLATE }],
  ];
}

export async function convert(options: ConvertOptions): Promise<void> {
  const bundle = await OnnxBundle.load(options.modelDirectory);
  const config = await readConfiguration(options.modelDirectory, bundle);
  const layers = Math.min(options.maxLayers ?? config.layerCount, config.layerCount);
  const plans: TensorPlan[] = [makeQuantizedPlan("token_embd.weight", "lm_head", bundle)];
  for (let layer = 0; layer < layers; layer += 1) {
    const prefix = `model.layers.${layer}`;
    plans.push(makeFloat32Plan(`blk.${layer}.attn_norm.weight`, `${prefix}.input_layernorm.weight`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.attn_q.weight`, `${prefix}.self_attn.q_proj`, bundle));
    plans.push(makeFloat32Plan(`blk.${layer}.attn_q_norm.weight`, `${prefix}.self_attn.q_norm.weight`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.attn_k.weight`, `${prefix}.self_attn.k_proj`, bundle));
    plans.push(makeFloat32Plan(`blk.${layer}.attn_k_norm.weight`, `${prefix}.self_attn.k_norm.weight`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.attn_v.weight`, `${prefix}.self_attn.v_proj`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.attn_output.weight`, `${prefix}.self_attn.o_proj`, bundle));
    plans.push(makeFloat32Plan(`blk.${layer}.ffn_norm.weight`, `${prefix}.post_attention_layernorm.weight`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.ffn_gate.weight`, `${prefix}.mlp.gate_proj`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.ffn_down.weight`, `${prefix}.mlp.down_proj`, bundle));
    plans.push(makeQuantizedPlan(`blk.${layer}.ffn_up.weight`, `${prefix}.mlp.up_proj`, bundle));
  }
  plans.push(makeFloat32Plan("output_norm.weight", "model.norm.weight", bundle));

  if (options.verbose) {
    plans.forEach((plan) => console.error(`${plan.name.padEnd(38)} [${plan.dimensions.join(", ")}] type=${plan.tensorType} bytes=${plan.length}`));
  }
  if (options.dryRun) {
    for (const plan of plans) {
      const data = await plan.load();
      if (BigInt(data.length) !== plan.length) {
        throw new Error(`${plan.name}: loaded ${data.length} bytes, expected ${plan.length}`);
      }
    }
    console.log(`dry run complete: ${plans.length} tensors, Python-free TypeScript/Node.js path`);
    return;
  }
  await mkdir(path.dirname(path.resolve(options.outputPath)), { recursive: true });
  await writeGguf(options.outputPath, await tokenizerMetadata(options.modelDirectory, config), plans);
  console.log(`wrote ${options.outputPath}`);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
