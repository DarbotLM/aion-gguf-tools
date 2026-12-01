import { open, readFile } from "node:fs/promises";
import path from "node:path";
import type { DecoderConfiguration, OnnxModel, OnnxNode, OnnxTensor, QuantizedTensor } from "./domain.js";
import { readOnnxModel } from "./proto.js";

export class OnnxBundle {
  public readonly model: OnnxModel;

  public static async load(modelDirectory: string): Promise<OnnxBundle> {
    const model = readOnnxModel(await readFile(path.join(modelDirectory, "model.onnx")));
    return new OnnxBundle(modelDirectory, model);
  }

  private constructor(
    public readonly modelDirectory: string,
    model: OnnxModel,
  ) {
    this.model = model;
  }

  public getTensor(name: string): OnnxTensor {
    const tensor = this.model.tensors.get(name);
    if (tensor === undefined) throw new Error(`missing ONNX tensor: ${name}`);
    return tensor;
  }

  public findNode(prefix: string): OnnxNode {
    const matches = this.model.nodes.filter(
      (node) => node.operatorType === "MatMulNBits" && node.inputs.some((input) => input.includes(prefix)),
    );
    if (matches.length !== 1) {
      throw new Error(`expected one MatMulNBits node for ${prefix}, found ${matches.length}`);
    }
    return matches[0]!;
  }

  public async readTensor(name: string): Promise<readonly [OnnxTensor, Buffer]> {
    const tensor = this.getTensor(name);
    let data: Buffer;
    if (tensor.rawData !== undefined) {
      data = Buffer.from(tensor.rawData);
    } else if (tensor.externalLocation !== undefined) {
      if (
        tensor.externalLength === undefined ||
        tensor.externalLength > BigInt(Number.MAX_SAFE_INTEGER) ||
        tensor.externalOffset > BigInt(Number.MAX_SAFE_INTEGER)
      ) {
        throw new Error(`${name}: invalid external tensor length`);
      }
      if (path.isAbsolute(tensor.externalLocation)) {
        throw new Error(`${name}: external tensor path must be relative`);
      }
      const root = path.resolve(this.modelDirectory);
      const resolved = path.resolve(root, tensor.externalLocation);
      const relative = path.relative(root, resolved);
      if (relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative)) {
        throw new Error(`${name}: external tensor path escapes the model directory`);
      }
      const file = await open(resolved, "r");
      try {
        data = Buffer.alloc(Number(tensor.externalLength));
        await file.read(data, 0, data.length, Number(tensor.externalOffset));
      } finally {
        await file.close();
      }
    } else {
      throw new Error(`tensor ${name} has no raw or external data`);
    }

    const expected = product(tensor.dimensions) * BigInt(elementSize(tensor.dataType));
    if (BigInt(data.length) !== expected) {
      throw new Error(`${name}: expected ${expected} data bytes, got ${data.length}`);
    }
    return [tensor, data];
  }
}

function product(values: readonly bigint[]): bigint {
  return values.reduce((total, value) => total * value, 1n);
}

function elementSize(dataType: number): number {
  if (dataType === 1 || dataType === 6) return 4;
  if (dataType === 2 || dataType === 3) return 1;
  if (dataType === 7) return 8;
  if (dataType === 10) return 2;
  throw new Error(`unsupported ONNX tensor dtype ${dataType}`);
}

function halfToFloat16Bits(value: number): number {
  const single = Buffer.allocUnsafe(4);
  single.writeFloatLE(value);
  const bits = single.readUInt32LE();
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) return sign | (mantissa === 0 ? 0x7c00 : 0x7e00);
  const halfExponent = exponent - 112;
  if (halfExponent >= 31) return sign | 0x7c00;
  if (halfExponent <= 0) {
    if (halfExponent < -10) return sign;
    const shifted = (mantissa | 0x800000) >> (1 - halfExponent);
    return sign | ((shifted + 0xfff + ((shifted >>> 13) & 1)) >>> 13);
  }
  return sign | (halfExponent << 10) | ((mantissa + 0xfff + ((mantissa >>> 13) & 1)) >>> 13);
}

function halfBitsToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * (fraction / 1024) * 2 ** -14;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function scaleToHalfBytes(tensor: OnnxTensor, data: Buffer): Buffer {
  if (tensor.dataType === 10) return Buffer.from(data);
  if (tensor.dataType !== 1) throw new Error(`unsupported ONNX scale dtype ${tensor.dataType}`);
  const output = Buffer.alloc(data.length / 2);
  for (let index = 0; index < data.length / 4; index += 1) {
    output.writeUInt16LE(halfToFloat16Bits(data.readFloatLE(index * 4)), index * 2);
  }
  return output;
}

function requireWidth(prefix: string, width: bigint, quantization: string): void {
  if (width % 32n !== 0n) {
    throw new Error(`${prefix}: ${quantization} requires K divisible by 32, got K=${width}`);
  }
}

function attribute(node: OnnxNode, name: string): bigint {
  const value = node.attributes.get(name);
  if (value === undefined) throw new Error(`missing MatMulNBits attribute ${name}`);
  return value;
}

function numberFromBigInt(value: bigint, label: string): number {
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error(`${label} exceeds the safe Node.js integer range`);
  return Number(value);
}

async function dequantize(bundle: OnnxBundle, node: OnnxNode): Promise<Buffer> {
  const width = numberFromBigInt(attribute(node, "K"), "K");
  const rows = numberFromBigInt(attribute(node, "N"), "N");
  const bits = numberFromBigInt(attribute(node, "bits"), "bits");
  const blockSize = numberFromBigInt(attribute(node, "block_size"), "block_size");
  if (bits !== 2 && bits !== 4 && bits !== 8) {
    throw new Error(`unsupported quantization bits: ${bits}`);
  }
  const [, packed] = await bundle.readTensor(node.inputs[1]!);
  const [scaleTensor, scalesData] = await bundle.readTensor(node.inputs[2]!);
  const blocksPerRow = Math.ceil(width / blockSize);
  const output = Buffer.alloc(rows * width * 4);
  const scales =
    scaleTensor.dataType === 10
      ? Array.from({ length: rows * blocksPerRow }, (_, index) => halfBitsToFloat(scalesData.readUInt16LE(index * 2)))
      : Array.from({ length: rows * blocksPerRow }, (_, index) => scalesData.readFloatLE(index * 4));
  if (scaleTensor.dataType !== 10 && scaleTensor.dataType !== 1) {
    throw new Error(`unsupported ONNX scale dtype ${scaleTensor.dataType}`);
  }
  const valuesPerByte = bits === 2 ? 4 : bits === 4 ? 2 : 1;
  const expected = rows * blocksPerRow * (blockSize / valuesPerByte);
  if (packed.length !== expected) throw new Error(`expected packed payload ${expected}, got ${packed.length}`);
  const zeroPoint = 2 ** (bits - 1);
  for (let row = 0; row < rows; row += 1) {
    for (let block = 0; block < blocksPerRow; block += 1) {
      const scale = scales[row * blocksPerRow + block]!;
      for (let index = 0; index < blockSize && block * blockSize + index < width; index += 1) {
        const logical = row * blocksPerRow * blockSize + block * blockSize + index;
        const byte = packed[Math.floor(logical / valuesPerByte)]!;
        const code = bits === 8 ? byte : (byte >>> ((logical % valuesPerByte) * bits)) & ((1 << bits) - 1);
        output.writeFloatLE((code - zeroPoint) * scale, (row * width + block * blockSize + index) * 4);
      }
    }
  }
  return output;
}

function quantizeFloat32ToQ4(data: Buffer, rows: number, width: number): Buffer {
  const output = Buffer.alloc(rows * (width / 32) * 18);
  let outputOffset = 0;
  for (let row = 0; row < rows; row += 1) {
    for (let block = 0; block < width / 32; block += 1) {
      const values = Array.from(
        { length: 32 },
        (_, index) => data.readFloatLE((row * width + block * 32 + index) * 4),
      );
      let maxIndex = 0;
      let maxMagnitude = 0;
      values.forEach((value, index) => {
        if (Math.abs(value) > maxMagnitude) {
          maxMagnitude = Math.abs(value);
          maxIndex = index;
        }
      });
      const scale = values[maxIndex]! / -8;
      output.writeUInt16LE(halfToFloat16Bits(scale), outputOffset);
      outputOffset += 2;
      const codes = values.map((value) =>
        scale === 0 ? 8 : Math.max(0, Math.min(15, Math.trunc(value / scale + 8.5))),
      );
      for (let index = 0; index < 16; index += 1) {
        output[outputOffset + index] = codes[index]! | (codes[index + 16]! << 4);
      }
      outputOffset += 16;
    }
  }
  return output;
}

export async function convertQuantized(bundle: OnnxBundle, prefix: string): Promise<QuantizedTensor> {
  const node = bundle.findNode(prefix);
  const bits = attribute(node, "bits");
  const blockSize = attribute(node, "block_size");
  const width64 = attribute(node, "K");
  const rows64 = attribute(node, "N");
  const width = numberFromBigInt(width64, "K");
  const rows = numberFromBigInt(rows64, "N");

  if (bits === 8n && blockSize === 32n) {
    requireWidth(prefix, width64, "Q8_0");
    const [, packed] = await bundle.readTensor(node.inputs[1]!);
    const [scaleTensor, scaleData] = await bundle.readTensor(node.inputs[2]!);
    const scales = scaleToHalfBytes(scaleTensor, scaleData);
    const blocksPerRow = width / 32;
    const output = Buffer.alloc(rows * blocksPerRow * 34);
    let offset = 0;
    for (let block = 0; block < rows * blocksPerRow; block += 1) {
      scales.copy(output, offset, block * 2, block * 2 + 2);
      for (let index = 0; index < 32; index += 1) {
        output[offset + 2 + index] = (packed[block * 32 + index]! - 128) & 0xff;
      }
      offset += 34;
    }
    return { data: output, dimensions: [rows64, width64], tensorType: 8 };
  }

  requireWidth(prefix, width64, "Q4_0");
  if (bits === 4n && blockSize === 32n) {
    const [, packed] = await bundle.readTensor(node.inputs[1]!);
    const [scaleTensor, scaleData] = await bundle.readTensor(node.inputs[2]!);
    const scales = scaleToHalfBytes(scaleTensor, scaleData);
    const blocksPerRow = width / 32;
    const output = Buffer.alloc(rows * blocksPerRow * 18);
    let offset = 0;
    for (let block = 0; block < rows * blocksPerRow; block += 1) {
      scales.copy(output, offset, block * 2, block * 2 + 2);
      const values = Buffer.alloc(32);
      for (let index = 0; index < 16; index += 1) {
        const value = packed[block * 16 + index]!;
        values[index * 2] = value & 0x0f;
        values[index * 2 + 1] = value >>> 4;
      }
      for (let index = 0; index < 16; index += 1) {
        output[offset + 2 + index] = values[index]! | (values[index + 16]! << 4);
      }
      offset += 18;
    }
    return { data: output, dimensions: [rows64, width64], tensorType: 2 };
  }

  const data = quantizeFloat32ToQ4(await dequantize(bundle, node), rows, width);
  return { data, dimensions: [rows64, width64], tensorType: 2 };
}

export async function asFloat32(bundle: OnnxBundle, name: string): Promise<Buffer> {
  const [tensor, data] = await bundle.readTensor(name);
  if (tensor.dataType === 1) return Buffer.from(data);
  if (tensor.dataType !== 10) throw new Error(`cannot convert ONNX dtype ${tensor.dataType} to float32 for ${name}`);
  const output = Buffer.alloc(data.length * 2);
  for (let index = 0; index < data.length / 2; index += 1) {
    output.writeFloatLE(halfBitsToFloat(data.readUInt16LE(index * 2)), index * 4);
  }
  return output;
}

export async function readConfiguration(modelDirectory: string, bundle: OnnxBundle): Promise<DecoderConfiguration> {
  const parsed: unknown = JSON.parse(await readFile(path.join(modelDirectory, "genai_config.json"), "utf8"));
  if (!isRecord(parsed) || !isRecord(parsed.model)) throw new Error("genai_config.json is missing model configuration");
  const model = parsed.model;
  if (!isRecord(model.decoder)) throw new Error("genai_config.json is missing model.decoder");
  const decoder = model.decoder;
  const integer = (key: string): number => {
    const value = decoder[key] ?? model[key];
    if (typeof value !== "number" || !Number.isInteger(value)) throw new Error(`missing integer config value: ${key}`);
    return value;
  };
  const floating = (key: string, fallback: number): number => {
    const value = decoder[key] ?? model[key] ?? fallback;
    return typeof value === "number" ? value : fallback;
  };
  const intermediate =
    decoder.intermediate_size ?? model.intermediate_size ?? Number(attribute(bundle.findNode("model.layers.0.mlp.gate_proj"), "N"));
  if (typeof intermediate !== "number") throw new Error("missing integer config value: intermediate_size");
  const tokenId = (key: string, fallback: number): number => {
    const value = decoder[key] ?? model[key] ?? fallback;
    if (Array.isArray(value) && typeof value[0] === "number") return value[0];
    return typeof value === "number" ? value : fallback;
  };
  return {
    contextLength: integer("context_length"),
    hiddenSize: integer("hidden_size"),
    intermediateSize: intermediate,
    layerCount: integer("num_hidden_layers"),
    attentionHeads: integer("num_attention_heads"),
    keyValueHeads: integer("num_key_value_heads"),
    headSize: integer("head_size"),
    ropeTheta: floating("rope_theta", 1_000_000),
    rmsNormEpsilon: floating("rms_norm_eps", 1e-6),
    vocabularySize: integer("vocab_size"),
    bosTokenId: tokenId("bos_token_id", 1),
    eosTokenId: tokenId("eos_token_id", 200018),
    padTokenId: tokenId("pad_token_id", 199999),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
