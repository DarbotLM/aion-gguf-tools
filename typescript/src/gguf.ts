import { createWriteStream } from "node:fs";
import { randomUUID } from "node:crypto";
import { rename, rm } from "node:fs/promises";
import type { GgufValue, TensorPlan } from "./domain.js";

const ALIGNMENT = 32;

function valueType(value: GgufValue): number {
  switch (value.kind) {
    case "uint32": return 4;
    case "int32": return 5;
    case "float32": return 6;
    case "boolean": return 7;
    case "string": return 8;
    case "stringArray":
    case "int32Array": return 9;
  }
}

function chunks(): { readonly bytes: Buffer[]; readonly length: () => number; readonly push: (value: Buffer) => void } {
  const bytes: Buffer[] = [];
  let total = 0;
  return {
    bytes,
    length: () => total,
    push(value) {
      bytes.push(value);
      total += value.length;
    },
  };
}

function writeUInt32(target: ReturnType<typeof chunks>, value: number): void {
  const buffer = Buffer.allocUnsafe(4);
  buffer.writeUInt32LE(value);
  target.push(buffer);
}

function writeUInt64(target: ReturnType<typeof chunks>, value: bigint): void {
  const buffer = Buffer.allocUnsafe(8);
  buffer.writeBigUInt64LE(value);
  target.push(buffer);
}

function writeString(target: ReturnType<typeof chunks>, value: string): void {
  const buffer = Buffer.from(value, "utf8");
  writeUInt64(target, BigInt(buffer.length));
  target.push(buffer);
}

function writeScalar(target: ReturnType<typeof chunks>, value: GgufValue): void {
  if (value.kind === "uint32") {
    writeUInt32(target, value.value);
  } else if (value.kind === "int32") {
    const buffer = Buffer.allocUnsafe(4);
    buffer.writeInt32LE(value.value);
    target.push(buffer);
  } else if (value.kind === "float32") {
    const buffer = Buffer.allocUnsafe(4);
    buffer.writeFloatLE(value.value);
    target.push(buffer);
  } else if (value.kind === "boolean") {
    target.push(Buffer.from([value.value ? 1 : 0]));
  } else if (value.kind === "string") {
    writeString(target, value.value);
  } else if (value.kind === "stringArray") {
    writeUInt32(target, 8);
    writeUInt64(target, BigInt(value.value.length));
    value.value.forEach((item) => writeString(target, item));
  } else {
    writeUInt32(target, 5);
    writeUInt64(target, BigInt(value.value.length));
    value.value.forEach((item) => {
      const buffer = Buffer.allocUnsafe(4);
      buffer.writeInt32LE(item);
      target.push(buffer);
    });
  }
}

function expectedLength(plan: TensorPlan): bigint {
  const width = plan.dimensions.length === 2 ? plan.dimensions[1]! : plan.dimensions[0]!;
  const rows = plan.dimensions.length === 2 ? plan.dimensions[0]! : 1n;
  if (plan.tensorType === 0) return rows * width * 4n;
  if (plan.tensorType === 2) return rows * (width / 32n) * 18n;
  if (plan.tensorType === 8) return rows * (width / 32n) * 34n;
  throw new Error(`unsupported GGUF tensor type ${plan.tensorType}`);
}

export async function writeGguf(
  outputPath: string,
  metadata: readonly (readonly [string, GgufValue])[],
  tensors: readonly TensorPlan[],
): Promise<void> {
  tensors.forEach((tensor) => {
    const expected = expectedLength(tensor);
    if (tensor.length !== expected) {
      throw new Error(`${tensor.name}: planned length ${tensor.length} does not match ${expected}`);
    }
  });

  const header = chunks();
  const magic = Buffer.allocUnsafe(4);
  magic.writeUInt32LE(0x4655_4747);
  header.push(magic);
  writeUInt32(header, 3);
  writeUInt64(header, BigInt(tensors.length));
  writeUInt64(header, BigInt(metadata.length));
  metadata.forEach(([key, value]) => {
    writeString(header, key);
    writeUInt32(header, valueType(value));
    writeScalar(header, value);
  });

  let offset = 0n;
  tensors.forEach((tensor) => {
    writeString(header, tensor.name);
    writeUInt32(header, tensor.dimensions.length);
    [...tensor.dimensions].reverse().forEach((dimension) => writeUInt64(header, dimension));
    writeUInt32(header, tensor.tensorType);
    writeUInt64(header, offset);
    offset += tensor.length;
  });

  const paddingLength = (ALIGNMENT - (header.length() % ALIGNMENT)) % ALIGNMENT;
  header.push(Buffer.alloc(paddingLength));

  const temporaryPath = `${outputPath}.${randomUUID()}.tmp`;
  const stream = createWriteStream(temporaryPath);
  try {
    for (const part of header.bytes) {
      if (!stream.write(part)) {
        await new Promise<void>((resolve, reject) => {
          stream.once("drain", resolve);
          stream.once("error", reject);
        });
      }
    }
    for (const tensor of tensors) {
      const data = await tensor.load();
      if (BigInt(data.length) !== tensor.length) {
        throw new Error(`${tensor.name}: loaded ${data.length} bytes, expected ${tensor.length}`);
      }
      if (!stream.write(data)) {
        await new Promise<void>((resolve, reject) => {
          stream.once("drain", resolve);
          stream.once("error", reject);
        });
      }
    }
    await new Promise<void>((resolve, reject) => {
      stream.end(resolve);
      stream.once("error", reject);
    });
    await rm(outputPath, { force: true });
    await rename(temporaryPath, outputPath);
  } finally {
    stream.destroy();
    await rm(temporaryPath, { force: true });
  }
}
