import type { OnnxModel, OnnxNode, OnnxTensor } from "./domain.js";

class ProtoReader {
  private position = 0;

  public constructor(private readonly bytes: Buffer) {}

  public get isAtEnd(): boolean {
    return this.position >= this.bytes.length;
  }

  public readVarint(): bigint {
    let result = 0n;
    let shift = 0n;
    for (;;) {
      const current = this.bytes[this.position];
      if (current === undefined) {
        throw new Error("unexpected end of protobuf data");
      }
      this.position += 1;
      result |= BigInt(current & 0x7f) << shift;
      if ((current & 0x80) === 0) {
        return result;
      }
      shift += 7n;
      if (shift >= 70n) {
        throw new Error("protobuf varint is too long");
      }
    }
  }

  public readTag(): readonly [number, number] {
    const tag = this.readVarint();
    return [Number(tag >> 3n), Number(tag & 7n)];
  }

  public readBytes(): Buffer {
    const length64 = this.readVarint();
    if (length64 > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new Error("protobuf field is too large");
    }
    const length = Number(length64);
    if (length > this.bytes.length - this.position) {
      throw new Error("unexpected end of protobuf length-delimited field");
    }
    const result = this.bytes.subarray(this.position, this.position + length);
    this.position += length;
    return result;
  }

  public readString(): string {
    return this.readBytes().toString("utf8");
  }

  public readPackedVarints(): bigint[] {
    const nested = new ProtoReader(this.readBytes());
    const values: bigint[] = [];
    while (!nested.isAtEnd) {
      values.push(nested.readVarint());
    }
    return values;
  }

  public skip(wireType: number): void {
    if (wireType === 0) {
      this.readVarint();
      return;
    }
    if (wireType === 1 || wireType === 5) {
      const count = wireType === 1 ? 8 : 4;
      if (count > this.bytes.length - this.position) {
        throw new Error(`truncated protobuf fixed${count * 8}`);
      }
      this.position += count;
      return;
    }
    if (wireType === 2) {
      this.readBytes();
      return;
    }
    throw new Error(`unsupported protobuf wire type ${wireType}`);
  }
}

function readEntry(bytes: Buffer): readonly [string, string] {
  const reader = new ProtoReader(bytes);
  let key = "";
  let value = "";
  while (!reader.isAtEnd) {
    const [field, wire] = reader.readTag();
    if (field === 1 && wire === 2) key = reader.readString();
    else if (field === 2 && wire === 2) value = reader.readString();
    else reader.skip(wire);
  }
  return [key, value];
}

function readAttribute(bytes: Buffer): readonly [string, bigint | undefined] {
  const reader = new ProtoReader(bytes);
  let name = "";
  let integer: bigint | undefined;
  while (!reader.isAtEnd) {
    const [field, wire] = reader.readTag();
    if (field === 1 && wire === 2) name = reader.readString();
    else if (field === 3 && wire === 0) integer = reader.readVarint();
    else reader.skip(wire);
  }
  return [name, integer];
}

function readNode(bytes: Buffer): OnnxNode {
  const reader = new ProtoReader(bytes);
  const inputs: string[] = [];
  const attributes = new Map<string, bigint>();
  let operatorType = "";
  while (!reader.isAtEnd) {
    const [field, wire] = reader.readTag();
    if (field === 1 && wire === 2) inputs.push(reader.readString());
    else if (field === 4 && wire === 2) operatorType = reader.readString();
    else if (field === 5 && wire === 2) {
      const [name, value] = readAttribute(reader.readBytes());
      if (value !== undefined) attributes.set(name, value);
    } else reader.skip(wire);
  }
  return { inputs, operatorType, attributes };
}

function readTensor(bytes: Buffer): OnnxTensor {
  const reader = new ProtoReader(bytes);
  const dimensions: bigint[] = [];
  const externalData = new Map<string, string>();
  let name = "";
  let dataType = 0;
  let rawData: Buffer | undefined;

  while (!reader.isAtEnd) {
    const [field, wire] = reader.readTag();
    if (field === 1 && wire === 0) dimensions.push(reader.readVarint());
    else if (field === 1 && wire === 2) dimensions.push(...reader.readPackedVarints());
    else if (field === 2 && wire === 0) dataType = Number(reader.readVarint());
    else if (field === 8 && wire === 2) name = reader.readString();
    else if (field === 9 && wire === 2) rawData = reader.readBytes();
    else if (field === 13 && wire === 2) {
      const [key, value] = readEntry(reader.readBytes());
      externalData.set(key, value);
    } else reader.skip(wire);
  }

  const externalLocation = externalData.get("location");
  const externalOffsetText = externalData.get("offset");
  const externalLengthText = externalData.get("length");
  return {
    name,
    dataType,
    dimensions,
    ...(rawData === undefined ? {} : { rawData }),
    ...(externalLocation === undefined ? {} : { externalLocation }),
    externalOffset: externalOffsetText === undefined ? 0n : BigInt(externalOffsetText),
    ...(externalLengthText === undefined ? {} : { externalLength: BigInt(externalLengthText) }),
  };
}

export function readOnnxModel(bytes: Buffer): OnnxModel {
  const modelReader = new ProtoReader(bytes);
  let graph: Buffer | undefined;
  while (!modelReader.isAtEnd) {
    const [field, wire] = modelReader.readTag();
    if (field === 7 && wire === 2) graph = modelReader.readBytes();
    else modelReader.skip(wire);
  }
  if (graph === undefined) {
    throw new Error("ONNX model has no graph");
  }

  const graphReader = new ProtoReader(graph);
  const tensors = new Map<string, OnnxTensor>();
  const nodes: OnnxNode[] = [];
  while (!graphReader.isAtEnd) {
    const [field, wire] = graphReader.readTag();
    if (field === 1 && wire === 2) nodes.push(readNode(graphReader.readBytes()));
    else if (field === 5 && wire === 2) {
      const tensor = readTensor(graphReader.readBytes());
      tensors.set(tensor.name, tensor);
    } else graphReader.skip(wire);
  }
  return { tensors, nodes };
}
