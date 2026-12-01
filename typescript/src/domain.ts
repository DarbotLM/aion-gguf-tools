export interface OnnxTensor {
  readonly name: string;
  readonly dataType: number;
  readonly dimensions: readonly bigint[];
  readonly rawData?: Buffer;
  readonly externalLocation?: string;
  readonly externalOffset: bigint;
  readonly externalLength?: bigint;
}

export interface OnnxNode {
  readonly inputs: readonly string[];
  readonly operatorType: string;
  readonly attributes: ReadonlyMap<string, bigint>;
}

export interface OnnxModel {
  readonly tensors: ReadonlyMap<string, OnnxTensor>;
  readonly nodes: readonly OnnxNode[];
}

export interface DecoderConfiguration {
  readonly contextLength: number;
  readonly hiddenSize: number;
  readonly intermediateSize: number;
  readonly layerCount: number;
  readonly attentionHeads: number;
  readonly keyValueHeads: number;
  readonly headSize: number;
  readonly ropeTheta: number;
  readonly rmsNormEpsilon: number;
  readonly vocabularySize: number;
  readonly bosTokenId: number;
  readonly eosTokenId: number;
  readonly padTokenId: number;
}

export interface QuantizedTensor {
  readonly data: Buffer;
  readonly dimensions: readonly bigint[];
  readonly tensorType: number;
}

export interface TensorPlan {
  readonly name: string;
  readonly dimensions: readonly bigint[];
  readonly tensorType: number;
  readonly length: bigint;
  readonly load: () => Buffer | Promise<Buffer>;
}

export type GgufValue =
  | { readonly kind: "uint32"; readonly value: number }
  | { readonly kind: "int32"; readonly value: number }
  | { readonly kind: "float32"; readonly value: number }
  | { readonly kind: "boolean"; readonly value: boolean }
  | { readonly kind: "string"; readonly value: string }
  | { readonly kind: "stringArray"; readonly value: readonly string[] }
  | { readonly kind: "int32Array"; readonly value: readonly number[] };
