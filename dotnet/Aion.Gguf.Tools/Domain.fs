namespace Aion.Gguf.Tools

open System
open System.IO

type OnnxTensor =
    { Name: string
      DataType: int
      Dimensions: int64 array
      RawData: byte array option
      ExternalLocation: string option
      ExternalOffset: int64
      ExternalLength: int64 }

type OnnxNode =
    { Inputs: string array
      OperatorType: string
      Attributes: Map<string, int64> }

type OnnxModel =
    { Tensors: Map<string, OnnxTensor>
      Nodes: OnnxNode array }

type DecoderConfiguration =
    { ContextLength: int
      HiddenSize: int
      IntermediateSize: int
      LayerCount: int
      AttentionHeads: int
      KeyValueHeads: int
      HeadSize: int
      RopeTheta: float32
      RmsNormEpsilon: float32
      VocabularySize: int
      BosTokenId: int
      EosTokenId: int
      PadTokenId: int }

type QuantizedTensor =
    { Data: byte array
      Dimensions: int64 array
      TensorType: uint32 }

type TensorPlan =
    { Name: string
      Dimensions: int64 array
      TensorType: uint32
      Length: int64
      Load: unit -> byte array }

type Bundle(modelDirectory: string, model: OnnxModel) =
    member _.ModelDirectory = modelDirectory
    member _.Model = model

    member this.ReadTensor(tensor: OnnxTensor) : byte array =
        match tensor.RawData, tensor.ExternalLocation with
        | Some data, _ -> data
        | None, Some location ->
            if Path.IsPathRooted(location) then
                failwith $"external tensor path must be relative: {location}"
            let root = Path.GetFullPath(this.ModelDirectory)
            let path = Path.GetFullPath(Path.Combine(root, location.Replace('/', Path.DirectorySeparatorChar)))
            let relative = Path.GetRelativePath(root, path)
            if relative = ".." || relative.StartsWith(".." + string Path.DirectorySeparatorChar, StringComparison.Ordinal) || Path.IsPathRooted(relative) then
                failwith $"external tensor path escapes the model directory: {location}"
            use stream = File.OpenRead(path)
            if tensor.ExternalOffset < 0L || tensor.ExternalLength < 0L || tensor.ExternalLength > int64 Int32.MaxValue then
                failwith $"invalid external range for {tensor.Name}"

            stream.Seek(tensor.ExternalOffset, SeekOrigin.Begin) |> ignore
            let buffer = Array.zeroCreate<byte> (int tensor.ExternalLength)
            stream.ReadExactly(buffer)
            buffer
        | None, None ->
            failwith $"tensor {tensor.Name} has no raw or external data"

    member this.GetTensor(name: string) =
        match model.Tensors.TryFind(name) with
        | Some tensor -> tensor
        | None -> failwith $"missing ONNX tensor: {name}"

    member this.FindNode(prefix: string) =
        let matches =
            model.Nodes
            |> Array.filter (fun node -> node.OperatorType = "MatMulNBits" && node.Inputs |> Array.exists (fun value -> value.Contains(prefix, StringComparison.Ordinal)))

        match matches with
        | [| node |] -> node
        | _ -> failwith $"expected one MatMulNBits node for {prefix}, found {matches.Length}"
