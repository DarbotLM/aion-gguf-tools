namespace Aion.Gguf.Tools

open System
open System.Collections.Generic
open System.Text

module internal Proto =
    type Reader(bytes: byte array) =
        let mutable position = 0

        member _.IsAtEnd = position >= bytes.Length
        member _.Position = position

        member _.ReadVarint() =
            let mutable result = 0UL
            let mutable shift = 0
            let mutable finished = false
            while not finished do
                if position >= bytes.Length then
                    raise (InvalidOperationException("unexpected end of protobuf data"))
                let current = bytes[position]
                position <- position + 1
                result <- result ||| (uint64 (current &&& 0x7Fuy) <<< shift)
                if current &&& 0x80uy = 0uy then
                    finished <- true
                else
                    shift <- shift + 7
                    if shift >= 70 then
                        raise (InvalidOperationException("protobuf varint is too long"))
            result

        member this.ReadTag() =
            let tag = this.ReadVarint()
            int (tag >>> 3), int (tag &&& 7UL)

        member this.ReadBytes() =
            let length64 = this.ReadVarint()
            if length64 > uint64 Int32.MaxValue then
                raise (InvalidOperationException("protobuf field is too large"))
            let length = int length64
            if length > bytes.Length - position then
                raise (InvalidOperationException("unexpected end of protobuf length-delimited field"))
            let result = bytes.AsSpan(position, length).ToArray()
            position <- position + length
            result

        member this.ReadString() = this.ReadBytes() |> Encoding.UTF8.GetString

        member this.ReadPackedVarints() =
            let values = ResizeArray<int64>()
            let mutable current = 0
            let item = this.ReadBytes()
            let nested = Reader(item)
            while not nested.IsAtEnd do
                values.Add(int64 (nested.ReadVarint()))
                current <- current + 1
            values.ToArray()

        member this.Skip(wireType: int) =
            match wireType with
            | 0 -> this.ReadVarint() |> ignore
            | 1 ->
                if bytes.Length - position < 8 then raise (InvalidOperationException("truncated fixed64"))
                position <- position + 8
            | 2 -> this.ReadBytes() |> ignore
            | 5 ->
                if bytes.Length - position < 4 then raise (InvalidOperationException("truncated fixed32"))
                position <- position + 4
            | _ -> raise (InvalidOperationException($"unsupported protobuf wire type {wireType}"))

    let private readEntry bytes =
        let reader = Reader(bytes)
        let mutable key = ""
        let mutable value = ""
        while not reader.IsAtEnd do
            let field, wire = reader.ReadTag()
            match field, wire with
            | 1, 2 -> key <- reader.ReadString()
            | 2, 2 -> value <- reader.ReadString()
            | _ -> reader.Skip(wire)
        key, value

    let readAttribute bytes =
        let reader = Reader(bytes)
        let mutable name = ""
        let mutable integer = None
        while not reader.IsAtEnd do
            let field, wire = reader.ReadTag()
            match field, wire with
            | 1, 2 -> name <- reader.ReadString()
            | 3, 0 -> integer <- Some(int64 (reader.ReadVarint()))
            | _ -> reader.Skip(wire)
        name, integer

    let readNode bytes =
        let reader = Reader(bytes)
        let inputs = ResizeArray<string>()
        let attributes = ResizeArray<string * int64>()
        let mutable operatorType = ""
        while not reader.IsAtEnd do
            let field, wire = reader.ReadTag()
            match field, wire with
            | 1, 2 -> inputs.Add(reader.ReadString())
            | 4, 2 -> operatorType <- reader.ReadString()
            | 5, 2 ->
                let name, value = readAttribute (reader.ReadBytes())
                match value with
                | Some integer -> attributes.Add(name, integer)
                | None -> ()
            | _ -> reader.Skip(wire)

        { Inputs = inputs.ToArray()
          OperatorType = operatorType
          Attributes = attributes |> Map.ofSeq }

    let readTensor bytes =
        let reader = Reader(bytes)
        let dimensions = ResizeArray<int64>()
        let mutable name = ""
        let mutable dataType = 0
        let mutable rawData = None
        let externalData = Dictionary<string, string>()
        while not reader.IsAtEnd do
            let field, wire = reader.ReadTag()
            match field, wire with
            | 1, 0 -> dimensions.Add(int64 (reader.ReadVarint()))
            | 1, 2 ->
                reader.ReadPackedVarints() |> Array.iter dimensions.Add
            | 2, 0 -> dataType <- int (reader.ReadVarint())
            | 8, 2 -> name <- reader.ReadString()
            | 9, 2 -> rawData <- Some(reader.ReadBytes())
            | 13, 2 ->
                let key, value = readEntry (reader.ReadBytes())
                externalData[key] <- value
            | _ -> reader.Skip(wire)

        let tryInt key defaultValue =
            match externalData.TryGetValue(key) with
            | true, value -> Int64.Parse(value, Globalization.CultureInfo.InvariantCulture)
            | _ -> defaultValue

        { Name = name
          DataType = dataType
          Dimensions = dimensions.ToArray()
          RawData = rawData
          ExternalLocation =
            match externalData.TryGetValue("location") with
            | true, value -> Some value
            | _ -> None
          ExternalOffset = tryInt "offset" 0L
          ExternalLength = tryInt "length" -1L }

    let readModel (bytes: byte array) =
        let reader = Reader(bytes)
        let mutable graph = None
        while not reader.IsAtEnd do
            let field, wire = reader.ReadTag()
            match field, wire with
            | 7, 2 -> graph <- Some(reader.ReadBytes())
            | _ -> reader.Skip(wire)

        let graphBytes =
            graph
            |> Option.defaultWith (fun () -> raise (InvalidOperationException("ONNX model has no graph")))

        let graphReader = Reader(graphBytes)
        let tensors = ResizeArray<OnnxTensor>()
        let nodes = ResizeArray<OnnxNode>()
        while not graphReader.IsAtEnd do
            let field, wire = graphReader.ReadTag()
            match field, wire with
            | 1, 2 -> nodes.Add(readNode (graphReader.ReadBytes()))
            | 5, 2 -> tensors.Add(readTensor (graphReader.ReadBytes()))
            | _ -> graphReader.Skip(wire)

        { Tensors = tensors |> Seq.map (fun tensor -> tensor.Name, tensor) |> Map.ofSeq
          Nodes = nodes.ToArray() }
