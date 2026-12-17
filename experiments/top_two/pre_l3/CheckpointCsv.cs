using System;
using System.Buffers.Text;
using System.IO;
using System.Text;

public static class CheckpointCsv
{
    public static void Export(string input, string output, bool dates)
    {
        var buffer = new byte[4 * 1024 * 1024];
        using var source = File.OpenRead(input);
        using var writer = new BinaryWriter(new BufferedStream(File.Create(output), buffer.Length));
        int used = 0, rows = 0;
        int[] fields = null;
        double[] latest = new double[29];
        while (true)
        {
            int added = source.Read(buffer, used, buffer.Length - used);
            if (added == 0 && used == 0)
                break;
            used += added;
            int start = 0;
            while (start < used)
            {
                int end = Array.IndexOf(buffer, (byte)'\n', start, used - start);
                if (end < 0 && added > 0)
                    break;
                if (end < 0)
                    end = used;
                var line = buffer.AsSpan(start, end - start);
                if (line.Length > 0 && line[^1] == '\r')
                    line = line[..^1];
                if (fields is null)
                    fields = ParseHeader(line, dates);
                else
                {
                    ConvertRow(line, writer, fields, dates, latest);
                    rows++;
                    if (rows % 250000 == 0)
                        Console.WriteLine($"{Path.GetFileName(input)}: {rows:N0} rows");
                }
                start = Math.Min(end + 1, used);
            }
            used -= start;
            Buffer.BlockCopy(buffer, start, buffer, 0, used);
            if (used == buffer.Length)
                throw new InvalidDataException("CSV row exceeds buffer.");
        }
        Console.WriteLine($"{Path.GetFileName(input)} complete: {rows:N0} rows");
    }

    private static int[] ParseHeader(ReadOnlySpan<byte> line, bool dates)
    {
        string[] columns = Encoding.ASCII.GetString(line).Split(',');
        if (columns[0] != "Id" || columns.Length != (dates ? 1157 : 970))
            throw new InvalidDataException("Unexpected CSV header.");
        if (!dates && columns[^1] != "Response")
            throw new InvalidDataException("Unexpected label header.");
        int[] fields = new int[columns.Length];
        int count = 0;
        for (int column = 1; column < columns.Length; column++)
        {
            string name = columns[column];
            if (name == "Response" && !dates)
            {
                fields[column] = -2;
                continue;
            }
            if (name.StartsWith("L3_", StringComparison.Ordinal))
            {
                fields[column] = -1;
                continue;
            }
            string[] parts = name.Split('_');
            if (parts.Length != 3 || (parts[0] != "L0" && parts[0] != "L1" && parts[0] != "L2")
                || !int.TryParse(parts[1].AsSpan(1), out int station) || station < 0 || station >= 29)
                throw new InvalidDataException("Unknown feature name " + name);
            fields[column] = station;
            count++;
        }
        if (count != (dates ? 883 : 723))
            throw new InvalidDataException("Unexpected count of pre-L3 features.");
        return fields;
    }

    private static void ConvertRow(ReadOnlySpan<byte> line, BinaryWriter writer, int[] fields,
                                   bool dates, double[] latest)
    {
        int comma = line.IndexOf((byte)',');
        var id = line[..comma];
        if (!Utf8Parser.TryParse(id, out int product, out int idBytes) || idBytes != id.Length)
            throw new InvalidDataException("Invalid product ID.");
        writer.Write(product);
        if (dates)
            Array.Fill(latest, double.NegativeInfinity);
        double entry = double.PositiveInfinity;
        int start = comma + 1, field = 1;
        for (int i = start; i <= line.Length; i++)
        {
            if (i < line.Length && line[i] != ',')
                continue;
            if (field >= fields.Length)
                throw new InvalidDataException($"Unexpected columns for ID {product}.");
            var cell = line.Slice(start, i - start);
            int station = fields[field++];
            start = i + 1;
            if (dates)
            {
                if (cell.IsEmpty)
                    continue;
                if (!Utf8Parser.TryParse(cell, out double time, out int read)
                    || read != cell.Length || !double.IsFinite(time))
                    throw new InvalidDataException($"Invalid date for ID {product}.");
                if (station < 0)
                    entry = Math.Min(entry, time);
                else
                    latest[station] = Math.Max(latest[station], time);
            }
            else if (station == -2)
            {
                if (cell.Length != 1 || (cell[0] != '0' && cell[0] != '1'))
                    throw new InvalidDataException($"Invalid label for ID {product}.");
                writer.Write((byte)(cell[0] - '0'));
            }
            else if (station >= 0)
            {
                if (cell.IsEmpty)
                    writer.Write(float.NaN);
                else
                {
                    if (!Utf8Parser.TryParse(cell, out float feature, out int read)
                        || read != cell.Length || !float.IsFinite(feature))
                        throw new InvalidDataException($"Invalid feature for ID {product}.");
                    writer.Write(feature);
                }
            }
        }
        if (field != fields.Length)
            throw new InvalidDataException($"Unexpected columns for ID {product}.");
        if (dates)
        {
            writer.Write(entry);
            foreach (double date in latest)
                writer.Write(date);
        }
    }
}
