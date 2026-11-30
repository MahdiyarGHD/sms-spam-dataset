namespace Normalizer;

/// <summary>
/// The n-gram counts the linear spam model scores. The Gheychi app has an identical copy, and both are tested against
/// feature-vectors.json. Change both together and bump Version.
/// </summary>
public static class SpamFeatures
{
    public const int Version = 1;
    private const int MaxWordGram = 3;
    private const int MaxCharGram = 4;

    // Expects TextNormalizer output. Char n-grams run over the whole text between start/end markers, so they also
    // see spacing and the first/last letters.
    public static Dictionary<string, int> Count(string text)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        var lower = text.ToLowerInvariant();

        var words = lower.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        for (var n = 1; n <= MaxWordGram; n++)
            for (var i = 0; i + n <= words.Length; i++)
                Add(counts, "w:" + string.Join(' ', words, i, n));

        var marked = "\u0002" + lower + "\u0003";
        for (var n = 1; n <= MaxCharGram; n++)
            for (var i = 0; i + n <= marked.Length; i++)
                Add(counts, "c:" + marked.Substring(i, n));

        return counts;
    }

    private static void Add(Dictionary<string, int> counts, string key) =>
        counts[key] = counts.TryGetValue(key, out var count) ? count + 1 : 1;
}
