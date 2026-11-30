using System.Text.Json;
using Xunit;

namespace Normalizer.Tests;

public sealed class SpamFeaturesTests
{
    public static TheoryData<string, string[]> Vectors()
    {
        var data = new TheoryData<string, string[]>();
        using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "feature-vectors.json")));
        foreach (var vector in document.RootElement.EnumerateArray())
            data.Add(vector.GetProperty("input").GetString()!,
                vector.GetProperty("expected").EnumerateArray().Select(e => e.GetString()!).ToArray());
        return data;
    }

    // Each expected list holds every key once per occurrence.
    [Theory]
    [MemberData(nameof(Vectors))]
    public void Count_MatchesVector(string input, string[] expected)
    {
        var actual = SpamFeatures.Count(input)
            .SelectMany(pair => Enumerable.Repeat(pair.Key, pair.Value))
            .Order(StringComparer.Ordinal);
        Assert.Equal(expected.Order(StringComparer.Ordinal), actual);
    }
}
