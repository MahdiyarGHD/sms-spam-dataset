using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Microsoft.ML.Transforms.Text;
using Normalizer;

// Trainer <data.json> <version> <output directory>
// Writes spam.mlnet and the manifest.json the Gheychi app reads to load it.
if (args.Length != 3 || !int.TryParse(args[1], NumberStyles.None, CultureInfo.InvariantCulture, out var version) || version <= 0)
{
    Console.Error.WriteLine("Usage: Trainer <data.json> <version> <output directory>");
    return 2;
}

const string ModelFile = "spam.mlnet";
const string LinearFile = "spam.lin";
const string LinearManifestFile = "manifest-linear.json";
const string ProbesFile = "probes.json";
const int LinearMagic = 0x314D4C47; // "GLM1"
const string SpamLabel = "spam";
const string HamLabel = "ham";
const int Folds = 5;
const int Seed = 1;

// The app's default spam threshold (SpamDetector.DefaultThreshold). The gate is about what users see at that setting:
// a real message hidden as spam costs far more than an ad that reaches the inbox.
const float AppThreshold = 0.85f;
const float HamWeight = 2.5f;
const double MinMacroAccuracy = 0.90;
const double MaxRealHiddenRate = 0.04;

var dataPath = args[0];
var outputDirectory = args[2];

var raw = JsonSerializer.Deserialize<List<DatasetItem>>(File.ReadAllText(dataPath)) ?? [];

// The app scores normalized text, so the model is trained on exactly what TextNormalizer produces, even for rows
// added before the normalizer reached its current form. A text labelled both ways teaches nothing and is dropped.
var rows = raw
    .Select(item => new Row
    {
        Text = TextNormalizer.Normalize(item.Text),
        Label = item.Label == 1 ? SpamLabel : HamLabel,
        Weight = item.Label == 1 ? 1.0f : HamWeight
    })
    .Where(row => row.Text.Length > 0)
    .GroupBy(row => row.Text)
    .Where(group => group.Select(row => row.Label).Distinct().Count() == 1)
    .Select(group => group.First())
    .ToList();

var spamCount = rows.Count(row => row.Label == SpamLabel);
Console.WriteLine($"{raw.Count} items, {rows.Count} distinct usable rows ({spamCount} spam, {rows.Count - spamCount} ham)");

var ml = new MLContext(Seed);
var data = ml.Data.LoadFromEnumerable(rows);

// Cross-validation rather than one holdout: on a few thousand rows a single 10% split moves by more than a point
// from one seed to the next, which hides the changes worth measuring. Both models see the same folds, so their
// numbers compare directly; the linear model's vocabulary and IDF come from each fold's training part only.
var shuffleRandom = new Random(Seed);
var shuffled = rows.OrderBy(_ => shuffleRandom.Next()).ToList();
var mlnetCv = new CvResult();
var linearCv = new CvResult();
for (var fold = 0; fold < Folds; fold++)
{
    var train = shuffled.Where((_, i) => i % Folds != fold).ToList();
    var test = shuffled.Where((_, i) => i % Folds == fold).ToList();

    var mlnetScored = BuildPipeline(ml).Fit(ml.Data.LoadFromEnumerable(train)).Transform(ml.Data.LoadFromEnumerable(test));
    mlnetCv.Add(ml.MulticlassClassification.Evaluate(mlnetScored, nameof(Row.Label)).MacroAccuracy, SpamScores(ml, mlnetScored));

    var vocabulary = BuildVocabulary(train);
    var linearScored = FitLinear(ml, train, vocabulary).Transform(ToFeatureView(ml, test, vocabulary));
    linearCv.Add(ml.MulticlassClassification.Evaluate(linearScored, nameof(FeatureRow.Label)).MacroAccuracy, SpamScores(ml, linearScored));
}

Report("ML.NET", mlnetCv);
Report("Linear", linearCv);
var mlnetHidden = mlnetCv.RealHiddenRate(AppThreshold);
Console.WriteLine($"Hiding {mlnetHidden:P2} of real messages (ML.NET at {AppThreshold}): spam caught ML.NET {mlnetCv.SpamCaughtAtRealHidden(mlnetHidden):P2}, linear {linearCv.SpamCaughtAtRealHidden(mlnetHidden):P2}. AUC ML.NET {mlnetCv.Auc():F4}, linear {linearCv.Auc():F4}");
var macroMean = mlnetCv.MacroMean;
var macroSd = mlnetCv.MacroSd;
var realHiddenRate = mlnetCv.RealHiddenRate(AppThreshold);
var spamCaughtRate = mlnetCv.SpamCaughtRate(AppThreshold);

foreach (var (name, cv) in new[] { ("ML.NET", mlnetCv), ("Linear", linearCv) })
{
    if (cv.MacroMean < MinMacroAccuracy || cv.RealHiddenRate(AppThreshold) > MaxRealHiddenRate)
    {
        Console.Error.WriteLine($"Not publishing: the {name} model needs macro accuracy >= {MinMacroAccuracy:P0} and at most {MaxRealHiddenRate:P0} of real messages hidden at {AppThreshold}.");
        return 1;
    }
}

// The released model learns from every row; the folds above only measured how well this pipeline generalizes.
var model = BuildPipeline(ml).Fit(data);

Directory.CreateDirectory(outputDirectory);
var modelPath = Path.Combine(outputDirectory, ModelFile);
ml.Model.Save(model, data.Schema, modelPath);
VerifyLoads(modelPath);

var fullVocabulary = BuildVocabulary(rows);
var fullLinear = FitLinear(ml, rows, fullVocabulary);

// Raw messages kept out of data.json, such as a short note sharing a card number that an earlier model hid. The app
// scores the linear model, so that is the one held to them: no real message hidden at the app's threshold, and the
// spam still scored as spam rather than everything with a number let through.
var probes = (JsonSerializer.Deserialize<List<DatasetItem>>(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, ProbesFile))) ?? [])
    .Select(item => new Row { Text = TextNormalizer.Normalize(item.Text), Label = item.Label == 1 ? SpamLabel : HamLabel })
    .ToList();
var probeScores = SpamScores(ml, fullLinear.Transform(ToFeatureView(ml, probes, fullVocabulary))).ToList();
var failedProbes = 0;
for (var i = 0; i < probes.Count; i++)
{
    var passed = probeScores[i].IsSpam ? probeScores[i].Score >= 0.5f : probeScores[i].Score < AppThreshold;
    failedProbes += passed ? 0 : 1;
    Console.WriteLine($"  probe {(passed ? "ok  " : "FAIL")} {probeScores[i].Score:F3} {probes[i].Label} {probes[i].Text}");
}
if (failedProbes > 0)
{
    Console.Error.WriteLine($"Not publishing: {failedProbes} of {probes.Count} probes in {ProbesFile} scored on the wrong side (real messages must stay below {AppThreshold}, spam at or above 0.5).");
    return 1;
}
var linearPath = Path.Combine(outputDirectory, LinearFile);
WriteLinear(fullLinear, fullVocabulary, linearPath, ml, rows);
Console.WriteLine($"{ModelFile} {new FileInfo(modelPath).Length:N0} bytes, {LinearFile} {new FileInfo(linearPath).Length:N0} bytes ({fullVocabulary.Count:N0} terms)");

var manifest = new JsonObject
{
    ["version"] = version,
    ["model"] = ModelFile,
    ["textColumn"] = nameof(Row.Text),
    ["labelColumn"] = nameof(Row.Label),
    ["spamLabel"] = SpamLabel,
    ["normalizer"] = TextNormalizer.Version,
    ["size"] = new FileInfo(modelPath).Length,
    ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(modelPath))),
    ["metrics"] = new JsonObject
    {
        ["rows"] = rows.Count,
        ["spamRows"] = spamCount,
        ["folds"] = Folds,
        ["macroAccuracy"] = Math.Round(macroMean, 4),
        ["macroAccuracySd"] = Math.Round(macroSd, 4),
        ["threshold"] = AppThreshold,
        ["realHiddenRate"] = Math.Round(realHiddenRate, 4),
        ["spamCaughtRate"] = Math.Round(spamCaughtRate, 4)
    }
};
File.WriteAllText(Path.Combine(outputDirectory, "manifest.json"), manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

// Apps without ML.NET read this one. Same version and fields; the model, its metrics and the scores the app's test
// must reproduce are the linear model's.
var linearManifest = JsonNode.Parse(manifest.ToJsonString())!.AsObject();
linearManifest["model"] = LinearFile;
linearManifest["features"] = SpamFeatures.Version;
linearManifest["size"] = new FileInfo(linearPath).Length;
linearManifest["sha256"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(linearPath)));
linearManifest["metrics"]!["macroAccuracy"] = Math.Round(linearCv.MacroMean, 4);
linearManifest["metrics"]!["macroAccuracySd"] = Math.Round(linearCv.MacroSd, 4);
linearManifest["metrics"]!["realHiddenRate"] = Math.Round(linearCv.RealHiddenRate(AppThreshold), 4);
linearManifest["metrics"]!["spamCaughtRate"] = Math.Round(linearCv.SpamCaughtRate(AppThreshold), 4);
linearManifest["check"] = CheckScores(ml, fullLinear, fullVocabulary, rows);
File.WriteAllText(Path.Combine(outputDirectory, LinearManifestFile), linearManifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
Console.WriteLine($"Model v{version} written to {outputDirectory}");
return 0;

// A linear model over the text features. Tree ensembles scored most messages at exactly 0 or 1, so the app's
// threshold setting barely changed anything; this one gives graded scores and hid half as many real messages at
// the same threshold in cross-validation. Word 1-3 + char 1-4 TfIdf with L2 0.05 gave the best balance.
static IEstimator<ITransformer> BuildPipeline(MLContext ml)
{
    var textOptions = new TextFeaturizingEstimator.Options
    {
        WordFeatureExtractor = new WordBagEstimator.Options
        {
            NgramLength = 3,
            UseAllLengths = true,
            Weighting = NgramExtractingEstimator.WeightingCriteria.TfIdf
        },
        CharFeatureExtractor = new WordBagEstimator.Options
        {
            NgramLength = 4,
            UseAllLengths = true,
            Weighting = NgramExtractingEstimator.WeightingCriteria.TfIdf
        }
    };

    return ml.Transforms.Text.FeaturizeText("Features", textOptions, nameof(Row.Text))
        .Append(ml.Transforms.Conversion.MapValueToKey(nameof(Row.Label)))
        .Append(ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
            labelColumnName: nameof(Row.Label),
            featureColumnName: "Features",
            exampleWeightColumnName: nameof(Row.Weight),
            l1Regularization: 0,
            l2Regularization: 0.05f))
        .Append(ml.Transforms.Conversion.MapKeyToValue("PredictedLabel"));
}

// The scored label column is a key: its value is the 1-based index of the label among the key values.
static IEnumerable<(float Score, bool IsSpam)> SpamScores(MLContext ml, IDataView scored)
{
    var labels = default(VBuffer<ReadOnlyMemory<char>>);
    scored.Schema[nameof(Row.Label)].GetKeyValues(ref labels);
    var spamIndex = labels.DenseValues().Select(v => v.ToString()).ToList().IndexOf(SpamLabel);
    foreach (var p in ml.Data.CreateEnumerable<ScoredRow>(scored, false))
        yield return (p.Score[spamIndex], p.Label == spamIndex + 1);
}

// The app finds the spam score by the label's position among the model's key values; check it can.
static void VerifyLoads(string modelPath)
{
    var ml = new MLContext();
    var model = ml.Model.Load(modelPath, out _);
    var engine = ml.Model.CreatePredictionEngine<Row, Prediction>(model);
    var labels = default(VBuffer<ReadOnlyMemory<char>>);
    engine.OutputSchema[nameof(Row.Label)].GetKeyValues(ref labels);
    var names = labels.DenseValues().Select(v => v.ToString()).ToList();
    if (!names.Contains(SpamLabel) || engine.Predict(new Row()).Score.Length != names.Count)
        throw new InvalidDataException($"The saved model's labels ({string.Join(", ", names)}) do not include '{SpamLabel}'.");
}

static void Report(string name, CvResult cv)
{
    Console.WriteLine($"{name}: {Folds}-fold macro accuracy {cv.MacroMean:F4} (SD {cv.MacroSd:F4})");
    foreach (var threshold in new[] { 0.5f, 0.7f, AppThreshold, 0.95f })
        Console.WriteLine($"  at {threshold:F2}: real hidden {cv.RealHiddenRate(threshold):P2}, spam caught {cv.SpamCaughtRate(threshold):P2}");
}

// Every term is kept, as FeaturizeText does: dropping the ones seen in a single message cost accuracy. The exception
// is a char n-gram that splits an emoji: its lone surrogate cannot be written as UTF-8, so spam.lin would store it as
// U+FFFD, merging distinct terms into one key the app never builds. Left out, training matches the file.
static Dictionary<string, (int Index, float Idf)> BuildVocabulary(List<Row> train)
{
    var documentFrequency = new Dictionary<string, int>(StringComparer.Ordinal);
    foreach (var row in train)
        foreach (var key in SpamFeatures.Count(row.Text).Keys)
            documentFrequency[key] = documentFrequency.GetValueOrDefault(key) + 1;
    var index = 0;
    return documentFrequency
        .Where(pair => System.Text.Unicode.Utf8.FromUtf16(pair.Key, new byte[pair.Key.Length * 3], out _, out _, replaceInvalidSequences: false) == System.Buffers.OperationStatus.Done)
        .OrderBy(pair => pair.Key, StringComparer.Ordinal)
        .ToDictionary(pair => pair.Key, pair => (index++, (float)Math.Log(train.Count / (double)pair.Value)), StringComparer.Ordinal);
}

// TF-IDF, with the word and the char n-grams each L2-normalized on their own, as ML.NET's FeaturizeText does: one
// norm over both lets the far more numerous char n-grams drown the words. The app scores exactly this.
static VBuffer<float> Featurize(string text, Dictionary<string, (int Index, float Idf)> vocabulary)
{
    var entries = new List<(int Index, float Value, bool Word)>();
    foreach (var (key, count) in SpamFeatures.Count(text))
        if (vocabulary.TryGetValue(key, out var term))
            entries.Add((term.Index, count * term.Idf, key[0] == 'w'));
    var wordNorm = Math.Sqrt(entries.Where(e => e.Word).Sum(e => (double)e.Value * e.Value));
    var charNorm = Math.Sqrt(entries.Where(e => !e.Word).Sum(e => (double)e.Value * e.Value));
    entries.Sort((a, b) => a.Index.CompareTo(b.Index));
    return new VBuffer<float>(vocabulary.Count, entries.Count,
        entries.Select(e => e.Value == 0 ? 0f : (float)(e.Value / (e.Word ? wordNorm : charNorm))).ToArray(),
        entries.Select(e => e.Index).ToArray());
}

static IDataView ToFeatureView(MLContext ml, List<Row> rows, Dictionary<string, (int Index, float Idf)> vocabulary)
{
    var schema = SchemaDefinition.Create(typeof(FeatureRow));
    schema[nameof(FeatureRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, vocabulary.Count);
    return ml.Data.LoadFromEnumerable(
        rows.Select(row => new FeatureRow { Features = Featurize(row.Text, vocabulary), Label = row.Label, Weight = row.Weight }).ToList(),
        schema);
}

// The same trainer and regularization as BuildPipeline, over SpamFeatures instead of FeaturizeText.
static TransformerChain<MulticlassPredictionTransformer<MaximumEntropyModelParameters>> FitLinear(
    MLContext ml, List<Row> rows, Dictionary<string, (int Index, float Idf)> vocabulary) =>
    ml.Transforms.Conversion.MapValueToKey(nameof(FeatureRow.Label))
        .Append(ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
            labelColumnName: nameof(FeatureRow.Label),
            featureColumnName: nameof(FeatureRow.Features),
            exampleWeightColumnName: nameof(FeatureRow.Weight),
            l1Regularization: 0,
            l2Regularization: 0.05f))
        .Fit(ToFeatureView(ml, rows, vocabulary));

// Two classes: softmax(spam) = sigmoid(score_spam - score_ham), so one weight per term and one bias suffice.
static void WriteLinear(
    TransformerChain<MulticlassPredictionTransformer<MaximumEntropyModelParameters>> model,
    Dictionary<string, (int Index, float Idf)> vocabulary, string path, MLContext ml, List<Row> rows)
{
    // Key values are in first-seen order, so the classes are looked up, not assumed.
    var labels = default(VBuffer<ReadOnlyMemory<char>>);
    model.GetOutputSchema(ToFeatureView(ml, rows.Take(1).ToList(), vocabulary).Schema)[nameof(FeatureRow.Label)].GetKeyValues(ref labels);
    var names = labels.DenseValues().Select(v => v.ToString()).ToList();
    var (spam, ham) = (names.IndexOf(SpamLabel), names.IndexOf(HamLabel));

    var weights = default(VBuffer<float>[]);
    model.LastTransformer.Model.GetWeights(ref weights, out _);
    var biases = model.LastTransformer.Model.GetBiases().ToArray();
    var spamWeights = weights![spam].DenseValues().ToArray();
    var hamWeights = weights[ham].DenseValues().ToArray();

    using var file = File.Create(path);
    using var gzip = new System.IO.Compression.GZipStream(file, System.IO.Compression.CompressionLevel.SmallestSize);
    using var writer = new BinaryWriter(gzip, System.Text.Encoding.UTF8);
    writer.Write(LinearMagic);
    writer.Write(SpamFeatures.Version);
    writer.Write(biases[spam] - biases[ham]);
    writer.Write(vocabulary.Count);
    foreach (var (key, term) in vocabulary.OrderBy(pair => pair.Value.Index))
    {
        writer.Write(key);
        writer.Write(term.Idf);
        writer.Write(spamWeights[term.Index] - hamWeights[term.Index]);
    }
}

// The app's test scores these texts with spam.lin and must match ML.NET closely: it pins the export (signs, order, IDF).
static JsonArray CheckScores(MLContext ml, ITransformer model, Dictionary<string, (int Index, float Idf)> vocabulary, List<Row> rows)
{
    var sample = rows.Where((_, i) => i % Math.Max(1, rows.Count / 20) == 0).Take(20).ToList();
    var scored = SpamScores(ml, model.Transform(ToFeatureView(ml, sample, vocabulary))).ToList();
    var check = new JsonArray();
    for (var i = 0; i < sample.Count; i++)
        check.Add(new JsonObject { ["text"] = sample[i].Text, ["score"] = scored[i].Score });
    return check;
}

sealed record DatasetItem(string Text, int Label);

sealed class FeatureRow
{
    public VBuffer<float> Features { get; set; }
    public string Label { get; set; } = "";
    public float Weight { get; set; } = 1.0f;
}

sealed class CvResult
{
    private readonly List<double> _macro = [];
    private readonly List<(float Score, bool IsSpam)> _scores = [];

    public double MacroMean => _macro.Average();
    public double MacroSd => Math.Sqrt(_macro.Sum(m => (m - MacroMean) * (m - MacroMean)) / (_macro.Count - 1));

    public void Add(double macroAccuracy, IEnumerable<(float Score, bool IsSpam)> scores)
    {
        _macro.Add(macroAccuracy);
        _scores.AddRange(scores);
    }

    public double RealHiddenRate(float threshold) =>
        _scores.Count(s => !s.IsSpam && s.Score >= threshold) / (double)_scores.Count(s => !s.IsSpam);

    public double SpamCaughtRate(float threshold) =>
        _scores.Count(s => s.IsSpam && s.Score >= threshold) / (double)_scores.Count(s => s.IsSpam);

    // Two models' scores spread differently, so one fixed threshold can favour either; this compares them at the
    // same share of real messages hidden.
    public double SpamCaughtAtRealHidden(double rate)
    {
        var real = _scores.Where(s => !s.IsSpam).Select(s => s.Score).OrderDescending().ToList();
        var allowed = (int)Math.Floor(rate * real.Count);
        var threshold = allowed < real.Count ? real[allowed] : float.MinValue;
        return _scores.Count(s => s.IsSpam && s.Score > threshold) / (double)_scores.Count(s => s.IsSpam);
    }

    // The chance a random spam scores above a random real message (ties count half); threshold-free.
    public double Auc()
    {
        var real = _scores.Where(s => !s.IsSpam).Select(s => s.Score).Order().ToArray();
        double wins = 0;
        foreach (var spam in _scores.Where(s => s.IsSpam))
        {
            var below = LowerBound(real, spam.Score);
            var notAbove = LowerBound(real, MathF.BitIncrement(spam.Score));
            wins += below + (notAbove - below) / 2.0;
        }
        return wins / ((double)real.Length * _scores.Count(s => s.IsSpam));
    }

    private static int LowerBound(float[] sorted, float value)
    {
        int low = 0, high = sorted.Length;
        while (low < high)
        {
            var mid = (low + high) / 2;
            if (sorted[mid] < value) low = mid + 1; else high = mid;
        }
        return low;
    }
}

sealed class Row
{
    public string Text { get; set; } = "";
    public string Label { get; set; } = "";
    public float Weight { get; set; } = 1.0f;
}

sealed class Prediction
{
    public float[] Score { get; set; } = [];
}

sealed class ScoredRow
{
    public uint Label { get; set; }
    public float[] Score { get; set; } = [];
}
