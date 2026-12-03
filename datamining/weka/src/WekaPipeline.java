import java.io.File;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.SGD;
import weka.classifiers.functions.SMO;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SelectedTag;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.unsupervised.attribute.Remove;

/**
 * Weka classifiers for GPDS signature-pair verification (handout Steps 2 and 4).
 *
 * Reads the ARFF files written by datamining/extract_features.py and runs:
 *
 *   1. writer-grouped 10-fold cross-validation on gpds_pairs.arff: fold k tests
 *      on the pairs of the writers whose writer_fold is k, so no writer is in
 *      both the training and the test fold;
 *   2. optionally, Weka's standard stratified 10-fold cross-validation, which
 *      mixes writers across folds (shown for comparison only);
 *   3. a hold-out run: train on gpds_pairs_train.arff, test on
 *      gpds_pairs_test.arff, the same 30 test writers and pairs as ResT.
 *      The hold-out models are saved as binary files named after the method,
 *      e.g. DECISIONTREE.model.
 *
 * Every classifier is wrapped in a FilteredClassifier that drops writer_fold
 * (and, with --drop-size, the scan-size attributes), so saved models work
 * directly on the ARFF files.
 *
 * Usage:
 *   java -cp "lib/*;classes" WekaPipeline --data ../data/gpds_pairs.arff
 *        --train ../data/gpds_pairs_train.arff --test ../data/gpds_pairs_test.arff
 *        --out results [--algorithms DECISIONTREE,RANDOMFOREST,SVM,NAIVEBAYES]
 *        [--drop-size] [--standard-cv] [--folds 10] [--seed 1]
 *   java -cp "lib/*;classes" WekaPipeline --model results/DECISIONTREE.model
 *        --test ../data/gpds_pairs_test.arff
 *
 * Use ':' instead of ';' in the class path on Linux and macOS. Paths can be
 * absolute or relative to the current directory.
 */
public class WekaPipeline {

    static final String FOLD_ATTRIBUTE = "writer_fold";
    // Pair files use the d_ names; the single-image bias-check files use the plain ones.
    static final String[] SIZE_ATTRIBUTES = {"d_height_px", "d_width_px", "d_ink_area_px",
            "height_px", "width_px", "ink_area_px"};
    static final String[] DEFAULT_ALGORITHMS = {"DECISIONTREE", "RANDOMFOREST", "SVM", "NAIVEBAYES"};
    static final String POSITIVE_CLASS = "genuine";

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        Map<String, String> options = parseArgs(args);
        if (options.containsKey("model")) {
            predict(file(options, "model"), file(options, "test"));
            return;
        }

        File out = file(options, "out");
        if (!out.isDirectory() && !out.mkdirs()) {
            throw new IOException("Cannot create output directory " + out);
        }
        boolean dropSize = options.containsKey("drop-size");
        boolean standardCv = options.containsKey("standard-cv");
        int folds = Integer.parseInt(options.getOrDefault("folds", "10"));
        int seed = Integer.parseInt(options.getOrDefault("seed", "1"));
        String[] algorithms = options.getOrDefault("algorithms", String.join(",", DEFAULT_ALGORITHMS))
                .toUpperCase(Locale.ROOT).split(",");
        String features = dropSize ? "no_size" : "all";

        // Rows are flushed as each run finishes, so an interrupted run keeps its results.
        File csv = new File(out, "results_" + features + ".csv");
        try (PrintWriter report = new PrintWriter(new File(out, "results_" + features + ".txt"), StandardCharsets.UTF_8);
                PrintWriter rows = new PrintWriter(csv, StandardCharsets.UTF_8)) {
            rows.println("algorithm,evaluation,features,instances,accuracy,precision_genuine,recall_genuine,"
                    + "f1_genuine,weighted_f1,auc,kappa,build_seconds,predict_seconds,predict_ms_per_pair");
            rows.flush();
            if (options.containsKey("data")) {
                Instances data = load(file(options, "data"));
                for (String algorithm : algorithms) {
                    record(rows, groupedCrossValidation(algorithm, data, folds, dropSize, features, report));
                    if (standardCv) {
                        record(rows, standardCrossValidation(algorithm, data, folds, seed, dropSize, features, report));
                    }
                }
            }
            if (options.containsKey("train") && options.containsKey("test")) {
                Instances train = load(file(options, "train"));
                Instances test = load(file(options, "test"));
                for (String algorithm : algorithms) {
                    record(rows, holdout(algorithm, train, test, dropSize, features, out, report));
                }
            }
        }
        System.out.println("\nWrote " + csv.getPath() + " and results_" + features + ".txt");
    }

    static void record(PrintWriter rows, String row) {
        rows.println(row);
        rows.flush();
    }

    static Classifier newClassifier(String algorithm) {
        switch (algorithm) {
            case "DECISIONTREE":
                return new J48();
            case "RANDOMFOREST":
                RandomForest forest = new RandomForest();
                forest.setSeed(1);
                forest.setNumExecutionSlots(Runtime.getRuntime().availableProcessors());
                return forest;
            case "SVM":
                // Linear SVM (hinge loss) trained by stochastic gradient descent. SMO gives
                // the exact solution but takes about 8 minutes per fold on these 8,640 pairs.
                SGD sgd = new SGD();
                sgd.setLossFunction(new SelectedTag(SGD.HINGE, SGD.TAGS_SELECTION));
                sgd.setSeed(1);
                return sgd;
            case "SMO":
                SMO smo = new SMO();
                // Logistic calibration gives probabilities, so the ROC AUC is meaningful.
                smo.setBuildCalibrationModels(true);
                return smo;
            case "NAIVEBAYES":
                return new NaiveBayes();
            default:
                throw new IllegalArgumentException("Unknown algorithm " + algorithm
                        + "; use one of " + String.join(", ", DEFAULT_ALGORITHMS) + ", SMO");
        }
    }

    /** The classifier plus a Remove filter for writer_fold and, optionally, the size attributes. */
    static Classifier wrapped(String algorithm, Instances header, boolean dropSize) throws Exception {
        List<Integer> removed = new ArrayList<>();
        if (header.attribute(FOLD_ATTRIBUTE) != null) {
            removed.add(header.attribute(FOLD_ATTRIBUTE).index());
        }
        if (dropSize) {
            for (String name : SIZE_ATTRIBUTES) {
                Attribute attribute = header.attribute(name);
                if (attribute != null) {
                    removed.add(attribute.index());
                }
            }
        }
        Remove remove = new Remove();
        remove.setAttributeIndicesArray(removed.stream().mapToInt(Integer::intValue).toArray());
        FilteredClassifier classifier = new FilteredClassifier();
        classifier.setFilter(remove);
        classifier.setClassifier(newClassifier(algorithm));
        return classifier;
    }

    static String groupedCrossValidation(String algorithm, Instances data, int folds, boolean dropSize,
            String features, PrintWriter report) throws Exception {
        Attribute fold = data.attribute(FOLD_ATTRIBUTE);
        if (fold == null) {
            throw new IllegalArgumentException("--data needs the " + FOLD_ATTRIBUTE + " attribute");
        }
        log(algorithm + ": writer-grouped " + folds + "-fold cross-validation");
        Evaluation evaluation = new Evaluation(data);
        long buildNanos = 0;
        long predictNanos = 0;
        for (int k = 0; k < folds; k++) {
            Instances train = new Instances(data, 0);
            Instances test = new Instances(data, 0);
            for (Instance instance : data) {
                (fold.value((int) instance.value(fold)).equals(String.valueOf(k + 1)) ? test : train).add(instance);
            }
            Classifier classifier = wrapped(algorithm, data, dropSize);
            long start = System.nanoTime();
            classifier.buildClassifier(train);
            buildNanos += System.nanoTime() - start;
            evaluation.setPriors(train);
            start = System.nanoTime();
            evaluation.evaluateModel(classifier, test);
            predictNanos += System.nanoTime() - start;
            log(String.format("  fold %d/%d: %d train, %d test", k + 1, folds, train.numInstances(), test.numInstances()));
        }
        return summarize(algorithm, "grouped_cv", features, evaluation, data, buildNanos, predictNanos, report);
    }

    static String standardCrossValidation(String algorithm, Instances data, int folds, int seed, boolean dropSize,
            String features, PrintWriter report) throws Exception {
        log(algorithm + ": standard stratified " + folds + "-fold cross-validation (writers mixed)");
        Instances shuffled = new Instances(data);
        shuffled.randomize(new java.util.Random(seed));
        shuffled.stratify(folds);
        Evaluation evaluation = new Evaluation(shuffled);
        long buildNanos = 0;
        long predictNanos = 0;
        for (int k = 0; k < folds; k++) {
            Instances train = shuffled.trainCV(folds, k, new java.util.Random(seed));
            Instances test = shuffled.testCV(folds, k);
            Classifier classifier = wrapped(algorithm, data, dropSize);
            long start = System.nanoTime();
            classifier.buildClassifier(train);
            buildNanos += System.nanoTime() - start;
            evaluation.setPriors(train);
            start = System.nanoTime();
            evaluation.evaluateModel(classifier, test);
            predictNanos += System.nanoTime() - start;
        }
        return summarize(algorithm, "standard_cv", features, evaluation, data, buildNanos, predictNanos, report);
    }

    static String holdout(String algorithm, Instances train, Instances test, boolean dropSize, String features,
            File out, PrintWriter report) throws Exception {
        if (!train.equalHeaders(test)) {
            throw new IllegalArgumentException("Train and test ARFF headers differ: " + train.equalHeadersMsg(test));
        }
        log(algorithm + ": hold-out (ResT writer split)");
        Classifier classifier = wrapped(algorithm, train, dropSize);
        long start = System.nanoTime();
        classifier.buildClassifier(train);
        long buildNanos = System.nanoTime() - start;
        Evaluation evaluation = new Evaluation(train);
        start = System.nanoTime();
        evaluation.evaluateModel(classifier, test);
        long predictNanos = System.nanoTime() - start;

        String suffix = dropSize ? "_NOSIZE" : "";
        File model = new File(out, algorithm + suffix + ".model");
        SerializationHelper.write(model.getPath(), classifier);
        log("  saved " + model.getPath());
        return summarize(algorithm, "holdout", features, evaluation, test, buildNanos, predictNanos, report);
    }

    static void predict(File modelFile, File testFile) throws Exception {
        Classifier classifier = (Classifier) SerializationHelper.read(modelFile.getPath());
        Instances test = load(testFile);
        Evaluation evaluation = new Evaluation(test);
        long start = System.nanoTime();
        evaluation.evaluateModel(classifier, test);
        double seconds = (System.nanoTime() - start) / 1e9;
        System.out.println(evaluation.toSummaryString("=== " + modelFile.getName() + " on " + testFile.getName() + " ===", false));
        System.out.println(evaluation.toClassDetailsString());
        System.out.println(evaluation.toMatrixString());
        System.out.printf("Prediction time: %.3f s (%.4f ms per pair)%n", seconds, 1000 * seconds / test.numInstances());
    }

    static String summarize(String algorithm, String kind, String features, Evaluation evaluation, Instances data,
            long buildNanos, long predictNanos, PrintWriter report) throws Exception {
        int positive = data.classAttribute().indexOfValue(POSITIVE_CLASS);
        double predictSeconds = predictNanos / 1e9;
        String title = String.format("=== %s, %s, features=%s ===", algorithm, kind, features);
        report.println(evaluation.toSummaryString(title, false));
        report.println(evaluation.toClassDetailsString());
        report.println(evaluation.toMatrixString());
        report.printf("Build time: %.3f s, prediction time: %.3f s%n%n", buildNanos / 1e9, predictSeconds);
        report.flush();
        System.out.printf("  accuracy %.2f%%, AUC %.3f, build %.2f s, predict %.3f s%n",
                evaluation.pctCorrect(), evaluation.areaUnderROC(positive), buildNanos / 1e9, predictSeconds);
        return String.format("%s,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f",
                algorithm, kind, features, (long) evaluation.numInstances(), evaluation.pctCorrect() / 100,
                evaluation.precision(positive), evaluation.recall(positive), evaluation.fMeasure(positive),
                evaluation.weightedFMeasure(), evaluation.areaUnderROC(positive), evaluation.kappa(),
                buildNanos / 1e9, predictSeconds, 1000 * predictSeconds / evaluation.numInstances());
    }

    static Instances load(File path) throws Exception {
        if (!path.isFile()) {
            throw new IOException("ARFF file not found: " + path);
        }
        Instances data = DataSource.read(path.getPath());
        data.setClassIndex(data.numAttributes() - 1);
        return data;
    }

    static File file(Map<String, String> options, String key) {
        String value = options.get(key);
        if (value == null) {
            throw new IllegalArgumentException("Missing --" + key);
        }
        return new File(value).getAbsoluteFile();
    }

    static Map<String, String> parseArgs(String[] args) {
        Map<String, String> options = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (!args[i].startsWith("--")) {
                throw new IllegalArgumentException("Unexpected argument " + args[i]);
            }
            String key = args[i].substring(2);
            boolean flag = i + 1 >= args.length || args[i + 1].startsWith("--");
            options.put(key, flag ? "true" : args[++i]);
        }
        if (!options.containsKey("model") && !options.containsKey("data") && !options.containsKey("train")) {
            throw new IllegalArgumentException("Give --data and/or --train/--test, or --model with --test");
        }
        return options;
    }

    static void log(String message) {
        System.out.println(message);
    }
}
